#!/usr/bin/env python3
"""Deliverable 4: Full-Accuracy Converged QAT Fine-Tuning on chess-gf180 & mingru6-gf180.

Warm-starts exact latent parameters from models/chess-gf180.pc (35.07% top-1) and
models/mingru6-gf180.pc (0.865 bpb), fine-tunes with Transistor-Deletion QAT
(--nmos-reg) on RTX 3090 (TF32 disabled), exports .pc files, verifies every .pc
bit-exact via golf.py / ref.py on canonical validation sets, and measures exact
GF180MCU 5.0V/3.3V BSIM3 energy, ss Fmax, and ANT.1 continuous vs segmented stats.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / 'out/paper1_v3/ml_baselines'
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import chess_data as cd
import train
import train_chess
from boards.gf180_rom import RULES, encode_rom, plan_array
from ref import Model
from run_ablation import compile_banks, eval_bank_bsim3
from run_resnet20_qat import eval_ant1_on_grids

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def init_latent_from_pc(pc_path: Path, spec: dict, qfn, device: str) -> dict[str, torch.Tensor]:
    m = Model(pc_path.read_text())
    latent = {}
    for name, s in spec.items():
        q_ref = torch.tensor(m.const[name], dtype=torch.float32, device=device)
        if s == 'asym3':
            p = (q_ref + 0.5) / 3.5
        elif s == 'asym2':
            p = (q_ref + 0.5) / 1.5
        elif isinstance(s, tuple) and s[0] == 'nonneg':
            p = q_ref / float(s[1])
        else:
            p = q_ref / float(s)
        lo = 0.0 if isinstance(s, tuple) and s[0] == 'nonneg' else -1.0
        p = p.clamp(lo, 1.0)
        q_chk = qfn(p, s)
        err = (q_chk - q_ref).abs().max().item()
        assert err == 0.0, f'Warm-start mismatch on {name}: max_err={err}'
        latent[name] = p.clone().detach().requires_grad_(True)
    return latent


def eval_pc_hardware(pc_path: Path) -> dict:
    banks = compile_banks(pc_path, max_bank_bits=786432)
    modes_out = {}
    grids_5v_auto = []
    for mode_label, enc_mode in [('raw_2s', 'none'), ('col_inv', 'col'), ('sym3_col_inv', 'auto')]:
        res_v = {}
        for volt in ('5p0', '3p3'):
            rule = RULES[volt]
            tot_bits = 0
            tot_nmos = 0
            e_weighted = 0.0
            min_ss = 1e9
            max_col_zr = 0.0
            for b in banks:
                rows, cols, col_mux = plan_array(len(b['words']), b['width'], rule, col_mux=b['cm_5v'])
                grid, info = encode_rom(b['words'], b['width'], rows, cols, col_mux, encode=enc_mode, sym_bits=b['elem_bits'])
                if volt == '5p0' and mode_label == 'sym3_col_inv':
                    grids_5v_auto.append((b['name'], grid))
                ev = eval_bank_bsim3(grid, rows, cols, b['width'], rule)
                tb = ev['total_bits']
                tot_bits += tb
                tot_nmos += ev['zero_bits']
                e_weighted += ev['tt']['energy_per_array_bit_fj_exact'] * tb
                min_ss = min(min_ss, ev['ss']['est_fmax_mhz'])
                max_col_zr = max(max_col_zr, ev['max_col_zeros'] / rows)
            e_arr = e_weighted / tot_bits
            res_v[volt] = dict(
                n_banks=len(banks),
                total_bits=tot_bits,
                nmos=tot_nmos,
                p0=round(tot_nmos / tot_bits, 4),
                e_arr_fj=round(e_arr, 1),
                e_arr_fj_exact=round(e_arr, 4),
                worst_ss_fmax_mhz=round(min_ss, 1),
                max_col_zero_ratio=round(max_col_zr, 4),
            )
        modes_out[mode_label] = res_v
    ant1 = eval_ant1_on_grids(grids_5v_auto, voltage='5p0')
    return dict(modes=modes_out, ant1_5v_sym3_col=ant1)


def verify_golf(pc_path: Path, task: str, valid_path: Path) -> str:
    cmd = ['/usr/bin/python3', str(ROOT / 'golf.py'), str(pc_path), '--task', task, '--valid', str(valid_path)]
    out = subprocess.check_output(cmd, cwd=str(ROOT), text=True, stderr=subprocess.STDOUT)
    return out.strip()


def run_chess_finetune(device: str) -> dict:
    print('\n======================================================', flush=True)
    print('CHESS FULL-ACCURACY QAT FINE-TUNING (models/chess-gf180.pc)', flush=True)
    print('======================================================', flush=True)
    base_pc = ROOT / 'models/chess-gf180.pc'
    train_bin = ROOT / 'data/chess-train.bin'
    valid_bin = ROOT / 'data/chess-valid.bin'

    tr_buf = np.fromfile(train_bin, dtype=np.uint8).reshape(-1, cd.RECORD_BYTES)
    va_raw = valid_bin.read_bytes()
    va_buf = np.frombuffer(va_raw, dtype=np.uint8).reshape(-1, cd.RECORD_BYTES).copy()
    print(f'Loaded {len(tr_buf):,} train / {len(va_buf):,} valid chess positions', flush=True)

    # Evaluate converged baseline
    base_golf = verify_golf(base_pc, 'chess', valid_bin)
    print(f'[BASE chess-gf180.pc]\n{base_golf}', flush=True)
    base_bpm, base_top1, base_top5 = train_chess.evaluate(base_pc.read_text(), va_raw, device=device)
    base_hw = eval_pc_hardware(base_pc)
    raw_ref_5v = base_hw['modes']['raw_2s']['5p0']
    raw_ref_3v = base_hw['modes']['raw_2s']['3p3']

    consts, program, cfg = train_chess.chess_net(256, layers=4, ffn=256, head=160, bits=3, io_bits=3)
    spec = {name: s for name, (s, _) in consts.items()}

    lambdas = [0.5, 1.5, 3.0]
    steps = 6000
    batch = 2048
    rate = 4e-3
    runs = []

    for lam in lambdas:
        t0 = time.time()
        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        latent = init_latent_from_pc(base_pc, spec, train_chess.qweight, device)

        def quantized():
            return {name: train_chess.qweight(t, spec[name]) for name, t in latent.items()}

        opt = torch.optim.Adam(latent.values(), lr=rate)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=rate, total_steps=steps, pct_start=0.1)

        best_obj = float('inf')
        best_state = None
        print(f'\n--- Chess QAT fine-tune lam={lam} ({steps} steps, lr={rate}) ---', flush=True)
        for step in range(steps):
            idx = rng.integers(0, len(tr_buf), size=batch)
            xb, yb = train_chess.decode_batch(tr_buf[idx], device)
            q = quantized()
            logits = train_chess.forward_fast(q, xb, cfg, dropout=0.0) / train.SCALE
            ce = F.cross_entropy(logits, yb) / math.log(2)
            p0_pen = train.nmos_penalty(latent, spec, q)
            loss = ce + lam * p0_pen
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(latent.values(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for name, t in latent.items():
                    s = spec[name]
                    t.clamp_(0.0 if isinstance(s, tuple) and s[0] == 'nonneg' else -1.0, 1.0)
                if step % 1000 == 0 or step == steps - 1:
                    q = quantized()
                    vloss, vtop1, vn = 0.0, 0, len(va_buf)
                    for i in range(0, vn, 2048):
                        vx, vy = train_chess.decode_batch(va_buf[i:i + 2048], device)
                        vl = train_chess.forward_fast(q, vx, cfg) / train.SCALE
                        vloss += F.cross_entropy(vl, vy, reduction='sum').item()
                        vtop1 += (vl.argmax(-1) == vy).sum().item()
                    vbpm = vloss / vn / math.log(2)
                    vacc = 100.0 * vtop1 / vn
                    vp0 = train.nmos_penalty(latent, spec, q).item()
                    vobj = vbpm + lam * vp0
                    if step >= steps // 2 and vobj < best_obj:
                        best_obj = vobj
                        best_state = {k: v.detach().cpu().clone() for k, v in latent.items()}
                    print(f'  step {step:4d} ({time.time()-t0:5.1f}s): train {ce.item():.3f} | valid {vbpm:.3f} bpm, top1 {vacc:.2f}%, p0={vp0:.4f}', flush=True)

        if best_state is not None:
            with torch.no_grad():
                for k, v in best_state.items():
                    latent[k].copy_(v.to(device))
        c_export = {name: t.long().cpu().numpy() for name, t in quantized().items()}
        pc_text = train.export(c_export, program + 'argmax choice y\nout choice\n')
        out_pc = OUT_DIR / f'chess_gf180_qat_lam{lam}.pc'
        out_pc.write_text(pc_text)

        golf_out = verify_golf(out_pc, 'chess', valid_bin)
        bpm, top1, top5 = train_chess.evaluate(pc_text, va_raw, device=device)
        hw = eval_pc_hardware(out_pc)
        s5 = hw['modes']['sym3_col_inv']['5p0']
        s3 = hw['modes']['sym3_col_inv']['3p3']
        d_nmos = round(100.0 * (s5['nmos'] - raw_ref_5v['nmos']) / raw_ref_5v['nmos'], 2)
        e5_ratio = round(raw_ref_5v['e_arr_fj_exact'] / s5['e_arr_fj_exact'], 3)
        e3_ratio = round(raw_ref_3v['e_arr_fj_exact'] / s3['e_arr_fj_exact'], 3)
        dt = round(time.time() - t0, 1)
        print(f'>>> {out_pc.name} ({dt}s): top1={100*top1:.2f}% (base {100*base_top1:.2f}%), bpm={bpm:.4f} | '
              f'sym3+col p0={s5["p0"]:.4f} (NMOS {d_nmos:+.1f}% vs base raw) | '
              f'5V E={s5["e_arr_fj"]:.1f} fJ ({e5_ratio:.2f}x), 3.3V E={s3["e_arr_fj"]:.1f} fJ ({e3_ratio:.2f}x) | '
              f'ANT1 cont_viol={hw["ant1_5v_sym3_col"]["cont_poly2_violating_rows"]} seg16_viol={hw["ant1_5v_sym3_col"]["seg16_poly2_violating_blocks"]}', flush=True)
        print(f'    golf.py: {golf_out.splitlines()[1] if len(golf_out.splitlines()) > 1 else golf_out}', flush=True)

        runs.append(dict(
            lam=lam,
            steps=steps,
            lr=rate,
            train_sec=dt,
            pc_path=str(out_pc.relative_to(ROOT)),
            bpm=round(bpm, 4),
            top1_pct=round(100.0 * top1, 2),
            top5_pct=round(100.0 * top5, 2),
            delta_top1_pct=round(100.0 * (top1 - base_top1), 2),
            delta_nmos_pct_vs_base_raw=d_nmos,
            energy_ratio_5v_vs_base_raw=e5_ratio,
            energy_ratio_3v3_vs_base_raw=e3_ratio,
            hardware=hw,
            golf_output=golf_out,
        ))

    return dict(
        baseline=dict(
            pc_path=str(base_pc.relative_to(ROOT)),
            bpm=round(base_bpm, 4),
            top1_pct=round(100.0 * base_top1, 2),
            top5_pct=round(100.0 * base_top5, 2),
            hardware=base_hw,
            golf_output=base_golf,
        ),
        runs=runs,
    )


def run_stories_finetune(device: str) -> dict:
    print('\n======================================================', flush=True)
    print('STORIES FULL-ACCURACY QAT FINE-TUNING (models/mingru6-gf180.pc)', flush=True)
    print('======================================================', flush=True)
    base_pc = ROOT / 'models/mingru6-gf180.pc'
    train_txt = ROOT / 'data/stories-train.txt'
    valid_txt = ROOT / 'data/stories-valid.txt'

    tr_data = torch.from_numpy(np.fromfile(train_txt, np.uint8))
    va_data = torch.from_numpy(np.fromfile(valid_txt, np.uint8))
    print(f'Loaded {len(tr_data):,} train / {len(va_data):,} valid bytes (triton={train.triton is not None})', flush=True)

    base_golf = verify_golf(base_pc, 'stories', valid_txt)
    print(f'[BASE mingru6-gf180.pc]\n{base_golf}', flush=True)
    base_bpb = train.evaluate(base_pc.read_text(), va_data.numpy(), windows=2048, device=device)
    base_hw = eval_pc_hardware(base_pc)
    raw_ref_5v = base_hw['modes']['raw_2s']['5p0']
    raw_ref_3v = base_hw['modes']['raw_2s']['3p3']

    consts, program, fast_cfg = train.mingru(188, levels=3, layers=6, m=32, ffn=240)
    spec = {name: s for name, (s, _) in consts.items()}

    lambdas = [0.3, 0.75, 1.5]
    steps = 6000
    batch = 128
    rate = 4e-3
    runs = []

    for lam in lambdas:
        t0 = time.time()
        torch.manual_seed(42)
        latent = init_latent_from_pc(base_pc, spec, train.quantize_param, device)

        def quantized():
            return {name: train.quantize_param(p, spec[name]) for name, p in latent.items()}

        def batch_bpb(data_t, q_dict):
            i = torch.randint(len(data_t) - train.TIME, (batch, 1)) + torch.arange(train.TIME + 1)
            x = data_t[i].to(device).long()
            y = train.run_mingru(q_dict, x[:, :-1], *fast_cfg)
            return F.cross_entropy(y.flatten(0, 1) / train.SCALE, x[:, 1:].flatten()) / math.log(2)

        opt = torch.optim.Adam(latent.values(), lr=rate)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=rate, total_steps=steps, pct_start=0.1)

        best_obj = float('inf')
        best_state = None
        print(f'\n--- Stories minGRU-6 QAT fine-tune lam={lam} ({steps} steps, lr={rate}) ---', flush=True)
        for step in range(steps):
            q = quantized()
            bpb_l = batch_bpb(tr_data, q)
            p0_pen = train.nmos_penalty(latent, spec, q)
            loss = bpb_l + lam * p0_pen
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(latent.values(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for name, p in latent.items():
                    s = spec[name]
                    p.clamp_(0.0 if isinstance(s, tuple) and s[0] == 'nonneg' else -1.0, 1.0)
                if step % 1000 == 0 or step == steps - 1:
                    qv = quantized()
                    vbpb = sum(batch_bpb(va_data, qv).item() for _ in range(10)) / 10.0
                    vp0 = train.nmos_penalty(latent, spec, qv).item()
                    vobj = vbpb + lam * vp0
                    if step >= steps // 2 and vobj < best_obj:
                        best_obj = vobj
                        best_state = {k: v.detach().cpu().clone() for k, v in latent.items()}
                    print(f'  step {step:4d} ({time.time()-t0:5.1f}s): train {bpb_l.item():.3f} | valid {vbpb:.4f} bpb, p0={vp0:.4f}', flush=True)

        if best_state is not None:
            with torch.no_grad():
                for k, v in best_state.items():
                    latent[k].copy_(v.to(device))
        c_export = {name: c.long().cpu().numpy() for name, c in quantized().items()}
        pc_text = train.export({**c_export, 'GUMBEL': train.GUMBEL}, program + train.CHOOSE)
        out_pc = OUT_DIR / f'mingru6_gf180_qat_lam{lam}.pc'
        out_pc.write_text(pc_text)

        golf_out = verify_golf(out_pc, 'stories', valid_txt)
        bpb_exact = train.evaluate(pc_text, va_data.numpy(), windows=2048, device=device)
        hw = eval_pc_hardware(out_pc)
        s5 = hw['modes']['sym3_col_inv']['5p0']
        s3 = hw['modes']['sym3_col_inv']['3p3']
        d_nmos = round(100.0 * (s5['nmos'] - raw_ref_5v['nmos']) / raw_ref_5v['nmos'], 2)
        e5_ratio = round(raw_ref_5v['e_arr_fj_exact'] / s5['e_arr_fj_exact'], 3)
        e3_ratio = round(raw_ref_3v['e_arr_fj_exact'] / s3['e_arr_fj_exact'], 3)
        dt = round(time.time() - t0, 1)
        print(f'>>> {out_pc.name} ({dt}s): bpb={bpb_exact:.4f} (base {base_bpb:.4f}) | '
              f'sym3+col p0={s5["p0"]:.4f} (NMOS {d_nmos:+.1f}% vs base raw) | '
              f'5V E={s5["e_arr_fj"]:.1f} fJ ({e5_ratio:.2f}x), 3.3V E={s3["e_arr_fj"]:.1f} fJ ({e3_ratio:.2f}x) | '
              f'ANT1 cont_viol={hw["ant1_5v_sym3_col"]["cont_poly2_violating_rows"]} seg16_viol={hw["ant1_5v_sym3_col"]["seg16_poly2_violating_blocks"]}', flush=True)
        print(f'    golf.py: {golf_out.splitlines()[1] if len(golf_out.splitlines()) > 1 else golf_out}', flush=True)

        runs.append(dict(
            lam=lam,
            steps=steps,
            lr=rate,
            train_sec=dt,
            pc_path=str(out_pc.relative_to(ROOT)),
            bpb=round(bpb_exact, 4),
            delta_bpb=round(bpb_exact - base_bpb, 4),
            delta_nmos_pct_vs_base_raw=d_nmos,
            energy_ratio_5v_vs_base_raw=e5_ratio,
            energy_ratio_3v3_vs_base_raw=e3_ratio,
            hardware=hw,
            golf_output=golf_out,
        ))

    return dict(
        baseline=dict(
            pc_path=str(base_pc.relative_to(ROOT)),
            bpb=round(base_bpb, 4),
            hardware=base_hw,
            golf_output=base_golf,
        ),
        runs=runs,
    )


def main() -> None:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Running Full-Budget QAT Fine-Tuning on {device} (TF32={torch.backends.cuda.matmul.allow_tf32})', flush=True)
    chess_res = run_chess_finetune(device)
    stories_res = run_stories_finetune(device)
    out = dict(
        description='Full-accuracy converged QAT fine-tuning on models/chess-gf180.pc and models/mingru6-gf180.pc',
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        tf32_disabled=True,
        chess=chess_res,
        stories=stories_res,
    )
    out_path = OUT_DIR / 'full_budget_qat.json'
    out_path.write_text(json.dumps(out, indent=2) + '\n')
    print(f'\nWrote {out_path}', flush=True)


if __name__ == '__main__':
    main()
