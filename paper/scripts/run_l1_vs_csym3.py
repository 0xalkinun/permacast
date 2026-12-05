#!/usr/bin/env python3
"""Deliverable 2: Plain L1 Regularization & Magnitude Pruning vs. c_sym3 Staircase QAT.

Evaluates on BOTH:
  (A) CIFAR-10 ResNet-20 (3-bit, warm-started from out/paper1_v2/ckpt_resnet20_fp32.pt):
      - Plain L1 on pre-quantized coordinate: L_CE + lam * mean(|v|), 5 matched lambdas
      - Post-Training Magnitude Pruning on ckpt_resnet20_3b_lam0.00.pt at
        {30%, 50%, 65%, 75%, 80%}, both direct (0 ep) and short QAT recovery (15 ep)
      - Compared head-to-head against existing c_sym3 sweep in out/paper1_v2/resnet20_qat.json
  (B) Driving 5k (train_driving.py architecture: units=240, layers=4, ffn=256, spatial):
      - Plain L1 on pre-quantized coordinate: L_MAE + lam * mean(|v|), 5 matched lambdas
      - Compared head-to-head against existing c_sym3 sweep in out/nmos_qat/driving_lam_*.pc

Every model is verified exact-integer and evaluated through boards/gf180_rom.py 5.0V/3.3V BSIM3
under sym3 + col_inv (--encode auto).
"""
from __future__ import annotations

import copy
import json
import math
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

import driving_data as dd
import train
import train_driving
from boards.gf180_rom import RULES, encode_rom, plan_array
from ref import Model
from run_ablation import compile_banks, eval_bank_bsim3
from run_resnet20_qat import (
    QConv2d,
    ResNet20,
    codeword_histogram,
    convert_to_qat,
    eval_ant1_on_grids,
    evaluate_accuracy,
    build_rom_banks_and_verify_eval,
    get_cifar10_loaders,
    seed_everything,
    total_nmos_penalty,
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = True


def eval_banks_auto(banks: list[dict]) -> dict:
    out = {}
    grids_5v = []
    for volt in ('5p0', '3p3'):
        rule = RULES[volt]
        tot_bits = 0
        tot_nmos = 0
        tot_raw = 0
        e_weighted = 0.0
        min_ss = 1e9
        max_col_zr = 0.0
        for b in banks:
            rows, cols, col_mux = plan_array(len(b['words']), b['width'], rule, col_mux=b['cm_5v'])
            grid, info = encode_rom(b['words'], b['width'], rows, cols, col_mux, encode='auto', sym_bits=b['elem_bits'])
            if volt == '5p0':
                grids_5v.append((b['name'], grid))
            ev = eval_bank_bsim3(grid, rows, cols, b['width'], rule)
            tb = ev['total_bits']
            tot_bits += tb
            tot_nmos += ev['zero_bits']
            tot_raw += info['raw_zero_bits']
            e_weighted += ev['tt']['energy_per_array_bit_fj_exact'] * tb
            min_ss = min(min_ss, ev['ss']['est_fmax_mhz'])
            max_col_zr = max(max_col_zr, ev['max_col_zeros'] / rows)
        e_arr = e_weighted / tot_bits
        out[volt] = dict(
            n_banks=len(banks),
            total_bits=tot_bits,
            raw_nmos=tot_raw,
            nmos=tot_nmos,
            p0=round(tot_nmos / tot_bits, 4),
            e_arr_fj=round(e_arr, 1),
            e_arr_fj_exact=round(e_arr, 4),
            worst_ss_fmax_mhz=round(min_ss, 1),
            max_col_zero_ratio=round(max_col_zr, 4),
        )
    out['ant1_5v_auto'] = eval_ant1_on_grids(grids_5v, voltage='5p0')
    return out


def total_l1_v_penalty(model: ResNet20) -> torch.Tensor:
    """Mean |v| = |w / s| across all hidden QConv2d weights."""
    num = 0.0
    den = 0
    for mod in model.modules():
        if isinstance(mod, QConv2d):
            v, _ = mod._last_vq if mod._last_vq is not None else mod.quant_weight()[:2]
            num = num + v.abs().sum()
            den += v.numel()
    return num / den


def run_resnet20_l1_and_prune(device: str) -> dict:
    print('\n======================================================', flush=True)
    print('PART A: RESNET-20 (3-BIT) L1(v) & MAGNITUDE PRUNING VS c_sym3', flush=True)
    print('======================================================', flush=True)
    train_loader, test_loader = get_cifar10_loaders(batch_size=128, device=device)

    fp32_ckpt = ROOT / 'out/paper1_v2/ckpt_resnet20_fp32.pt'
    fp32_model = ResNet20().to(device)
    st_fp32 = torch.load(fp32_ckpt, map_location=device, weights_only=True)
    fp32_model.load_state_dict(st_fp32['model'])
    fp32_acc = evaluate_accuracy(fp32_model, test_loader, device)
    print(f'Loaded {fp32_ckpt.name}: FP32 test Top-1 = {fp32_acc:.2f}%', flush=True)

    # Load existing c_sym3 sweep for direct comparison
    r20_v2 = json.loads((ROOT / 'out/paper1_v2/resnet20_qat.json').read_text())
    csym3_ref = []
    lam0_raw_5v_nmos = None
    lam0_raw_5v_e = None
    lam0_raw_3v_e = None
    for row in r20_v2['sweep_3bit']:
        a5 = row['all_banks']['modes']['auto']['5p0']
        a3 = row['all_banks']['modes']['auto']['3p3']
        if row['lam'] == 0.0:
            lam0_raw_5v_nmos = row['all_banks']['modes']['none']['5p0']['zero_bits']
            lam0_raw_5v_e = row['all_banks']['modes']['none']['5p0']['e_arr_fj']
            lam0_raw_3v_e = row['all_banks']['modes']['none']['3p3']['e_arr_fj']
        csym3_ref.append(dict(
            lam=row['lam'],
            top1_pct=row['exact_int_test_top1_pct'],
            p0=round(a5['p0'], 4),
            nmos=a5['zero_bits'],
            e_5v_fj=a5['e_arr_fj'],
            e_3v3_fj=a3['e_arr_fj'],
            ss_5v_mhz=a5['min_ss_fmax_mhz'],
            hist=row['codeword_histogram'],
        ))

    # 1. Plain L1 on pre-quantized coordinate v = w/s
    l1_lambdas = [0.05, 0.12, 0.25, 0.50, 1.00]
    epochs = 60
    l1_runs = []
    for lam in l1_lambdas:
        t0 = time.time()
        seed_everything(130 + int(round(lam * 100)))
        model = convert_to_qat(fp32_model, bits=3).to(device)
        ckpt_out = OUT_DIR / f'ckpt_resnet20_3b_l1_lam{lam:.2f}.pt'
        if ckpt_out.exists():
            model.load_state_dict(torch.load(ckpt_out, map_location=device, weights_only=True)['model'])
            dt = 0.0
            print(f'  [ResNet20 L1 lam={lam:4.2f}] Loaded cached {ckpt_out.name}', flush=True)
        else:
            decay_params, nodecay_params = [], []
            for name, p in model.named_parameters():
                if 'log_scale' in name or 'bn' in name or name.endswith('bias'):
                    nodecay_params.append(p)
                else:
                    decay_params.append(p)
            opt = torch.optim.AdamW([
                {'params': decay_params, 'weight_decay': 1e-4},
                {'params': nodecay_params, 'weight_decay': 0.0},
            ], lr=1.5e-3, fused=True)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

            for ep in range(1, epochs + 1):
                model.train()
                for x, y in train_loader:
                    opt.zero_grad(set_to_none=True)
                    ce = F.cross_entropy(model(x), y)
                    pen = total_l1_v_penalty(model)
                    loss = ce + lam * pen
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
                if ep in (1, 30, epochs):
                    with torch.no_grad():
                        p0_est = total_nmos_penalty(model).item()
                    acc = evaluate_accuracy(model, test_loader, device)
                    print(f'  [ResNet20 L1 lam={lam:4.2f}] ep {ep:2d}/{epochs} ({time.time()-t0:4.1f}s): top1={acc:.2f}%, sym3_p0={p0_est:.4f}', flush=True)
            dt = round(time.time() - t0, 1)

        for mod in model.modules():
            if isinstance(mod, QConv2d):
                mod._last_vq = None
        exact_top1, banks, flat_hidden = build_rom_banks_and_verify_eval(model, 3, test_loader, device)
        hw = eval_banks_auto(banks)
        hist = codeword_histogram(flat_hidden, 3)
        if not ckpt_out.exists():
            torch.save({'model': model.state_dict(), 'lam_l1': lam, 'exact_top1': exact_top1}, ckpt_out)
        r5, r3 = hw['5p0'], hw['3p3']
        d_nmos = round(100.0 * (r5['nmos'] - lam0_raw_5v_nmos) / lam0_raw_5v_nmos, 2)
        e5_rat = round(lam0_raw_5v_e / r5['e_arr_fj_exact'], 3)
        e3_rat = round(lam0_raw_3v_e / r3['e_arr_fj_exact'], 3)
        print(f'>>> [ResNet20 L1 lam={lam:4.2f}] Top-1={exact_top1:.2f}% | sym3+col p0={r5["p0"]:.4f} ({d_nmos:+.1f}%) | '
              f'5V E={r5["e_arr_fj"]:.1f} fJ ({e5_rat:.2f}x) | 3.3V E={r3["e_arr_fj"]:.1f} fJ ({e3_rat:.2f}x) | '
              f'ss={r5["worst_ss_fmax_mhz"]:.1f} MHz', flush=True)
        l1_runs.append(dict(
            lam_l1=lam,
            train_sec=dt,
            exact_int_test_top1_pct=round(exact_top1, 2),
            delta_nmos_pct_vs_lam0_raw=d_nmos,
            energy_ratio_5v_vs_lam0_raw=e5_rat,
            energy_ratio_3v3_vs_lam0_raw=e3_rat,
            auto=hw,
            codeword_histogram=hist,
        ))

    # 2. Post-Training Magnitude Pruning on ckpt_resnet20_3b_lam0.00.pt (direct + 15ep recovery)
    lam0_ckpt = ROOT / 'out/paper1_v2/ckpt_resnet20_3b_lam0.00.pt'
    base_m = convert_to_qat(fp32_model, bits=3).to(device)
    base_m.load_state_dict(torch.load(lam0_ckpt, map_location=device, weights_only=True)['model'])

    prune_fracs = [0.30, 0.50, 0.65, 0.75, 0.80]
    prune_runs = []
    # Collect |v| globally across all hidden QConv2d layers
    with torch.no_grad():
        all_abs_v = []
        for mod in base_m.modules():
            if isinstance(mod, QConv2d):
                v = (mod.weight / mod.get_scale()).abs().reshape(-1)
                all_abs_v.append(v)
        all_abs_v = torch.cat(all_abs_v)

    for frac in prune_fracs:
        thresh = torch.quantile(all_abs_v, frac).item()
        pm = copy.deepcopy(base_m).to(device)
        masks = {}
        with torch.no_grad():
            for name, mod in pm.named_modules():
                if isinstance(mod, QConv2d):
                    v = (mod.weight / mod.get_scale()).abs()
                    m = (v > thresh).float()
                    masks[name] = m
                    mod.weight.mul_(m)
        # Direct evaluation (0 recovery epochs)
        direct_top1, direct_banks, direct_flat = build_rom_banks_and_verify_eval(pm, 3, test_loader, device)
        direct_hw = eval_banks_auto(direct_banks)
        direct_hist = codeword_histogram(direct_flat, 3)

        # Short QAT recovery (15 epochs with mask frozen)
        t0 = time.time()
        seed_everything(200 + int(round(frac * 100)))
        decay_params, nodecay_params = [], []
        for name, p in pm.named_parameters():
            if 'log_scale' in name or 'bn' in name or name.endswith('bias'):
                nodecay_params.append(p)
            else:
                decay_params.append(p)
        opt = torch.optim.AdamW([
            {'params': decay_params, 'weight_decay': 1e-4},
            {'params': nodecay_params, 'weight_decay': 0.0},
        ], lr=5e-4, fused=True)
        rec_epochs = 15
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rec_epochs, eta_min=1e-5)
        for ep in range(1, rec_epochs + 1):
            pm.train()
            for x, y in train_loader:
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(pm(x), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pm.parameters(), 2.0)
                opt.step()
                with torch.no_grad():
                    for name, mod in pm.named_modules():
                        if name in masks:
                            mod.weight.mul_(masks[name])
            sched.step()
        rec_dt = round(time.time() - t0, 1)
        pm.eval()
        for mod in pm.modules():
            if isinstance(mod, QConv2d):
                mod._last_vq = None
        rec_top1, rec_banks, rec_flat = build_rom_banks_and_verify_eval(pm, 3, test_loader, device)
        rec_hw = eval_banks_auto(rec_banks)
        rec_hist = codeword_histogram(rec_flat, 3)

        d5 = direct_hw['5p0']
        r5 = rec_hw['5p0']
        r3 = rec_hw['3p3']
        print(f'>>> [MagPrune {int(frac*100):2d}%] Direct: Top-1={direct_top1:.2f}%, p0={d5["p0"]:.4f}, 5V E={d5["e_arr_fj"]:.1f} fJ | '
              f'15ep-Rec ({rec_dt}s): Top-1={rec_top1:.2f}%, p0={r5["p0"]:.4f}, 5V E={r5["e_arr_fj"]:.1f} fJ, 3.3V E={r3["e_arr_fj"]:.1f} fJ', flush=True)

        prune_runs.append(dict(
            prune_frac=frac,
            direct=dict(
                exact_int_test_top1_pct=round(direct_top1, 2),
                delta_nmos_pct_vs_lam0_raw=round(100.0 * (d5['nmos'] - lam0_raw_5v_nmos) / lam0_raw_5v_nmos, 2),
                energy_ratio_5v_vs_lam0_raw=round(lam0_raw_5v_e / d5['e_arr_fj_exact'], 3),
                energy_ratio_3v3_vs_lam0_raw=round(lam0_raw_3v_e / direct_hw['3p3']['e_arr_fj_exact'], 3),
                auto=direct_hw,
                codeword_histogram=direct_hist,
            ),
            recovery_15ep=dict(
                train_sec=rec_dt,
                exact_int_test_top1_pct=round(rec_top1, 2),
                delta_nmos_pct_vs_lam0_raw=round(100.0 * (r5['nmos'] - lam0_raw_5v_nmos) / lam0_raw_5v_nmos, 2),
                energy_ratio_5v_vs_lam0_raw=round(lam0_raw_5v_e / r5['e_arr_fj_exact'], 3),
                energy_ratio_3v3_vs_lam0_raw=round(lam0_raw_3v_e / r3['e_arr_fj_exact'], 3),
                auto=rec_hw,
                codeword_histogram=rec_hist,
            ),
        ))

    return dict(
        fp32_top1_pct=round(fp32_acc, 2),
        lam0_raw_5v_nmos=lam0_raw_5v_nmos,
        lam0_raw_5v_e_arr_fj=lam0_raw_5v_e,
        lam0_raw_3v3_e_arr_fj=lam0_raw_3v_e,
        csym3_reference=csym3_ref,
        l1_v_sweep=l1_runs,
        mag_prune_sweep=prune_runs,
    )


def driving_l1_v_penalty(latent: dict, spec: dict, w0_mask: torch.Tensor | None) -> torch.Tensor:
    """Mean |v| = |p * 3.5 - 0.5| across all 2D asym3 weight matrices (exact same scope as nmos_penalty)."""
    num = 0.0
    den = 0
    for name, p in latent.items():
        if p.ndim != 2:
            continue
        if spec[name] == 'asym3':
            v = p * 3.5 - 0.5
            if name == 'W0' and w0_mask is not None:
                v = v * w0_mask
            num = num + v.abs().sum()
            den += p.numel()
    return num / den


def eval_driving_pc_weights_hist(pc_path: Path) -> dict:
    m = Model(pc_path.read_text())
    arrs = [m.const[n].reshape(-1) for n in m.const if m.const[n].ndim == 2 and m.range[n][0] >= -4 and m.range[n][1] <= 3]
    flat = np.concatenate(arrs).astype(np.int8)
    return codeword_histogram(flat, 3)


def run_driving_l1_vs_csym3(device: str) -> dict:
    print('\n======================================================', flush=True)
    print('PART B: DRIVING 5K L1(v) VS c_sym3', flush=True)
    print('======================================================', flush=True)
    train_bin = ROOT / 'data/driving-train.bin'
    valid_bin = ROOT / 'data/driving-valid.bin'

    # 1. Evaluate existing c_sym3 Driving 5k checkpoints
    csym3_lams = [0.0, 3.0, 10.0, 25.0, 60.0, 150.0]
    csym3_runs = []
    lam0_raw_5v_nmos = None
    lam0_raw_5v_e = None
    lam0_raw_3v_e = None

    for lam in csym3_lams:
        pc = ROOT / f'out/nmos_qat/driving_lam_{lam}.pc'
        mae, rmse, mae1, mae3 = train_driving.evaluate(pc.read_text(), valid_bin, device=device)
        banks = compile_banks(pc, max_bank_bits=786432)
        hw = eval_banks_auto(banks)
        if lam == 0.0:
            # Compute raw_2s baseline for exact ratios
            for volt in ('5p0', '3p3'):
                rule = RULES[volt]
                tb_tot = 0
                nmos_tot = 0
                ew = 0.0
                for b in banks:
                    rows, cols, cm = plan_array(len(b['words']), b['width'], rule, col_mux=b['cm_5v'])
                    g, _ = encode_rom(b['words'], b['width'], rows, cols, cm, encode='none', sym_bits=b['elem_bits'])
                    ev = eval_bank_bsim3(g, rows, cols, b['width'], rule)
                    tb_tot += ev['total_bits']
                    nmos_tot += ev['zero_bits']
                    ew += ev['tt']['energy_per_array_bit_fj_exact'] * ev['total_bits']
                if volt == '5p0':
                    lam0_raw_5v_nmos = nmos_tot
                    lam0_raw_5v_e = ew / tb_tot
                else:
                    lam0_raw_3v_e = ew / tb_tot
        r5, r3 = hw['5p0'], hw['3p3']
        hist = eval_driving_pc_weights_hist(pc)
        d_nmos = round(100.0 * (r5['nmos'] - lam0_raw_5v_nmos) / lam0_raw_5v_nmos, 2)
        e5_rat = round(lam0_raw_5v_e / r5['e_arr_fj_exact'], 3)
        e3_rat = round(lam0_raw_3v_e / r3['e_arr_fj_exact'], 3)
        print(f'  [Driving c_sym3 lam={lam:5.1f}] MAE={mae:.1f} cm (1s={mae1:.1f}, 3s={mae3:.1f}) | '
              f'sym3+col p0={r5["p0"]:.4f} ({d_nmos:+.1f}%) | 5V E={r5["e_arr_fj"]:.1f} fJ ({e5_rat:.2f}x) | 3.3V E={r3["e_arr_fj"]:.1f} fJ', flush=True)
        csym3_runs.append(dict(
            lam=lam,
            pc_path=str(pc.relative_to(ROOT)),
            mae_cm=round(mae, 2),
            rmse_cm=round(rmse, 2),
            mae_1s_cm=round(mae1, 2),
            mae_3s_cm=round(mae3, 2),
            delta_nmos_pct_vs_lam0_raw=d_nmos,
            energy_ratio_5v_vs_lam0_raw=e5_rat,
            energy_ratio_3v3_vs_lam0_raw=e3_rat,
            auto=hw,
            codeword_histogram=hist,
        ))

    # 2. Train Driving 5k with Plain L1(v) regularization
    tx, ty = dd.load_clips(train_bin)
    vx, vy = dd.load_clips(valid_bin)
    tx_t = torch.from_numpy(tx).to(device)
    ty_t = torch.from_numpy(ty.astype(np.float32)).to(device)
    vx_t = torch.from_numpy(vx.astype(np.float32)).to(device)
    vy_t = torch.from_numpy(vy.astype(np.float32)).to(device)

    l1_lams = [1.0, 3.0, 8.0, 20.0, 50.0]
    steps = 5000
    batch = 64
    rate = 6e-3
    dropout = 0.25
    l1_runs = []

    for lam in l1_lams:
        t0 = time.time()
        torch.manual_seed(0)
        consts, program, cfg = train_driving.driving_net(240, layers=4, ffn=256, bits=3, io_bits=3)
        spec = {name: s for name, (s, _) in consts.items()}
        latent = {name: t.to(device).requires_grad_() for name, (_, t) in consts.items()}
        w0_mask = train_driving.build_spatial_mask(240).to(device)

        def quantized():
            return {
                name: (train_driving.qweight_w0(t, spec[name], zero_mean=True, mask=w0_mask)
                       if name == 'W0' else train_driving.qweight(t, spec[name]))
                for name, t in latent.items()
            }

        opt = torch.optim.Adam(latent.values(), rate)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, rate, total_steps=steps)
        best_mae, best_state = float('inf'), None

        for step in range(steps):
            idx = torch.randint(0, len(tx_t), (batch,), device=device)
            xb = tx_t[idx].float()
            yb = ty_t[idx].clone()
            flip = torch.rand(batch, device=device) < 0.5
            if flip.any():
                xb[flip] = xb[flip].view(-1, dd.CLIP_LEN, dd.IMG_H, dd.IMG_W).flip(-1).reshape(-1, dd.CLIP_LEN, dd.INPUT_DIM)
                yb[flip] = -yb[flip]
            contrast = torch.empty((batch, 1, 1), device=device).uniform_(0.60, 1.50)
            bright = torch.empty((batch, 1, 1), device=device).uniform_(-35.0, 35.0)
            xb = (xb * contrast + bright).round().clamp(-128.0, 127.0)

            q = quantized()
            pred = train_driving.forward_fast(q, xb, cfg, dropout=dropout)
            mae_l = F.l1_loss(pred, yb)
            l1_pen = driving_l1_v_penalty(latent, spec, w0_mask)
            loss = mae_l + lam * l1_pen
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
                    qv = quantized()
                    vabs = 0.0
                    for i in range(0, len(vx_t), 64):
                        vp = train_driving.forward_fast(qv, vx_t[i:i + 64], cfg)
                        vabs += (vp - vy_t[i:i + 64]).abs().sum().item()
                    vmae = vabs / vy_t.numel()
                    if vmae < best_mae:
                        best_mae = vmae
                        best_state = {k: v.detach().cpu().clone() for k, v in latent.items()}
                    p0_cur = train.nmos_penalty(latent, spec, qv).item()
                    print(f'  [Driving L1 lam={lam:4.1f}] step {step:4d} ({time.time()-t0:4.1f}s): valid {vmae:.1f} cm (best {best_mae:.1f}), p0={p0_cur:.4f}', flush=True)

        if best_state is not None:
            with torch.no_grad():
                for k, v in best_state.items():
                    latent[k].copy_(v.to(device))
        c_export = {name: t.long().cpu().numpy() for name, t in quantized().items()}
        pc_text = train.export(c_export, program)
        out_pc = OUT_DIR / f'driving_l1_lam{lam}.pc'
        out_pc.write_text(pc_text)

        mae, rmse, mae1, mae3 = train_driving.evaluate(pc_text, valid_bin, device=device)
        banks = compile_banks(out_pc, max_bank_bits=786432)
        hw = eval_banks_auto(banks)
        hist = eval_driving_pc_weights_hist(out_pc)
        r5, r3 = hw['5p0'], hw['3p3']
        d_nmos = round(100.0 * (r5['nmos'] - lam0_raw_5v_nmos) / lam0_raw_5v_nmos, 2)
        e5_rat = round(lam0_raw_5v_e / r5['e_arr_fj_exact'], 3)
        e3_rat = round(lam0_raw_3v_e / r3['e_arr_fj_exact'], 3)
        dt = round(time.time() - t0, 1)
        print(f'>>> [Driving L1 lam={lam:4.1f}] ({dt}s) MAE={mae:.1f} cm (1s={mae1:.1f}, 3s={mae3:.1f}) | '
              f'sym3+col p0={r5["p0"]:.4f} ({d_nmos:+.1f}%) | 5V E={r5["e_arr_fj"]:.1f} fJ ({e5_rat:.2f}x) | 3.3V E={r3["e_arr_fj"]:.1f} fJ', flush=True)
        l1_runs.append(dict(
            lam_l1=lam,
            train_sec=dt,
            pc_path=str(out_pc.relative_to(ROOT)),
            mae_cm=round(mae, 2),
            rmse_cm=round(rmse, 2),
            mae_1s_cm=round(mae1, 2),
            mae_3s_cm=round(mae3, 2),
            delta_nmos_pct_vs_lam0_raw=d_nmos,
            energy_ratio_5v_vs_lam0_raw=e5_rat,
            energy_ratio_3v3_vs_lam0_raw=e3_rat,
            auto=hw,
            codeword_histogram=hist,
        ))

    return dict(
        lam0_raw_5v_nmos=lam0_raw_5v_nmos,
        lam0_raw_5v_e_arr_fj=round(lam0_raw_5v_e, 4),
        lam0_raw_3v3_e_arr_fj=round(lam0_raw_3v_e, 4),
        csym3_reference=csym3_runs,
        l1_v_sweep=l1_runs,
    )


def main() -> None:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Running L1 & Magnitude Pruning vs c_sym3 on {device} (TF32={torch.backends.cuda.matmul.allow_tf32})', flush=True)
    r20 = run_resnet20_l1_and_prune(device)
    drv = run_driving_l1_vs_csym3(device)
    out = dict(
        description='Plain L1(v) regularization & magnitude pruning vs c_sym3 staircase QAT (ResNet-20 3b + Driving 5k)',
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        tf32_disabled=True,
        resnet20_3b=r20,
        driving_5k=drv,
    )
    out_path = OUT_DIR / 'l1_vs_csym3.json'
    out_path.write_text(json.dumps(out, indent=2) + '\n')
    print(f'\nWrote {out_path}', flush=True)


if __name__ == '__main__':
    main()
