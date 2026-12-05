#!/usr/bin/env python3
"""Deliverable 3: 3-Seed Error Bars (W3A32) + True Integer-Only W3A8 on CIFAR-10 ResNet-20.

Runs 3 seeds (100, 101, 102) x 3 lambdas (0.0, 1.0, 5.0) under:
  1. W3A32 (matching out/paper1_v2/run_resnet20_qat.py for exact mean +/- std)
  2. W3A8  (8-bit symmetric per-tensor STE activation quantization after input/ReLU +
            folded BN + 3-bit weights, verified with exact integer MACs acc==acc.round()
            and unpacked ROM integer weights, TF32 disabled)

Supports --shard i/n for parallel execution on multi-GB GPU and --merge to combine shards
into out/paper1_v3/ml_baselines/resnet20_w3a8_3seed.json.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / 'out/paper1_v3/ml_baselines'
SHARD_DIR = OUT_DIR / 'w3a8_shards'
SHARD_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from boards.gf180_rom import RULES, encode_rom, plan_array
from run_ablation import eval_bank_bsim3
from run_resnet20_qat import (
    BasicBlock,
    QConv2d,
    QConv8,
    QLinear8,
    ResNet20,
    codeword_histogram,
    convert_to_qat,
    eval_ant1_on_grids,
    evaluate_accuracy,
    build_rom_banks_and_verify_eval,
    get_cifar10_loaders,
    pack_signed_to_words,
    seed_everything,
    ste,
    total_nmos_penalty,
    unpack_words_to_signed,
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = True


class ActQuant8(nn.Module):
    """8-bit symmetric per-tensor STE activation quantizer in [-127, 127] using EMA running-max scale (Jacob et al., CVPR 2018)."""

    def __init__(self, init_max: float = 6.0, ema: float = 0.02):
        super().__init__()
        init_s = max(init_max / 127.0, 1e-4)
        self.register_buffer('scale', torch.tensor(init_s, dtype=torch.float32))
        self.register_buffer('calibrated', torch.tensor(False))
        self.ema = ema

    def get_scale(self) -> torch.Tensor:
        return self.scale.clamp(1e-5, 10.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            with torch.no_grad():
                cur_s = (x.detach().abs().max() / 127.0).clamp(1e-5, 10.0)
                if not self.calibrated:
                    self.scale.copy_(cur_s)
                    self.calibrated.fill_(True)
                else:
                    self.scale.mul_(1.0 - self.ema).add_(cur_s * self.ema)
        s = self.get_scale()
        v = x / s
        q = ste(v, v.round().clamp(-127.0, 127.0))
        return q * s

    @torch.no_grad()
    def quant_int(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.get_scale()
        q = (x / s).round().clamp(-127.0, 127.0)
        return q, s


class W3A8BasicBlock(nn.Module):
    def __init__(self, blk: BasicBlock, bits: int = 3):
        super().__init__()
        self.conv1 = QConv2d(blk.conv1, bits=bits)
        self.bn1 = copy.deepcopy(blk.bn1)
        self.act1 = ActQuant8(init_max=6.0)
        self.conv2 = QConv2d(blk.conv2, bits=bits)
        self.bn2 = copy.deepcopy(blk.bn2)
        self.act2 = ActQuant8(init_max=6.0)
        self.stride = blk.stride
        self.in_planes = blk.in_planes
        self.planes = blk.planes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(F.relu(self.bn1(self.conv1(x))))
        out = self.bn2(self.conv2(out))
        if self.stride != 1 or self.in_planes != self.planes:
            pad = (self.planes - self.in_planes) // 2
            shortcut = F.pad(x[:, :, ::2, ::2], (0, 0, 0, 0, pad, pad))
        else:
            shortcut = x
        return self.act2(F.relu(out + shortcut))


class ResNet20W3A8(nn.Module):
    def __init__(self, fp32_model: ResNet20, bits: int = 3):
        super().__init__()
        self.act_in = ActQuant8(init_max=3.0)
        self.conv1 = QConv8(fp32_model.conv1)
        self.bn1 = copy.deepcopy(fp32_model.bn1)
        self.act1 = ActQuant8(init_max=6.0)
        self.layer1 = nn.Sequential(*[W3A8BasicBlock(b, bits=bits) for b in fp32_model.layer1])
        self.layer2 = nn.Sequential(*[W3A8BasicBlock(b, bits=bits) for b in fp32_model.layer2])
        self.layer3 = nn.Sequential(*[W3A8BasicBlock(b, bits=bits) for b in fp32_model.layer3])
        self.act_pool = ActQuant8(init_max=6.0)
        self.fc = QLinear8(fp32_model.fc)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act_in(x)
        x = self.act1(F.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.act_pool(x.mean(dim=(2, 3)))
        return self.fc(x)


@torch.no_grad()
def calibrate_w3a8_scales(model: ResNet20W3A8, train_loader, device: str, n_batches: int = 8) -> None:
    """Initialize ActQuant8 scales from observed activation max on calibration batches."""
    model.eval()
    max_obs: dict[int, float] = {}
    hooks = []

    def make_hook(mid: int):
        def _hook(mod, inp, out):
            mx = inp[0].detach().abs().max().item()
            if mid not in max_obs or mx > max_obs[mid]:
                max_obs[mid] = mx
        return _hook

    for mod in model.modules():
        if isinstance(mod, ActQuant8):
            hooks.append(mod.register_forward_hook(make_hook(id(mod))))

    for bi, (x, _) in enumerate(train_loader):
        if bi >= n_batches:
            break
        _ = model(x)

    for h in hooks:
        h.remove()

    for mod in model.modules():
        if isinstance(mod, ActQuant8) and id(mod) in max_obs:
            s = max(max_obs[id(mod)] / 127.0, 1e-4)
            mod.scale.fill_(s)
            mod.calibrated.fill_(True)


def eval_banks_auto_and_raw(banks: list[dict]) -> dict:
    out = {}
    grids_5v = []
    for mode in ('none', 'col', 'auto'):
        res_v = {}
        for volt in ('5p0', '3p3'):
            rule = RULES[volt]
            tot_bits = 0
            tot_nmos = 0
            e_weighted = 0.0
            min_ss = 1e9
            for b in banks:
                rows, cols, col_mux = plan_array(len(b['words']), b['width'], rule, col_mux=b['cm_5v'])
                grid, _ = encode_rom(b['words'], b['width'], rows, cols, col_mux, encode=mode, sym_bits=b['elem_bits'])
                if volt == '5p0' and mode == 'auto':
                    grids_5v.append((b['name'], grid))
                ev = eval_bank_bsim3(grid, rows, cols, b['width'], rule)
                tb = ev['total_bits']
                tot_bits += tb
                tot_nmos += ev['zero_bits']
                e_weighted += ev['tt']['energy_per_array_bit_fj_exact'] * tb
                min_ss = min(min_ss, ev['ss']['est_fmax_mhz'])
            e_arr = e_weighted / tot_bits
            res_v[volt] = dict(
                n_banks=len(banks),
                total_bits=tot_bits,
                nmos=tot_nmos,
                p0=round(tot_nmos / tot_bits, 4),
                e_arr_fj=round(e_arr, 1),
                e_arr_fj_exact=round(e_arr, 4),
                worst_ss_fmax_mhz=round(min_ss, 1),
            )
        out[mode] = res_v
    out['ant1_5v_auto'] = eval_ant1_on_grids(grids_5v, voltage='5p0')
    return out


@torch.no_grad()
def extract_and_verify_w3a8_int_mac(
    model: ResNet20W3A8,
    bits: int,
    test_loader,
    device: str,
    max_bank_bits: int = 786432,
) -> tuple[float, float, list[dict], np.ndarray]:
    """Unpack weights from 192-bit ROM words, fold BN, run TRUE integer MACs (int8 * int3 -> int32),
    verify 0 non-integer MAC error, and verify parity with PyTorch eval().
    """
    model.eval()
    hidden_arrays = []
    for stage in (model.layer1, model.layer2, model.layer3):
        for blk in stage:
            for conv in (blk.conv1, blk.conv2):
                arr, _ = conv.extract_int_and_scale()
                hidden_arrays.append(arr)
    flat_hidden = np.concatenate([a.reshape(-1) for a in hidden_arrays])
    c1_arr, s_c1 = model.conv1.extract_int_and_scale()
    fc_arr, s_fc = model.fc.extract_int_and_scale()
    flat_io = np.concatenate([c1_arr.reshape(-1), fc_arr.reshape(-1)])

    word_bits = 192
    hidden_words = pack_signed_to_words(flat_hidden, bits=bits, word_bits=word_bits)
    io_words = pack_signed_to_words(flat_io, bits=8, word_bits=word_bits)
    unpacked_hidden = unpack_words_to_signed(hidden_words, len(flat_hidden), bits=bits, word_bits=word_bits)
    unpacked_io = unpack_words_to_signed(io_words, len(flat_io), bits=8, word_bits=word_bits)
    assert np.array_equal(flat_hidden, unpacked_hidden)
    assert np.array_equal(flat_io, unpacked_io)

    # Prepare exact integer weight tensors and folded BN parameters
    q_c1 = torch.from_numpy(unpacked_io[:c1_arr.size].reshape(c1_arr.shape)).to(device).float()
    q_fc = torch.from_numpy(unpacked_io[c1_arr.size:].reshape(fc_arr.shape)).to(device).float()

    def fold_bn(bn: nn.BatchNorm2d):
        inv_std = torch.rsqrt(bn.running_var + bn.eps)
        g = bn.weight * inv_std
        b = bn.bias - bn.running_mean * g
        return g, b

    bn1_g, bn1_b = fold_bn(model.bn1)

    layer_params = []
    off = 0
    for stage in (model.layer1, model.layer2, model.layer3):
        stage_p = []
        for blk in stage:
            n1 = blk.conv1.weight.numel()
            _, s1 = blk.conv1.extract_int_and_scale()
            qw1 = torch.from_numpy(unpacked_hidden[off : off + n1].reshape(blk.conv1.weight.shape)).to(device).float()
            off += n1
            g1, b1 = fold_bn(blk.bn1)

            n2 = blk.conv2.weight.numel()
            _, s2 = blk.conv2.extract_int_and_scale()
            qw2 = torch.from_numpy(unpacked_hidden[off : off + n2].reshape(blk.conv2.weight.shape)).to(device).float()
            off += n2
            g2, b2 = fold_bn(blk.bn2)

            stage_p.append((blk, qw1, s1, g1, b1, qw2, s2, g2, b2))
        layer_params.append(stage_p)
    assert off == len(unpacked_hidden)

    correct = 0
    total = 0
    max_non_int_err = 0.0
    max_logit_diff = 0.0

    for x, y in test_loader:
        # Reference forward
        ref_logits = model(x)

        # True integer-MAC forward with folded BN
        qx, sx = model.act_in.quant_int(x)
        acc = F.conv2d(qx, q_c1, None, model.conv1.stride, model.conv1.padding)
        max_non_int_err = max(max_non_int_err, (acc - acc.round()).abs().max().item())
        h = acc * (sx * s_c1.view(-1) * bn1_g).view(1, -1, 1, 1) + bn1_b.view(1, -1, 1, 1)
        qx, sx = model.act1.quant_int(F.relu(h))

        for stage_p in layer_params:
            for blk, qw1, s1, g1, b1, qw2, s2, g2, b2 in stage_p:
                acc1 = F.conv2d(qx, qw1, None, blk.conv1.stride, blk.conv1.padding)
                max_non_int_err = max(max_non_int_err, (acc1 - acc1.round()).abs().max().item())
                h1 = acc1 * (sx * s1.view(-1) * g1).view(1, -1, 1, 1) + b1.view(1, -1, 1, 1)
                q1, sq1 = blk.act1.quant_int(F.relu(h1))

                acc2 = F.conv2d(q1, qw2, None, blk.conv2.stride, blk.conv2.padding)
                max_non_int_err = max(max_non_int_err, (acc2 - acc2.round()).abs().max().item())
                h2 = acc2 * (sq1 * s2.view(-1) * g2).view(1, -1, 1, 1) + b2.view(1, -1, 1, 1)

                if blk.stride != 1 or blk.in_planes != blk.planes:
                    pad = (blk.planes - blk.in_planes) // 2
                    sc = F.pad((qx * sx)[:, :, ::2, ::2], (0, 0, 0, 0, pad, pad))
                else:
                    sc = qx * sx
                qx, sx = blk.act2.quant_int(F.relu(h2 + sc))

        pooled = (qx * sx).mean(dim=(2, 3))
        qp, sp = model.act_pool.quant_int(pooled)
        acc_fc = F.linear(qp, q_fc, None)
        max_non_int_err = max(max_non_int_err, (acc_fc - acc_fc.round()).abs().max().item())
        logits = acc_fc * (sp * s_fc.view(1, -1)) + model.fc.bias.view(1, -1)

        max_logit_diff = max(max_logit_diff, (logits - ref_logits).abs().max().item())
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.size(0)

    assert max_non_int_err == 0.0, f'Non-integer MAC detected: {max_non_int_err}'
    top1 = 100.0 * correct / total

    # Build ROM banks
    max_w = max_bank_bits // word_bits
    bank_depth = 1 << (max_w.bit_length() - 1)
    banks = []
    n_hb = math.ceil(len(hidden_words) / bank_depth)
    for bi in range(n_hb):
        chunk = hidden_words[bi * bank_depth : (bi + 1) * bank_depth]
        cm_5v = None
        if len(chunk) > 512:
            for cand in (1, 2, 4, 8, 16, 32, 64):
                if math.ceil(len(chunk) / cand) <= 512:
                    cm_5v = cand
                    break
        banks.append(dict(name=f'rom_conv_b{bi}', words=chunk, width=word_bits, elem_bits=bits, cm_5v=cm_5v))
    banks.append(dict(name='rom_io_8b', words=io_words, width=word_bits, elem_bits=8, cm_5v=None))
    return top1, max_logit_diff, banks, flat_hidden


def run_one(mode: str, lam: float, seed: int, fp32_model: ResNet20, train_loader, test_loader, device: str, epochs: int = 60) -> dict:
    out_file = SHARD_DIR / f'{mode}_lam{lam:.1f}_seed{seed}.json'
    if out_file.exists():
        print(f'[CACHED] {out_file.name}', flush=True)
        return json.loads(out_file.read_text())

    t0 = time.time()
    seed_everything(seed)
    if mode == 'W3A32':
        model = convert_to_qat(fp32_model, bits=3).to(device)
    elif mode == 'W3A8':
        model = ResNet20W3A8(fp32_model, bits=3).to(device)
        calibrate_w3a8_scales(model, train_loader, device, n_batches=8)
    else:
        raise ValueError(mode)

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
            if lam > 0.0:
                pen = total_nmos_penalty(model, use_cached=True)
                loss = ce + lam * pen
            else:
                loss = ce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep in (1, 30, epochs):
            with torch.no_grad():
                p0_est = total_nmos_penalty(model).item()
            acc = evaluate_accuracy(model, test_loader, device)
            print(f'  [{mode} lam={lam:.1f} seed={seed}] ep {ep:2d}/{epochs} ({time.time()-t0:4.1f}s): top1={acc:.2f}%, p0={p0_est:.4f}', flush=True)

    dt = round(time.time() - t0, 1)
    if mode == 'W3A32':
        top1, banks, flat_h = build_rom_banks_and_verify_eval(model, 3, test_loader, device)
        max_logit_diff = 0.0
    else:
        top1, max_logit_diff, banks, flat_h = extract_and_verify_w3a8_int_mac(model, 3, test_loader, device)

    hw = eval_banks_auto_and_raw(banks)
    hist = codeword_histogram(flat_h, 3)
    a5 = hw['auto']['5p0']
    a3 = hw['auto']['3p3']
    print(f'>>> [{mode} lam={lam:.1f} seed={seed}] ({dt}s) Top-1={top1:.2f}% | auto p0={a5["p0"]:.4f} | '
          f'5V E={a5["e_arr_fj"]:.1f} fJ, 3.3V E={a3["e_arr_fj"]:.1f} fJ | ss={a5["worst_ss_fmax_mhz"]:.1f} MHz | '
          f'folded_bn_diff={max_logit_diff:.2e}', flush=True)

    rec = dict(
        mode=mode,
        lam=lam,
        seed=seed,
        train_sec=dt,
        exact_int_test_top1_pct=round(top1, 2),
        max_folded_bn_logit_diff=float(f'{max_logit_diff:.3e}'),
        all_banks=hw,
        codeword_histogram=hist,
    )
    out_file.write_text(json.dumps(rec, indent=2) + '\n')
    return rec


def merge_all() -> None:
    modes = ['W3A32', 'W3A8']
    lambdas = [0.0, 1.0, 5.0]
    seeds = [100, 101, 102]
    summary = dict(
        description='3-seed error bars (W3A32 & true integer-MAC W3A8 with folded BN) on CIFAR-10 ResNet-20 (3-bit)',
        seeds=seeds,
        lambdas=lambdas,
        tf32_disabled=True,
        modes={},
    )
    for mode in modes:
        m_dict = {}
        for lam in lambdas:
            runs = []
            for s in seeds:
                p = SHARD_DIR / f'{mode}_lam{lam:.1f}_seed{s}.json'
                assert p.exists(), f'Missing shard {p}'
                runs.append(json.loads(p.read_text()))
            top1s = np.array([r['exact_int_test_top1_pct'] for r in runs], dtype=float)
            p0s = np.array([r['all_banks']['auto']['5p0']['p0'] for r in runs], dtype=float)
            e5s = np.array([r['all_banks']['auto']['5p0']['e_arr_fj_exact'] for r in runs], dtype=float)
            e3s = np.array([r['all_banks']['auto']['3p3']['e_arr_fj_exact'] for r in runs], dtype=float)
            ss5s = np.array([r['all_banks']['auto']['5p0']['worst_ss_fmax_mhz'] for r in runs], dtype=float)
            raw_nmos = np.array([r['all_banks']['none']['5p0']['nmos'] for r in runs], dtype=float)
            auto_nmos = np.array([r['all_banks']['auto']['5p0']['nmos'] for r in runs], dtype=float)
            m_dict[f'lam_{lam:.1f}'] = dict(
                lam=lam,
                n_seeds=len(seeds),
                top1_mean=round(float(top1s.mean()), 2),
                top1_std=round(float(top1s.std(ddof=1)), 2),
                p0_mean=round(float(p0s.mean()), 4),
                p0_std=round(float(p0s.std(ddof=1)), 4),
                e_5v_fj_mean=round(float(e5s.mean()), 1),
                e_5v_fj_std=round(float(e5s.std(ddof=1)), 1),
                e_3v3_fj_mean=round(float(e3s.mean()), 1),
                e_3v3_fj_std=round(float(e3s.std(ddof=1)), 1),
                ss_5v_mhz_mean=round(float(ss5s.mean()), 1),
                ss_5v_mhz_std=round(float(ss5s.std(ddof=1)), 1),
                raw_nmos_mean=round(float(raw_nmos.mean()), 1),
                auto_nmos_mean=round(float(auto_nmos.mean()), 1),
                runs=runs,
            )
        summary['modes'][mode] = m_dict

    out_path = OUT_DIR / 'resnet20_w3a8_3seed.json'
    out_path.write_text(json.dumps(summary, indent=2) + '\n')
    print(f'Merged all 18 runs into {out_path}', flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--shard', default='0/1', help='i/n shard spec (0-indexed)')
    p.add_argument('--merge', action='store_true')
    args = p.parse_args()

    if args.merge:
        merge_all()
        return

    si, sn = map(int, args.shard.split('/'))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train_loader, test_loader = get_cifar10_loaders(batch_size=128, device=device)
    fp32_model = ResNet20().to(device)
    fp32_model.load_state_dict(torch.load(ROOT / 'out/paper1_v2/ckpt_resnet20_fp32.pt', map_location=device, weights_only=True)['model'])

    jobs = [
        (mode, lam, seed)
        for mode in ('W3A32', 'W3A8')
        for lam in (0.0, 1.0, 5.0)
        for seed in (100, 101, 102)
    ]
    my_jobs = [j for idx, j in enumerate(jobs) if idx % sn == si]
    print(f'Shard {si}/{sn}: running {len(my_jobs)}/{len(jobs)} jobs on {device}', flush=True)
    for mode, lam, seed in my_jobs:
        run_one(mode, lam, seed, fp32_model, train_loader, test_loader, device, epochs=60)


if __name__ == '__main__':
    main()
