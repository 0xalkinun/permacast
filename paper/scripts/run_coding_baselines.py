#!/usr/bin/env python3
"""Deliverable 1: Full Coding Baseline Audit for Paper 1 (PER-5).

Evaluates 7 coding schemes (+ supplementary fixed+col_inv & std_gray_inv) through
the exact boards/gf180_rom.py 5.0 V and 3.3 V BSIM3 energy & ss Fmax equations
(rows <= 512, <= 768 Kb banks) across Chess, Language (Stories), Driving, and
CIFAR-10 ResNet-20 (2b/3b/4b).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / 'out/paper1_v3/ml_baselines'
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from boards.gf180_rom import (
    RULES,
    _apply_col_inv,
    _balanced_codes,
    build_bit_matrix,
    encode_rom,
    plan_array,
)
from run_ablation import compile_banks, encode_sym_only, eval_bank_bsim3
from run_resnet20_qat import ResNet20, convert_to_qat, pack_signed_to_words


def _u_to_signed(u: int, k: int) -> int:
    half = 1 << (k - 1)
    return u - (1 << k) if u >= half else u


def make_inv_signmag_lut(k: int) -> list[int]:
    """Exact minimal-NMOS inverted sign-magnitude LUT on k-bit two's-complement symbols.

    For k=3:
      0 -> 111 (0 NMOS), +1 -> 110 (1), -1 -> 011 (1), +2 -> 101 (1),
      +3 -> 100 (2), -2 -> 010 (2), -3 -> 001 (2), -4 -> 000 (3).
    For general k:
      MSB = 1 if w >= 0 else 0
      mag_bits = (~w) & ((1<<(k-1))-1)          if w >= 0
               = (~(|w|-1)) & ((1<<(k-1))-1)    if w < 0
    Bijective on all 2^k two's-complement codewords (no wasted -0).
    """
    n = 1 << k
    mag_mask = (1 << (k - 1)) - 1
    lut = [0] * n
    for u in range(n):
        w = _u_to_signed(u, k)
        if w >= 0:
            code = (1 << (k - 1)) | ((~w) & mag_mask)
        else:
            code = (~((-w) - 1)) & mag_mask
        lut[u] = code
    assert len(set(lut)) == n, f'inv_signmag LUT not bijective for k={k}'
    return lut


def make_shifted_gray_lut(k: int) -> list[int]:
    """Fixed balanced magnitude-ranked LUT (shifted Gray, no per-bank histogramming).

    Maps signed values sorted by (|w|, 0 if w <= 0 else 1) onto _balanced_codes(k).
    For k=3:
      0 -> 111 (0 NMOS), -1 -> 110 (1), +1 -> 101 (1), -2 -> 011 (1),
      +2 -> 100 (2), -3 -> 010 (2), +3 -> 001 (2), -4 -> 000 (3).
    """
    n = 1 << k
    order = sorted(range(n), key=lambda u: (abs(_u_to_signed(u, k)), 0 if _u_to_signed(u, k) <= 0 else 1))
    codes = _balanced_codes(k)
    lut = [0] * n
    for u, c in zip(order, codes):
        lut[u] = c
    assert len(set(lut)) == n, f'shifted_gray LUT not bijective for k={k}'
    return lut


def make_std_gray_inv_lut(k: int) -> list[int]:
    """Standard inverted Gray code on two's-complement bits: c(u) = ~(u ^ (u >> 1)).

    Maps 0 -> 111 (0 NMOS), +1 -> 110 (1), +2 -> 100 (2), +3 -> 101 (1),
    -4 -> 001 (2), -3 -> 000 (3), -2 -> 010 (2), -1 -> 011 (1).
    """
    n = 1 << k
    mask = n - 1
    lut = [(~(u ^ (u >> 1))) & mask for u in range(n)]
    assert len(set(lut)) == n, f'std_gray_inv LUT not bijective for k={k}'
    return lut


def apply_fixed_sym_lut(
    words: list[int],
    word_bits: int,
    rows: int,
    cols: int,
    col_mux: int,
    elem_bits: int | None,
    lut_fn,
    with_col_inv: bool = False,
    mode_name: str = 'fixed',
) -> tuple[list[list[int]], dict]:
    raw_grid = build_bit_matrix(words, word_bits, rows, cols, col_mux)
    raw_zeros = sum(1 for r in range(rows) for c in range(cols) if raw_grid[r][c] == 0)
    k = elem_bits
    if k in (2, 3, 4) and word_bits % k == 0:
        lut = lut_fn(k)
        dec = [0] * (1 << k)
        for u, c in enumerate(lut):
            dec[c] = u
        n_sym = word_bits // k
        mask = (1 << k) - 1
        enc_words = []
        for w in words:
            nw = 0
            for i in range(n_sym):
                nw |= lut[(w >> (i * k)) & mask] << (i * k)
            enc_words.append(nw)
        # Roundtrip check on first word
        if words:
            chk = 0
            for i in range(n_sym):
                chk |= dec[(enc_words[0] >> (i * k)) & mask] << (i * k)
            assert chk == words[0], f'{mode_name} roundtrip failed!'
        grid = build_bit_matrix(enc_words, word_bits, rows, cols, col_mux)
        if with_col_inv:
            grid, ci = _apply_col_inv(grid, len(words), rows, cols, col_mux)
        else:
            ci = [0] * cols
        return grid, dict(mode=mode_name, raw_zero_bits=raw_zeros, col_inv=ci, sym_bits=k, dec_lut=dec)
    # Non-k-bit auxiliary banks (biases, scales, 8-bit IO)
    if with_col_inv:
        grid, ci = _apply_col_inv(raw_grid, len(words), rows, cols, col_mux)
        return grid, dict(mode='col', raw_zero_bits=raw_zeros, col_inv=ci, sym_bits=None, dec_lut=None)
    return raw_grid, dict(mode='none', raw_zero_bits=raw_zeros, col_inv=[0] * cols, sym_bits=None, dec_lut=None)


def encode_inv_2s(
    words: list[int], word_bits: int, rows: int, cols: int, col_mux: int
) -> tuple[list[list[int]], dict]:
    """Zero-area bitwise inversion (~w) on every valid word (tail stays 1 / no NMOS)."""
    raw_grid = build_bit_matrix(words, word_bits, rows, cols, col_mux)
    raw_zeros = sum(1 for r in range(rows) for c in range(cols) if raw_grid[r][c] == 0)
    mask = (1 << word_bits) - 1
    inv_words = [w ^ mask for w in words]
    grid = build_bit_matrix(inv_words, word_bits, rows, cols, col_mux)
    return grid, dict(mode='inv_2s', raw_zero_bits=raw_zeros, col_inv=[1] * cols, sym_bits=None, dec_lut=None)


SCHEMES = [
    'raw_2s',
    'inv_2s',
    'col_inv',
    'inv_signmag',
    'shifted_gray',
    'std_gray_inv',
    'symk',
    'symk_col',
    'inv_signmag_col',
    'shifted_gray_col',
]


def encode_bank_scheme(b: dict, rows: int, cols: int, col_mux: int, scheme: str):
    w, wb, eb = b['words'], b['width'], b['elem_bits']
    if scheme == 'raw_2s':
        return encode_rom(w, wb, rows, cols, col_mux, encode='none', sym_bits=eb)
    if scheme == 'inv_2s':
        return encode_inv_2s(w, wb, rows, cols, col_mux)
    if scheme == 'col_inv':
        return encode_rom(w, wb, rows, cols, col_mux, encode='col', sym_bits=eb)
    if scheme == 'inv_signmag':
        return apply_fixed_sym_lut(w, wb, rows, cols, col_mux, eb, make_inv_signmag_lut, False, 'inv_signmag')
    if scheme == 'inv_signmag_col':
        return apply_fixed_sym_lut(w, wb, rows, cols, col_mux, eb, make_inv_signmag_lut, True, 'inv_signmag+col')
    if scheme == 'shifted_gray':
        return apply_fixed_sym_lut(w, wb, rows, cols, col_mux, eb, make_shifted_gray_lut, False, 'shifted_gray')
    if scheme == 'shifted_gray_col':
        return apply_fixed_sym_lut(w, wb, rows, cols, col_mux, eb, make_shifted_gray_lut, True, 'shifted_gray+col')
    if scheme == 'std_gray_inv':
        return apply_fixed_sym_lut(w, wb, rows, cols, col_mux, eb, make_std_gray_inv_lut, False, 'std_gray_inv')
    if scheme == 'symk':
        return encode_sym_only(w, wb, rows, cols, col_mux, eb)
    if scheme == 'symk_col':
        return encode_rom(w, wb, rows, cols, col_mux, encode='auto', sym_bits=eb)
    raise ValueError(f'Unknown scheme {scheme}')


def evaluate_banks_scheme(banks: list[dict], scheme: str) -> dict:
    res = {}
    for volt in ('5p0', '3p3'):
        rule = RULES[volt]
        tot_bits = 0
        tot_raw = 0
        tot_nmos = 0
        e_weighted_exact = 0.0
        min_ss_fmax = 1e9
        max_col_zero_ratio = 0.0
        col_inv_total = 0
        for b in banks:
            cm = b['cm_5v']
            rows, cols, col_mux = plan_array(len(b['words']), b['width'], rule, col_mux=cm)
            grid, info = encode_bank_scheme(b, rows, cols, col_mux, scheme)
            ev = eval_bank_bsim3(grid, rows, cols, b['width'], rule)
            tb = ev['total_bits']
            tot_bits += tb
            tot_raw += info['raw_zero_bits']
            tot_nmos += ev['zero_bits']
            e_weighted_exact += ev['tt']['energy_per_array_bit_fj_exact'] * tb
            min_ss_fmax = min(min_ss_fmax, ev['ss']['est_fmax_mhz'])
            max_col_zero_ratio = max(max_col_zero_ratio, ev['max_col_zeros'] / rows)
            col_inv_total += sum(info['col_inv'])
        e_arr = e_weighted_exact / tot_bits
        res[volt] = dict(
            n_banks=len(banks),
            total_bits=tot_bits,
            raw_nmos=tot_raw,
            nmos=tot_nmos,
            p0=round(tot_nmos / tot_bits, 4),
            e_arr_fj=round(e_arr, 1),
            e_arr_fj_exact=round(e_arr, 4),
            worst_ss_fmax_mhz=round(min_ss_fmax, 1),
            max_col_zero_ratio=round(max_col_zero_ratio, 4),
            col_inv_count=col_inv_total,
        )
    return res


def load_resnet20_banks(ckpt_path: Path, bits: int, max_bank_bits: int = 786432) -> list[dict]:
    fp32 = ResNet20()
    m = convert_to_qat(fp32, bits=bits)
    st = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    m.load_state_dict(st['model'])
    m.eval()

    hidden_arrays = []
    for stage in (m.layer1, m.layer2, m.layer3):
        for blk in stage:
            for conv in (blk.conv1, blk.conv2):
                arr, _ = conv.extract_int_and_scale()
                hidden_arrays.append(arr)
    flat_hidden = np.concatenate([a.reshape(-1) for a in hidden_arrays])
    c1_arr, _ = m.conv1.extract_int_and_scale()
    fc_arr, _ = m.fc.extract_int_and_scale()
    flat_io = np.concatenate([c1_arr.reshape(-1), fc_arr.reshape(-1)])

    word_bits = 192
    hidden_words = pack_signed_to_words(flat_hidden, bits=bits, word_bits=word_bits)
    io_words = pack_signed_to_words(flat_io, bits=8, word_bits=word_bits)

    max_w = max_bank_bits // word_bits
    bank_depth = 1 << (max_w.bit_length() - 1)
    banks: list[dict] = []
    n_hb = math.ceil(len(hidden_words) / bank_depth)
    for bi in range(n_hb):
        chunk = hidden_words[bi * bank_depth : (bi + 1) * bank_depth]
        cm_5v = None
        if len(chunk) > 512:
            for cand in (1, 2, 4, 8, 16, 32, 64):
                if math.ceil(len(chunk) / cand) <= 512:
                    cm_5v = cand
                    break
        banks.append(dict(
            name=f'rom_conv_b{bi}',
            words=chunk,
            width=word_bits,
            elem_bits=bits,
            cm_5v=cm_5v,
        ))
    banks.append(dict(
        name='rom_io_8b',
        words=io_words,
        width=word_bits,
        elem_bits=8,
        cm_5v=None,
    ))
    return banks


def main() -> None:
    t0 = time.time()
    # Print k=3 LUT definitions for complete transparency
    lut_defs = {}
    for k in (2, 3, 4):
        def fmt_lut(fn):
            lut = fn(k)
            return {str(_u_to_signed(u, k)): f'{lut[u]:0{k}b}' for u in range(1 << k)}
        lut_defs[f'{k}b'] = dict(
            inv_signmag=fmt_lut(make_inv_signmag_lut),
            shifted_gray=fmt_lut(make_shifted_gray_lut),
            std_gray_inv=fmt_lut(make_std_gray_inv_lut),
        )

    targets = [
        # Chess
        ('chess_lam0', 'pc', ROOT / 'out/nmos_qat/chess_lam_0.0.pc', 3, 'chess_4k_lam0'),
        ('chess_lam0.75', 'pc', ROOT / 'out/nmos_qat/chess_lam_0.75.pc', 3, 'chess_4k_qat_lam0.75'),
        ('chess_gf180_full', 'pc', ROOT / 'models/chess-gf180.pc', 3, 'chess_full_trained'),
        # Stories / Language
        ('stories_lam0', 'pc', ROOT / 'out/nmos_qat/stories_lam_0.0.pc', 3, 'stories_8k_lam0'),
        ('stories_lam0.5', 'pc', ROOT / 'out/nmos_qat/stories_lam_0.5.pc', 3, 'stories_8k_qat_lam0.5'),
        ('mingru6_gf180_full', 'pc', ROOT / 'models/mingru6-gf180.pc', 3, 'stories_full_trained'),
        # Driving
        ('driving_lam0', 'pc', ROOT / 'out/nmos_qat/driving_lam_0.0.pc', 3, 'driving_5k_lam0'),
        ('driving_gf180_qat', 'pc', ROOT / 'models/driving-gf180-qat.pc', 3, 'driving_qat_lam25'),
        ('driving_gf180_v4', 'pc', ROOT / 'models/driving-gf180-v4.pc', 3, 'driving_full_v4'),
        # ResNet-20 (3b, 2b, 4b)
        ('resnet20_3b_lam0.00', 'pt', ROOT / 'out/paper1_v2/ckpt_resnet20_3b_lam0.00.pt', 3, 'resnet20_3b_lam0'),
        ('resnet20_3b_lam1.00', 'pt', ROOT / 'out/paper1_v2/ckpt_resnet20_3b_lam1.00.pt', 3, 'resnet20_3b_qat_lam1'),
        ('resnet20_3b_lam5.00', 'pt', ROOT / 'out/paper1_v2/ckpt_resnet20_3b_lam5.00.pt', 3, 'resnet20_3b_qat_lam5'),
        ('resnet20_2b_lam0.00', 'pt', ROOT / 'out/paper1_v2/ckpt_resnet20_2b_lam0.00.pt', 2, 'resnet20_2b_lam0'),
        ('resnet20_2b_lam5.00', 'pt', ROOT / 'out/paper1_v2/ckpt_resnet20_2b_lam5.00.pt', 2, 'resnet20_2b_qat_lam5'),
        ('resnet20_4b_lam0.00', 'pt', ROOT / 'out/paper1_v2/ckpt_resnet20_4b_lam0.00.pt', 4, 'resnet20_4b_lam0'),
        ('resnet20_4b_lam1.00', 'pt', ROOT / 'out/paper1_v2/ckpt_resnet20_4b_lam1.00.pt', 4, 'resnet20_4b_qat_lam1'),
    ]

    results = dict(
        description='Exact GF180MCU 5.0V & 3.3V BSIM3 coding baseline audit (rows<=512, <=768Kb banks)',
        schemes=SCHEMES,
        lut_definitions=lut_defs,
        models={},
    )

    for key, kind, path, bits, label in targets:
        print(f'\n=== {key} ({path.relative_to(ROOT)}) ===', flush=True)
        banks = compile_banks(path, max_bank_bits=786432) if kind == 'pc' else load_resnet20_banks(path, bits=bits)
        m_res = dict(path=str(path.relative_to(ROOT)), bits=bits, label=label, schemes={})
        raw_ref = None
        for sc in SCHEMES:
            ev = evaluate_banks_scheme(banks, sc)
            if sc == 'raw_2s':
                raw_ref = ev
            for v in ('5p0', '3p3'):
                r, rr = ev[v], raw_ref[v]
                r['delta_nmos_pct_vs_self_raw'] = round(100.0 * (r['nmos'] - rr['nmos']) / rr['nmos'], 2)
                r['energy_ratio_vs_self_raw'] = round(rr['e_arr_fj_exact'] / r['e_arr_fj_exact'], 3)
            m_res['schemes'][sc] = ev
            r5, r3 = ev['5p0'], ev['3p3']
            print(
                f"  {sc:17s} | p0={r5['p0']:.4f} ({r5['delta_nmos_pct_vs_self_raw']:+6.1f}%) "
                f"| 5V: {r5['e_arr_fj']:6.1f} fJ ({r5['energy_ratio_vs_self_raw']:5.2f}x) ss={r5['worst_ss_fmax_mhz']:5.1f} MHz maxBL={r5['max_col_zero_ratio']:.3f} "
                f"| 3.3V: {r3['e_arr_fj']:6.1f} fJ ({r3['energy_ratio_vs_self_raw']:5.2f}x)",
                flush=True,
            )
        results['models'][key] = m_res

    out_path = OUT_DIR / 'coding_baselines.json'
    out_path.write_text(json.dumps(results, indent=2) + '\n')
    print(f'\nWrote {out_path} in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
