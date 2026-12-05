#!/usr/bin/env python3
"""Exact 3-domain component ablation for Permacast 1T NOR Mask-ROMs.

Evaluates the exact 64x1 compile.py --macros bank geometry (--max-bank-bits 786432,
plus cross-check at 393216) using boards/gf180_rom.py's exact BSIM3-calibrated
equations for every step of the ablation ladder:
  1. Raw two's-complement (encode='none', lambda=0)
  2. + col_inv only (encode='col', lambda=0)
  3. + sym3 only (bijective frequency-optimal k-bit coding without col_inv, lambda=0)
  4. + sym3 + col_inv (encode='auto', lambda=0, lossless)
  5. + Transistor-Deletion QAT + raw (encode='none', best lambda) [diagnostic]
  6. + Transistor-Deletion QAT + sym3 + col_inv (encode='auto', best lambda)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import compile as comp
from ref import Model
from boards.gf180_rom import (
    RULES,
    N_PRE,
    R_METAL_SQ,
    R_POLY_SQ,
    R_VIA,
    C_METAL_A,
    C_METAL_F,
    M2_W,
    M3_W,
    CO_SZ,
    CO_OV_C,
    plan_array,
    build_bit_matrix,
    encode_rom,
    _balanced_codes,
)


def encode_sym_only(
    words: list[int],
    word_bits: int,
    rows: int,
    cols: int,
    col_mux: int,
    sym_bits: int | None,
) -> tuple[list[list[int]], dict]:
    """Pure frequency-optimal balanced k-bit symbol coding WITHOUT col_inv."""
    raw_grid = build_bit_matrix(words, word_bits, rows, cols, col_mux)
    raw_zeros = sum(1 for r in range(rows) for c in range(cols) if raw_grid[r][c] == 0)
    k = sym_bits
    if k in (2, 3, 4) and word_bits % k == 0:
        n_sym = word_bits // k
        mask = (1 << k) - 1
        counts = [0] * (1 << k)
        for w in words:
            for i in range(n_sym):
                counts[(w >> (i * k)) & mask] += 1
        order = sorted(range(1 << k), key=lambda s: -counts[s])
        codes = _balanced_codes(k)
        enc_lut = [0] * (1 << k)
        dec_lut = [0] * (1 << k)
        for s, c in zip(order, codes):
            enc_lut[s] = c
            dec_lut[c] = s
        sym_words = []
        for w in words:
            nw = 0
            for i in range(n_sym):
                nw |= enc_lut[(w >> (i * k)) & mask] << (i * k)
            sym_words.append(nw)
        sym_grid = build_bit_matrix(sym_words, word_bits, rows, cols, col_mux)
        return sym_grid, dict(mode=f'sym{k}_only', raw_zero_bits=raw_zeros, col_inv=[0] * cols, sym_bits=k, dec_lut=dec_lut)
    return raw_grid, dict(mode='none', raw_zero_bits=raw_zeros, col_inv=[0] * cols, sym_bits=None, dec_lut=None)


def eval_bank_bsim3(
    grid: list[list[int]],
    rows: int,
    cols: int,
    word_bits: int,
    rule: dict,
) -> dict:
    """Exact copy of boards/gf180_rom.py lines 426-503 & 707-776 (no GDS/LEF disk I/O)."""
    xp = rule['x_pitch']
    yp = rule['y_pitch']
    ln = rule['l_n']
    lp = rule['l_p']
    tap_every = rule['tap_every']

    n_blocks = math.ceil(cols / tap_every)
    cur_x = 1800
    c_idx = 0
    for _ in range(n_blocks):
        c_start = c_idx
        c_end = min(cols, c_idx + tap_every)
        cur_x += 1140 + (c_end - c_start - 1) * xp + 820 + 1060
        c_idx = c_end
    total_w = ((cur_x + 1600 + 9) // 10) * 10

    y_slot0 = 2400
    top_ncomp_y = y_slot0 + rows * yp + CO_SZ // 2 + CO_OV_C
    y_nwell_0 = ((top_ncomp_y + rule['nwell_sp_n'] + 200 + 9) // 10) * 10
    pl_comp_sp = 300 if rule['dualgate'] else 100
    pmos_half = ((max(lp // 2 + CO_OV_C + pl_comp_sp + CO_SZ // 2, 460) + 9) // 10) * 10
    pmos_pitch = 2 * pmos_half
    y_pslot0 = y_nwell_0 + rule['nwell_enc_p'] + CO_OV_C + CO_SZ // 2
    y_pmos_d = y_pslot0 + N_PRE * pmos_pitch

    wl_len_um = total_w * 1e-3
    r_wl_m3 = R_METAL_SQ * (wl_len_um / (M3_W * 1e-3))
    c_wl_m3_ff = wl_len_um * (C_METAL_A * (M3_W * 1e-3) + 2.0 * C_METAL_F) * 1e15
    poly_seg_um = 0.5 * tap_every * (xp * 1e-3)
    r_poly_seg = R_POLY_SQ * (poly_seg_um / (ln * 1e-3)) + 3.0 * R_VIA
    bl_len_um = y_pmos_d * 1e-3
    c_bl_m2_ff = bl_len_um * (C_METAL_A * (M2_W * 1e-3) + 2.0 * C_METAL_F) * 1e15

    n_zero_bits = sum(1 for r in range(rows) for c in range(cols) if grid[r][c] == 0)
    max_row_zeros = max(sum(1 for c in range(cols) if grid[r][c] == 0) for r in range(rows))
    avg_row_zeros = n_zero_bits / rows
    max_col_zeros = max(sum(1 for r in range(rows) if grid[r][c] == 0) for c in range(cols))
    avg_col_zeros = n_zero_bits / cols

    out = dict(
        zero_bits=n_zero_bits,
        max_col_zeros=max_col_zeros,
        max_row_zeros=max_row_zeros,
        rows=rows,
        cols=cols,
        total_bits=rows * cols,
    )
    for ck in ('tt', 'ss'):
        p = rule['corners'][ck]
        c_wl_worst_ff = c_wl_m3_ff + max_row_zeros * p['c_gate_n_ff']
        c_wl_avg_ff = c_wl_m3_ff + avg_row_zeros * p['c_gate_n_ff']
        c_pre_ff = N_PRE * c_wl_m3_ff + N_PRE * cols * p['c_gate_p_ff']
        c_bl_worst_ff = c_bl_m2_ff + max_col_zeros * p['c_drain_ff'] + p['c_pre_drain_ff']
        c_bl_avg_ff = c_bl_m2_ff + avg_col_zeros * p['c_drain_ff'] + p['c_pre_drain_ff']
        t_wl_ns = 0.69 * (0.5 * r_wl_m3 * c_wl_worst_ff * 1e-6)
        t_pre_rc_ns = 0.69 * ((0.5 * r_wl_m3 + r_poly_seg) / N_PRE) * c_pre_ff * 1e-6

        c_ref = c_bl_worst_ff + 15.0
        t_acc_ns = max(0.05, p['rn_acc'] * c_ref * 1e-3 + p['ks_acc'] * 0.25 + p['t0_acc'] + t_wl_ns)
        t_pre50_ns = max(0.05, p['rp_pre'] * c_ref * 1e-3 + p['ks_pre'] * 0.25 + p['t0_pre'] + t_pre_rc_ns)
        t_rise_ns = max(0.05, p['rp_rise'] * c_ref * 1e-3 + p['ks_rise'] * 0.25 + p['t0_rise'])
        t_pre90_ns = t_pre50_ns + 0.65 * t_rise_ns
        half_cycle_ns = max(t_acc_ns + 1.5, t_pre90_ns + 0.5)
        fmax_mhz = 1000.0 / max(2.0 * half_cycle_ns, 1.0)
        v2 = p['vdd'] ** 2
        e_bl_fj = (c_bl_avg_ff + 15.0) * v2
        e_wl_fj = c_wl_avg_ff * v2
        e_pre_fj = c_pre_ff * v2
        e_row_fj = avg_row_zeros * e_bl_fj + e_wl_fj + e_pre_fj
        out[ck] = dict(
            t_access_ns=round(t_acc_ns, 3),
            t_pre90_ns=round(t_pre90_ns, 3),
            est_fmax_mhz=round(fmax_mhz, 1),
            energy_per_array_bit_fj=round(e_row_fj / cols, 1),
            energy_per_array_bit_fj_exact=e_row_fj / cols,
            est_fmax_mhz_exact=fmax_mhz,
        )
    return out


def compile_banks(pc_path: Path, max_bank_bits: int = 786432) -> list[dict]:
    m = Model(pc_path.read_text())
    files = comp.compile(m, 64, 1, 1, macros=True)
    manifest = json.loads(files['macros.json'])
    banks = []
    for rs in manifest['roms']:
        depth, width = rs['depth'], rs['width']
        raw_words = [int(l.strip(), 16) for l in files[rs['hex']].splitlines() if l.strip()]
        assert len(raw_words) == depth
        total_bits = depth * width
        if total_bits <= max_bank_bits:
            bank_depth = depth
        else:
            max_w = max(1, max_bank_bits // width)
            bank_depth = 1 << (max_w.bit_length() - 1)
        n_banks = math.ceil(depth / bank_depth)
        short = rs['name'].replace('permacast_', '')
        for bi in range(n_banks):
            chunk = raw_words[bi * bank_depth : (bi + 1) * bank_depth]
            bname = f'{short}_b{bi}' if n_banks > 1 else short
            # Exact gf180_chip.py 5V row-cap rule (rows <= 512)
            cm_5v = None
            if len(chunk) > 512:
                for cand in (1, 2, 4, 8, 16, 32, 64):
                    if math.ceil(len(chunk) / cand) <= 512:
                        cm_5v = cand
                        break
            banks.append(dict(
                name=bname,
                parent=rs['name'],
                words=chunk,
                width=width,
                elem_bits=rs.get('elem_bits'),
                cm_5v=cm_5v,
            ))
    return banks


def evaluate_mode(banks: list[dict], mode: str, cap_rows_512_on_3v3: bool = True) -> dict:
    """Evaluate one encoding mode across both 5.0V and 3.3V."""
    res_by_v = {}
    for volt in ('5p0', '3p3'):
        rule = RULES[volt]
        tot_bits = 0
        tot_raw = 0
        tot_nmos = 0
        e_weighted = 0.0
        e_weighted_exact = 0.0
        min_ss_fmax = 1e9
        max_col_zero_ratio = 0.0
        col_inv_total = 0
        sym_banks = 0
        per_bank = []
        for b in banks:
            cm = b['cm_5v'] if (volt == '5p0' or cap_rows_512_on_3v3) else None
            rows, cols, col_mux = plan_array(len(b['words']), b['width'], rule, col_mux=cm)
            if mode == 'sym_only':
                grid, info = encode_sym_only(b['words'], b['width'], rows, cols, col_mux, b['elem_bits'])
            else:
                grid, info = encode_rom(b['words'], b['width'], rows, cols, col_mux, encode=mode, sym_bits=b['elem_bits'])
            ev = eval_bank_bsim3(grid, rows, cols, b['width'], rule)
            tb = ev['total_bits']
            tot_bits += tb
            tot_raw += info['raw_zero_bits']
            tot_nmos += ev['zero_bits']
            e_weighted += ev['tt']['energy_per_array_bit_fj'] * tb
            e_weighted_exact += ev['tt']['energy_per_array_bit_fj_exact'] * tb
            min_ss_fmax = min(min_ss_fmax, ev['ss']['est_fmax_mhz'])
            max_col_zero_ratio = max(max_col_zero_ratio, ev['max_col_zeros'] / rows)
            col_inv_total += sum(info['col_inv'])
            if info['sym_bits'] is not None:
                sym_banks += 1
            per_bank.append(dict(
                name=b['name'],
                rows=rows,
                cols=cols,
                col_mux=col_mux,
                elem_bits=b['elem_bits'],
                enc_mode=info['mode'],
                raw_zeros=info['raw_zero_bits'],
                zeros=ev['zero_bits'],
                max_col_zeros=ev['max_col_zeros'],
                e_tt_fj=ev['tt']['energy_per_array_bit_fj'],
                ss_fmax_mhz=ev['ss']['est_fmax_mhz'],
            ))
        res_by_v[volt] = dict(
            n_banks=len(banks),
            total_bits=tot_bits,
            raw_nmos=tot_raw,
            nmos=tot_nmos,
            p0=round(tot_nmos / tot_bits, 4),
            max_col_zero_ratio=round(max_col_zero_ratio, 4),
            col_inv_count=col_inv_total,
            sym_banks=sym_banks,
            e_arr_fj=round(e_weighted / tot_bits, 1),
            e_arr_fj_exact=round(e_weighted_exact / tot_bits, 2),
            worst_ss_fmax_mhz=round(min_ss_fmax, 1),
            banks=per_bank,
        )
    return res_by_v


def main() -> None:
    domains = [
        dict(
            domain='chess',
            label='Chess (4.10 Mb, 8k)',
            lam0_pc=ROOT / 'out/nmos_qat/chess_lam_0.0.pc',
            lam0_quality='28.95% (3.603 bpm)',
            qat_pc=ROOT / 'out/nmos_qat/chess_lam_0.75.pc',
            qat_lambda=0.75,
            qat_quality='29.62% (3.596 bpm)',
            full_pc=ROOT / 'models/chess-gf180.pc',
            full_quality='35.07% (3.171 bpm)',
        ),
        dict(
            domain='language',
            label='Language (4.13 Mb, 4k)',
            lam0_pc=ROOT / 'out/nmos_qat/stories_lam_0.0.pc',
            lam0_quality='1.0556 bpb',
            qat_pc=ROOT / 'out/nmos_qat/stories_lam_0.5.pc',
            qat_lambda=0.50,
            qat_quality='1.0550 bpb',
            full_pc=ROOT / 'models/mingru6-gf180.pc',
            full_quality='0.865 bpb',
        ),
        dict(
            domain='driving',
            label='Driving (4.12 Mb, 5k)',
            lam0_pc=ROOT / 'out/nmos_qat/driving_lam_0.0.pc',
            lam0_quality='51.6 cm (16.5 / 118.0)',
            qat_pc=ROOT / 'models/driving-gf180-qat.pc',
            qat_lambda=25.0,
            qat_quality='48.2 cm (15.1 / 108.2)',
            full_pc=ROOT / 'models/driving-gf180-v4.pc',
            full_quality='49.8 cm (16.1 / 112.7)',
        ),
    ]

    out_data = dict(
        geometry='64x1 compile.py --macros, max_bank_bits=786432 (768 Kb banks, rows <= 512 on both 5.0V and 3.3V)',
        domains={},
        full_trained_lossless={},
        chess_384k_crosscheck={},
    )

    for d in domains:
        dom = d['domain']
        print(f"\n================ {d['label']} ================")
        b_lam0 = compile_banks(d['lam0_pc'], max_bank_bits=786432)
        b_qat = compile_banks(d['qat_pc'], max_bank_bits=786432)
        b_full = compile_banks(d['full_pc'], max_bank_bits=786432)

        steps_spec = [
            ('1_raw',             b_lam0, 'none',     0.0,            d['lam0_quality']),
            ('2_col_inv',         b_lam0, 'col',      0.0,            d['lam0_quality']),
            ('3_sym3_only',       b_lam0, 'sym_only', 0.0,            d['lam0_quality']),
            ('4_sym3_col_inv',    b_lam0, 'auto',     0.0,            d['lam0_quality']),
            ('5_qat_raw',         b_qat,  'none',     d['qat_lambda'], d['qat_quality']),
            ('6_qat_sym3_col_inv',b_qat,  'auto',     d['qat_lambda'], d['qat_quality']),
        ]
        dom_rows = []
        raw_ref = None
        for step_id, bks, mode, lam, qual in steps_spec:
            ev = evaluate_mode(bks, mode, cap_rows_512_on_3v3=True)
            if step_id == '1_raw':
                raw_ref = ev
            row = dict(step=step_id, encode=mode, nmos_reg_lambda=lam, quality=qual)
            for v in ('5p0', '3p3'):
                r = ev[v]
                rr = raw_ref[v]
                d_nmos_pct = 100.0 * (r['nmos'] - rr['nmos']) / rr['nmos']
                e_ratio = rr['e_arr_fj_exact'] / r['e_arr_fj_exact']
                row[v] = dict(
                    n_banks=r['n_banks'],
                    total_bits=r['total_bits'],
                    nmos=r['nmos'],
                    p0=r['p0'],
                    delta_nmos_pct=round(d_nmos_pct, 2),
                    e_arr_fj=r['e_arr_fj'],
                    e_arr_fj_exact=r['e_arr_fj_exact'],
                    energy_ratio_vs_raw=round(e_ratio, 3),
                    worst_ss_fmax_mhz=r['worst_ss_fmax_mhz'],
                    max_col_zero_ratio=r['max_col_zero_ratio'],
                    col_inv_count=r['col_inv_count'],
                )
            dom_rows.append(row)
            r5, r3 = row['5p0'], row['3p3']
            print(
                f"  {step_id:18s} | p0={r5['p0']:.3f} ({r5['delta_nmos_pct']:+6.1f}%) "
                f"| 5V: {r5['e_arr_fj']:6.1f} fJ ({r5['energy_ratio_vs_raw']:5.2f}x) ss={r5['worst_ss_fmax_mhz']:5.1f} MHz "
                f"| 3.3V: {r3['e_arr_fj']:6.1f} fJ ({r3['energy_ratio_vs_raw']:5.2f}x) ss={r3['worst_ss_fmax_mhz']:5.1f} MHz"
            )
        out_data['domains'][dom] = dict(
            label=d['label'],
            lam0_pc=str(d['lam0_pc'].relative_to(ROOT)),
            qat_pc=str(d['qat_pc'].relative_to(ROOT)),
            steps=dom_rows,
        )

        # Also record lossless ablation on full-trained models/ checkpoints
        full_rows = []
        full_raw = None
        print(f"  -- Full-trained lossless ({d['full_pc'].name}, {d['full_quality']}) --")
        for step_id, mode in [('1_raw', 'none'), ('2_col_inv', 'col'), ('3_sym3_only', 'sym_only'), ('4_sym3_col_inv', 'auto')]:
            ev = evaluate_mode(b_full, mode, cap_rows_512_on_3v3=True)
            if step_id == '1_raw':
                full_raw = ev
            row = dict(step=step_id, encode=mode, quality=d['full_quality'])
            for v in ('5p0', '3p3'):
                r, rr = ev[v], full_raw[v]
                row[v] = dict(
                    n_banks=r['n_banks'],
                    total_bits=r['total_bits'],
                    nmos=r['nmos'],
                    p0=r['p0'],
                    delta_nmos_pct=round(100.0 * (r['nmos'] - rr['nmos']) / rr['nmos'], 2),
                    e_arr_fj=r['e_arr_fj'],
                    energy_ratio_vs_raw=round(rr['e_arr_fj_exact'] / r['e_arr_fj_exact'], 3),
                    worst_ss_fmax_mhz=r['worst_ss_fmax_mhz'],
                )
            full_rows.append(row)
            r5, r3 = row['5p0'], row['3p3']
            print(
                f"    {step_id:16s} | p0={r5['p0']:.3f} ({r5['delta_nmos_pct']:+6.1f}%) "
                f"| 5V: {r5['e_arr_fj']:6.1f} fJ ({r5['energy_ratio_vs_raw']:5.2f}x) ss={r5['worst_ss_fmax_mhz']:5.1f} MHz "
                f"| 3.3V: {r3['e_arr_fj']:6.1f} fJ ({r3['energy_ratio_vs_raw']:5.2f}x) ss={r3['worst_ss_fmax_mhz']:5.1f} MHz"
            )
        out_data['full_trained_lossless'][dom] = dict(
            model=d['full_pc'].name,
            quality=d['full_quality'],
            steps=full_rows,
        )

    # Cross-check Chess at 384 Kb banks (max_bank_bits=393216) matching BENCH.md lines 161-162
    b_c0_384 = compile_banks(ROOT / 'out/nmos_qat/chess_lam_0.0.pc', max_bank_bits=393216)
    b_cq_384 = compile_banks(ROOT / 'out/nmos_qat/chess_lam_0.75.pc', max_bank_bits=393216)
    for tag, bks, mode in [
        ('lam0_raw', b_c0_384, 'none'),
        ('lam0_auto', b_c0_384, 'auto'),
        ('lam075_auto', b_cq_384, 'auto'),
    ]:
        ev = evaluate_mode(bks, mode, cap_rows_512_on_3v3=True)
        out_data['chess_384k_crosscheck'][tag] = {
            v: {k: ev[v][k] for k in ('n_banks', 'total_bits', 'nmos', 'p0', 'e_arr_fj', 'worst_ss_fmax_mhz')}
            for v in ('5p0', '3p3')
        }

    out_path = ROOT / 'out/ablation_sweep/ablation.json'
    out_path.write_text(json.dumps(out_data, indent=2) + '\n')
    print(f'\nWrote {out_path}')


if __name__ == '__main__':
    main()
