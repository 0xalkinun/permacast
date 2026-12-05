#!/usr/bin/env python3
"""4-Part ngspice 42 BSIM3 Circuit-Safety Suite for GF180MCU 1T NOR Mask-ROMs.

Deliverable 1 of Sprint B (PER-5):
  1. leakage_droop    : Worst-case ff 125C unselected-row leakage droop on floating '1' BL
  2. miller_crosstalk : 3-bitline Metal2 OpenRCX C_c crosstalk glitch + Miller delay/energy + mitigation
  3. active_receiver  : Official gf180mcu_fd_sc_mcu7t5v0__inv_2 -> mux2_1 -> dffq_1 receiver
                        crowbar energy across realistic post-PnR slews + PRE_B/WL non-overlap margin
  4. monte_carlo      : N=200 official PDK sw_stat_mismatch=1 local Vth/u0 Monte Carlo at ss 125C

100% measured from ngspice 42 (permacast-ngspice:latest) using official gf180mcuD models.
"""
from __future__ import annotations

import json
import math
import os
import re
import statistics
import subprocess
import argparse
import time
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[2] / 'out/paper1_v3/circuit_safety'
WORK_DIR = OUT_DIR / 'spice_work'
WORK_DIR.mkdir(parents=True, exist_ok=True)

DOMAINS = {
    '5p0': dict(
        label='5.0V thick-oxide',
        nmos='nfet_05v0',
        pmos='pfet_05v0',
        l_n=0.60, w_n=0.36, ad_n=0.220, pd_n=1.94,
        l_p=0.50, w_p=0.36, ad_p=0.220, pd_p=1.94,
        y_pitch=1.56, l_oh=10.16,
        x_pitch=0.72, m2_w=0.28, m2_s=0.44,
        c_unit_tlef_ff_um=0.101032,
        # Directly extracted via OpenRCX on exact 3-bitline ROM M1/M2/M3 stack
        rcx_nom=dict(c_gnd_ff_um=0.03371, c_c_1side_ff_um=0.08455, r_sq=0.090),
        rcx_max=dict(c_gnd_ff_um=0.04373, c_c_1side_ff_um=0.09419, r_sq=0.104),
        magic_sidewall_nom_ff_um=0.08236,
        r_sq=0.090,
        slew_ns=0.25,
        corners=dict(
            tt=('typical', 5.0, 25),
            ss=('ss', 4.5, 125),
            ff=('ff', 5.5, 125),
            fs=('fs', 5.5, 125),
            fs_nom=('fs', 5.0, 125),
            fs_low=('fs', 4.5, 125),
        ),
        # Official sm141064.ngspice fets_mm Pelgrom sigma_Vth (mV) for drawn sizes
        pdk_mismatch=dict(
            nmos_par_vth_mv_um=11.55,
            nmos_sigma_vth_mv=round(0.7071 * 11.55 / math.sqrt((0.60 - 0.40) * (0.36 + 0.50)), 2),
            pmos_par_vth_mv_um=10.51,
            pmos_sigma_vth_mv=round(0.7071 * 10.51 / math.sqrt((0.50 - 0.30) * (0.36 + 0.40)), 2),
        ),
    ),
    '3p3': dict(
        label='3.3V thin-oxide',
        nmos='nfet_03v3',
        pmos='pfet_03v3',
        l_n=0.28, w_n=0.30, ad_n=0.120, pd_n=1.40,
        l_p=0.28, w_p=0.36, ad_p=0.144, pd_p=1.52,
        y_pitch=0.84, l_oh=0.0,
        x_pitch=0.64, m2_w=0.28, m2_s=0.36,
        c_unit_tlef_ff_um=0.145,
        # Directly extracted via OpenRCX on exact 3-bitline ROM M1/M2/M3 stack
        rcx_nom=dict(c_gnd_ff_um=0.04797, c_c_1side_ff_um=0.08952, r_sq=0.090),
        rcx_max=dict(c_gnd_ff_um=0.06215, c_c_1side_ff_um=0.10145, r_sq=0.104),
        magic_sidewall_nom_ff_um=0.09620,
        r_sq=0.090,
        slew_ns=0.15,
        corners=dict(
            tt=('typical', 3.3, 25),
            ss=('ss', 3.0, 125),
            ff=('ff', 3.6, 125),
            fs=('fs', 3.6, 125),
            fs_nom=('fs', 3.3, 125),
            fs_low=('fs', 3.0, 125),
        ),
        pdk_mismatch=dict(
            nmos_par_vth_mv_um=7.148,
            nmos_sigma_vth_mv=round(0.7071 * 7.148 / math.sqrt((0.28 - 0.15) * (0.30 + 0.10)), 2),
            pmos_par_vth_mv_um=6.660,
            pmos_sigma_vth_mv=round(0.7071 * 6.660 / math.sqrt((0.28 - 0.15) * (0.36 + 0.10)), 2),
        ),
    ),
}


def run_parallel_ngspice(
    jobs: list[tuple[str, str, int | None]],
    meas_keys: list[str],
    n_workers: int = 16,
    subdir: str = 'batch',
) -> dict[str, dict]:
    """Run ngspice jobs in parallel inside a single permacast-ngspice container.

    jobs: list of (tag, netlist_text, rndseed_or_None)
    """
    bdir = WORK_DIR / subdir
    bdir.mkdir(parents=True, exist_ok=True)
    # Clean old files in bdir
    for p in bdir.glob('*'):
        if p.is_file():
            p.unlink()

    manifest = []
    for idx, (tag, net, seed) in enumerate(jobs):
        sp = bdir / f'{tag}.sp'
        sp.write_text(net)
        manifest.append((idx, tag, seed))

    # Shard jobs across n_workers independent worker dirs so .spiceinit never races
    worker_scripts = []
    for w in range(n_workers):
        wdir = bdir / f'w{w}'
        wdir.mkdir(exist_ok=True)
        wjobs = [m for m in manifest if m[0] % n_workers == w]
        if not wjobs:
            continue
        lines = [f'cd /work/{subdir}/w{w}']
        grep_pat = '|'.join(meas_keys + ['aborted', 'Timestep', 'failed', 'Error'])
        for _, tag, seed in wjobs:
            if seed is not None:
                lines.append(f'printf "set ngbehavior=hsa\\nset ng_nomodcheck\\nset rndseed={seed}\\n" > .spiceinit')
            else:
                lines.append('printf "set ngbehavior=hsa\\nset ng_nomodcheck\\n" > .spiceinit')
            lines.append(f'echo "===JOB {tag}===" >> out.log')
            lines.append(f'timeout 20 ngspice -b /work/{subdir}/{tag}.sp 2>&1 | grep -E "{grep_pat}" >> out.log || true')
        (wdir / 'out.log').write_text('')
        ws = wdir / 'run.sh'
        ws.write_text('\n'.join(lines) + '\n')
        worker_scripts.append(f'/work/{subdir}/w{w}/run.sh')

    master = bdir / 'run_master.sh'
    master.write_text(
        '\n'.join(f'sh {ws} &' for ws in worker_scripts) + '\nwait\n'
    )
    subprocess.check_call([
        'docker', 'run', '--rm', '-w', '/work',
        '-v', f"{os.environ.get('PDK_ROOT', str(Path.home() / '.ciel'))}:/pdk:ro",
        '-v', f'{WORK_DIR}:/work',
        'permacast-ngspice:latest', 'sh', f'/work/{subdir}/run_master.sh',
    ])

    parsed: dict[str, dict] = {}
    for w in range(n_workers):
        olog = bdir / f'w{w}' / 'out.log'
        if not olog.exists():
            continue
        cur = None
        for line in olog.read_text().splitlines():
            if line.startswith('===JOB '):
                cur = line.split()[1].rstrip('=')
                parsed[cur] = {'errors': []}
            elif cur:
                if any(e in line for e in ('aborted', 'Timestep')):
                    parsed[cur]['errors'].append(line.strip())
                for k in meas_keys:
                    m = re.search(rf'\b{re.escape(k)}\s*=\s*([0-9.eE+-]+)', line)
                    if m:
                        parsed[cur][k] = float(m.group(1))
    return parsed


def dist_counts(total: int, n_rc: int = 4) -> list[int]:
    base = total // n_rc
    rem = total % n_rc
    return [base + (1 if i < rem else 0) for i in range(n_rc)]


# ============================================================================
# PART 1: Worst-Case ff 125C Unselected-Row Leakage Droop
# ============================================================================
def build_leakage_netlist(volt: str, rows: int, n_nmos: int, with_pre_release: bool = False) -> str:
    d = DOMAINS[volt]
    lib_ck, vdd, temp = d['corners']['ff']
    l_bl = rows * d['y_pitch'] + d['l_oh']
    c_m2 = l_bl * d['c_unit_tlef_ff_um']
    r_m2 = (l_bl / d['m2_w']) * d['r_sq']
    n_rc = 4
    c_seg = c_m2 / n_rc
    r_seg = r_m2 / n_rc
    off_counts = dist_counts(n_nmos, n_rc)

    lines = [
        f"* Leakage droop: {volt} R={rows} N_NMOS={n_nmos} ff 125C Vdd={vdd}V (pre_rel={with_pre_release})",
        '.include /pdk/gf180mcuD/libs.tech/ngspice/design.ngspice',
        f'.lib /pdk/gf180mcuD/libs.tech/ngspice/sm141064.ngspice {lib_ck}',
        f'.temp {temp}',
        '.options reltol=1e-4 abstol=1e-13 vntol=1e-6',
        f'VDD vdd 0 {vdd}',
        'VVSS_N vss_n 0 0',
    ]
    if with_pre_release:
        # Precharge 0..10ns (PRE_B=0), then release PRE_B 0->VDD at t=10ns, float 50ns (10..60ns)
        lines.append(f'VPRE pre_b 0 PULSE(0 {vdd} 10n 0.25n 0.25n 60n 100n)')
        t0, t25, t50, tend = 11.0, 35.0, 60.0, 62.0
    else:
        lines.append(f'VPRE pre_b 0 {vdd}')
        t0, t25, t50, tend = 0.05, 25.0, 50.0, 52.0

    for f in range(4):
        lines.append(
            f"XMP{f} bl0 pre_b vdd vdd {d['pmos']} L={d['l_p']}u W={d['w_p']}u "
            f"AD={d['ad_p']}p AS={d['ad_p']}p PD={d['pd_p']}u PS={d['pd_p']}u"
        )
    for i in range(n_rc):
        lines.append(f'R{i} bl{i} bl{i + 1} {r_seg:.4f}')
    lines.append(f'C0 bl0 0 {c_seg / 2.0:.4f}f')
    for i in range(1, n_rc):
        lines.append(f'C{i} bl{i} 0 {c_seg:.4f}f')
    lines.append(f'C{n_rc} bl{n_rc} 0 {c_seg / 2.0:.4f}f')
    lines.append(f'CLOAD bl{n_rc} 0 15f')
    for i, cnt in enumerate(off_counts, start=1):
        if cnt > 0:
            lines.append(
                f"XMN_OFF{i} bl{i} 0 vss_n 0 {d['nmos']} L={d['l_n']}u W={d['w_n']}u "
                f"AD={d['ad_n']}p AS={d['ad_n']}p PD={d['pd_n']}u PS={d['pd_n']}u M={cnt}"
            )
    ic_nodes = ' '.join(f'V(bl{i})={vdd}' for i in range(n_rc + 1))
    lines += [
        f'.ic {ic_nodes}',
        f'.tran 0.05n {tend}n',
        f'.meas tran v_start FIND V(bl{n_rc}) AT={t0}n',
        f'.meas tran v_25ns  FIND V(bl{n_rc}) AT={t25}n',
        f'.meas tran v_50ns  FIND V(bl{n_rc}) AT={t50}n',
        f'.meas tran i_leak  FIND I(VVSS_N) AT={t0 + 1.0}n',
        '.end',
    ]
    return '\n'.join(lines) + '\n'


def run_part1_leakage() -> dict:
    jobs = []
    for volt in ('5p0', '3p3'):
        for rows in (512, 1024):
            for p0 in (0.125, 0.50, 0.9375):
                n = round(p0 * rows)
                jobs.append((f'leak_{volt}_R{rows}_N{n}', build_leakage_netlist(volt, rows, n, False), None))
        # Also verify realistic precharge-release transient at worst case R=1024, p0=0.9375
        jobs.append((f'leak_prerel_{volt}_R1024_N960', build_leakage_netlist(volt, 1024, 960, True), None))

    raw = run_parallel_ngspice(jobs, ['v_start', 'v_25ns', 'v_50ns', 'i_leak'], subdir='part1_leakage')
    out = {}
    for volt in ('5p0', '3p3'):
        vdd = DOMAINS[volt]['corners']['ff'][1]
        out[volt] = dict(corner='ff', temp_c=125, vdd_v=vdd, cases=[], precharge_release_check={})
        for rows in (512, 1024):
            for p0 in (0.125, 0.50, 0.9375):
                n = round(p0 * rows)
                r = raw[f'leak_{volt}_R{rows}_N{n}']
                if r['errors']:
                    raise RuntimeError(f'Leakage error {volt} R={rows} N={n}: {r["errors"]}')
                d25_mv = (vdd - r['v_25ns']) * 1e3
                d50_mv = (vdd - r['v_50ns']) * 1e3
                out[volt]['cases'].append(dict(
                    rows=rows, p0=p0, n_nmos=n,
                    v_25ns_v=round(r['v_25ns'], 5),
                    droop_25ns_mv=round(d25_mv, 3),
                    droop_25ns_pct_vdd=round(100.0 * (vdd - r['v_25ns']) / vdd, 4),
                    v_50ns_v=round(r['v_50ns'], 5),
                    droop_50ns_mv=round(d50_mv, 3),
                    droop_50ns_pct_vdd=round(100.0 * (vdd - r['v_50ns']) / vdd, 4),
                    i_leak_total_na=round(abs(r['i_leak']) * 1e9, 2),
                    i_leak_per_nmos_na=round(abs(r['i_leak']) * 1e9 / max(n, 1), 4),
                    noise_margin_50ns_to_half_vdd_v=round(r['v_50ns'] - 0.5 * vdd, 4),
                    keeper_needed_for_leakage=bool(d50_mv > 0.10 * vdd * 1e3),
                ))
        pr = raw[f'leak_prerel_{volt}_R1024_N960']
        out[volt]['precharge_release_check'] = dict(
            rows=1024, p0=0.9375, n_nmos=960,
            v_after_release_1ns_v=round(pr['v_start'], 5),
            v_25ns_v=round(pr['v_25ns'], 5),
            v_50ns_v=round(pr['v_50ns'], 5),
            droop_50ns_from_vdd_mv=round((vdd - pr['v_50ns']) * 1e3, 3),
            droop_50ns_from_release_mv=round((pr['v_start'] - pr['v_50ns']) * 1e3, 3),
        )
    return out


# ============================================================================
# PART 2: 3-Bitline Metal2 Miller Coupling Crosstalk & Worst-Case Delay
# ============================================================================
def build_3bl_netlist(
    volt: str,
    p0: float,
    ck: str,
    mode: str,
    rcx_corner: str = 'nom',
    keeper_l_um: float | None = None,
    keeper_w_um: float | None = None,
    rows: int = 512,
    period_ns: float = 120.0,
) -> str:
    """mode:
      - 'xtalk_2agg'   : BL_V='1' (floating), BL_L='0' & BL_R='0' discharge
      - 'xtalk_1agg'   : BL_V='1' (floating), BL_L='0' discharges, BL_R='1' floats
      - 'delay_float1' : BL_V='0' discharges, BL_L='1' & BL_R='1' float (real ROM worst-case)
      - 'delay_clamp1' : BL_V='0' discharges, BL_L & BL_R clamped to VDD (1x static Miller upper bound)
      - 'delay_inphase': BL_V='0' discharges, BL_L='0' & BL_R='0' discharge simultaneously (0x Miller)
      - 'single_tlef'  : Single-BL reference from run_bsim3_sweep.py (c_unit_tlef_ff_um, no coupling)
    """
    d = DOMAINS[volt]
    lib_ck, vdd, temp = d['corners'][ck]
    l_bl = rows * d['y_pitch'] + d['l_oh']
    n_rc = 4
    slew = d['slew_ns']
    half = period_ns / 2.0
    n_nmos = round(p0 * rows)

    if mode == 'single_tlef':
        c_gnd = l_bl * d['c_unit_tlef_ff_um']
        c_c = 0.0
        r_m2 = (l_bl / d['m2_w']) * d['r_sq']
    else:
        rcx = d[f'rcx_{rcx_corner}']
        c_gnd = l_bl * rcx['c_gnd_ff_um']
        c_c = l_bl * rcx['c_c_1side_ff_um']
        r_m2 = (l_bl / d['m2_w']) * rcx['r_sq']

    c_gnd_seg = c_gnd / n_rc
    c_c_seg = c_c / n_rc
    r_seg = r_m2 / n_rc

    lines = [
        f"* 3-BL Miller ({volt} p0={p0} {ck} mode={mode} rcx={rcx_corner} keeper={keeper_l_um})",
        '.include /pdk/gf180mcuD/libs.tech/ngspice/design.ngspice',
        f'.lib /pdk/gf180mcuD/libs.tech/ngspice/sm141064.ngspice {lib_ck}',
        f'.temp {temp}',
        '.options reltol=1e-3 abstol=1e-11 vntol=1e-5',
        f'VDD vdd 0 {vdd}',
        f'VDD_V vdd_v 0 {vdd}',
        f'VPRE pre_b 0 PULSE({vdd} 0 1n {slew}n {slew}n {half - slew:.3f}n {period_ns}n)',
        f'VWL wl_act 0 PULSE(0 {vdd} {1.0 + half:.3f}n {slew}n {slew}n {half - 1.0 - slew:.3f}n {period_ns}n)',
    ]

    # Decide which bitlines are active ('0') and whether neighbors are clamped
    bl_names = ['v'] if mode == 'single_tlef' else ['l', 'v', 'r']
    active_map = {
        'xtalk_2agg': dict(l=True, v=False, r=True),
        'xtalk_1agg': dict(l=True, v=False, r=False),
        'delay_float1': dict(l=False, v=True, r=False),
        'delay_clamp1': dict(l=False, v=True, r=False),
        'delay_inphase': dict(l=True, v=True, r=True),
        'single_tlef': dict(v=True),
    }[mode]

    ic_parts = []
    for bn in bl_names:
        sup = 'vdd_v' if bn == 'v' else 'vdd'
        if mode == 'delay_clamp1' and bn in ('l', 'r'):
            # Clamp neighbor nodes solidly to VDD (strict static 1x Miller bound)
            for i in range(n_rc + 1):
                lines.append(f'VCLAMP_{bn}{i} bl_{bn}{i} 0 {vdd}')
            continue
        # 4 precharge PMOS fingers
        for f in range(4):
            lines.append(
                f"XMP_{bn}{f} bl_{bn}0 pre_b {sup} {sup} {d['pmos']} L={d['l_p']}u W={d['w_p']}u "
                f"AD={d['ad_p']}p AS={d['ad_p']}p PD={d['pd_p']}u PS={d['pd_p']}u"
            )
        # Distributed R & C_gnd
        for i in range(n_rc):
            lines.append(f'R_{bn}{i} bl_{bn}{i} bl_{bn}{i + 1} {r_seg:.4f}')
        lines.append(f'CG_{bn}0 bl_{bn}0 0 {c_gnd_seg / 2.0:.4f}f')
        for i in range(1, n_rc):
            lines.append(f'CG_{bn}{i} bl_{bn}{i} 0 {c_gnd_seg:.4f}f')
        lines.append(f'CG_{bn}{n_rc} bl_{bn}{n_rc} 0 {c_gnd_seg / 2.0:.4f}f')
        lines.append(f'CL_{bn} bl_{bn}{n_rc} 0 15f')
        # Pull-down NMOS devices
        is_act = active_map[bn]
        if is_act:
            lines.append(
                f"XMN_ACT_{bn} bl_{bn}{n_rc} wl_act 0 0 {d['nmos']} L={d['l_n']}u W={d['w_n']}u "
                f"AD={d['ad_n']}p AS={d['ad_n']}p PD={d['pd_n']}u PS={d['pd_n']}u"
            )
            off_tot = max(0, n_nmos - 1)
        else:
            off_tot = n_nmos
        for i, cnt in enumerate(dist_counts(off_tot, n_rc), start=1):
            if cnt > 0:
                lines.append(
                    f"XMN_OFF_{bn}{i} bl_{bn}{i} 0 0 0 {d['nmos']} L={d['l_n']}u W={d['w_n']}u "
                    f"AD={d['ad_n']}p AS={d['ad_n']}p PD={d['pd_n']}u PS={d['pd_n']}u M={cnt}"
                )
        for i in range(n_rc + 1):
            init_v = vdd if mode.startswith('xtalk') else 0.0
            ic_parts.append(f'V(bl_{bn}{i})={init_v}')

    # Lateral coupling capacitors between BL_L <-> BL_V and BL_V <-> BL_R
    if mode != 'single_tlef' and c_c > 0:
        for pair in (('l', 'v'), ('v', 'r')):
            a, b = pair
            lines.append(f'CC_{a}{b}0 bl_{a}0 bl_{b}0 {c_c_seg / 2.0:.4f}f')
            for i in range(1, n_rc):
                lines.append(f'CC_{a}{b}{i} bl_{a}{i} bl_{b}{i} {c_c_seg:.4f}f')
            lines.append(f'CC_{a}{b}{n_rc} bl_{a}{n_rc} bl_{b}{n_rc} {c_c_seg / 2.0:.4f}f')

    # Optional weak PMOS keeper on victim BL_V (local min-width feedback inverter + weak PMOS to vdd_v)
    if keeper_l_um is not None:
        kp_w = d['w_p'] if keeper_w_um is None else keeper_w_um
        diff_ext = d['ad_p'] / d['w_p']
        ad_kp = round(diff_ext * kp_w, 4)
        pd_kp = round(2.0 * diff_ext + 2.0 * kp_w, 4)
        lines += [
            'VKP_SENSE vdd_v vdd_kp 0',
            f"XKP_N kp_b bl_v{n_rc} 0 0 {d['nmos']} L={d['l_n']}u W={d['w_n']}u AD={d['ad_n']}p AS={d['ad_n']}p PD={d['pd_n']}u PS={d['pd_n']}u",
            f"XKP_P kp_b bl_v{n_rc} vdd vdd {d['pmos']} L={d['l_p']}u W={d['w_p']}u AD={d['ad_p']}p AS={d['ad_p']}p PD={d['pd_p']}u PS={d['pd_p']}u",
            f"XKP_HOLD bl_v{n_rc} kp_b vdd_kp vdd_kp {d['pmos']} L={keeper_l_um}u W={kp_w}u AD={ad_kp}p AS={ad_kp}p PD={pd_kp}u PS={pd_kp}u",
        ]

    lines.append(f'.ic {" ".join(ic_parts)}')
    if mode.startswith('xtalk'):
        # 1 full cycle: precharge 1..61ns, evaluate 61..120ns -> measure min V(bl_v4) during evaluate (61..120ns)
        lines += [
            f'.tran 0.05n {period_ns}n',
            f'.meas tran v_pre_v  FIND V(bl_v{n_rc}) AT={half + 0.5:.2f}n',
            f'.meas tran v_min_v  MIN V(bl_v{n_rc}) FROM={half + 0.5:.2f}n TO={period_ns - 0.5:.2f}n',
            f'.meas tran v_end_v  FIND V(bl_v{n_rc}) AT={period_ns - 0.5:.2f}n',
            f'.meas tran t_agg_acc TRIG V(wl_act) VAL={vdd * 0.5:.4f} RISE=1 TARG V(bl_l{n_rc}) VAL={vdd * 0.5:.4f} FALL=1',
            '.end',
        ]
    else:
        # 2 full cycles for settled steady-state delay and energy on cycle 2
        lines += [
            f'.tran 0.05n {2.0 * period_ns}n',
            f'.meas tran t_pre90 TRIG V(pre_b) VAL={vdd * 0.5:.4f} FALL=2 TARG V(bl_v{n_rc}) VAL={vdd * 0.9:.4f} RISE=2',
            f'.meas tran t_acc   TRIG V(wl_act) VAL={vdd * 0.5:.4f} RISE=2 TARG V(bl_v{n_rc}) VAL={vdd * 0.5:.4f} FALL=2',
            f'.meas tran t_fall  TRIG V(bl_v{n_rc}) VAL={vdd * 0.9:.4f} FALL=2 TARG V(bl_v{n_rc}) VAL={vdd * 0.1:.4f} FALL=2',
            f'.meas tran q_vdd_v INTEG I(VDD_V) FROM={period_ns}n TO={2.0 * period_ns}n',
        ]
        if keeper_l_um is not None:
            lines.append(
                f'.meas tran q_kp_eval INTEG I(VKP_SENSE) FROM={period_ns + half:.2f}n TO={2.0 * period_ns:.2f}n'
            )
        lines.append('.end')
    return '\n'.join(lines) + '\n'


def run_part2_miller() -> dict:
    # Consistent baseline keeper sizing across all p0 points:
    #   5.0V: W=0.36um, L=0.75um (passes tt_nom, ff_nom, ff_max; audited vs fs_max below)
    #   3.3V: W=0.36um, L=0.70um (passes ALL corners including skewed fs_max)
    BASE_KEEPER = {
        '5p0': (0.36, 0.75),
        '3p3': (0.36, 0.70),
    }
    # Full corner audit sizings at worst-case sparse p0=0.125:
    CORNER_AUDIT_SIZINGS = {
        '5p0': [
            ('W0p36_L0p75', 0.36, 0.75),
            ('W0p36_L0p50', 0.36, 0.50),
            ('W0p48_L0p60', 0.48, 0.60),
        ],
        '3p3': [
            ('W0p36_L0p70', 0.36, 0.70),
        ],
    }
    CORNER_AUDIT_SPEC = [
        ('two_agg_tt_nom', 'tt', 'nom'),
        ('two_agg_ff_nom', 'ff', 'nom'),
        ('two_agg_ff_max', 'ff', 'max'),
        ('two_agg_fs_max', 'fs', 'max'),
        ('two_agg_fs_nomvdd_max', 'fs_nom', 'max'),
        ('two_agg_fs_minvdd_max', 'fs_low', 'max'),
    ]
    SWEEP_5P0_L = (0.50, 0.75, 1.00, 1.50)

    jobs = []
    for volt in ('5p0', '3p3'):
        kp_w, kp_l = BASE_KEEPER[volt]
        for p0 in (0.125, 0.50, 0.9375):
            # Case A: crosstalk noise (nom & max RCX, tt & ff corners, 2-aggressor and 1-aggressor)
            for ck in ('tt', 'ff'):
                jobs.append((f'xt2_{volt}_p{p0}_{ck}_nom', build_3bl_netlist(volt, p0, ck, 'xtalk_2agg', 'nom'), None))
            jobs.append((f'xt2_{volt}_p{p0}_ff_max', build_3bl_netlist(volt, p0, 'ff', 'xtalk_2agg', 'max'), None))
            jobs.append((f'xt1_{volt}_p{p0}_ff_nom', build_3bl_netlist(volt, p0, 'ff', 'xtalk_1agg', 'nom'), None))
            # Mitigation: consistent weak PMOS keeper on BL_V across all p0 points
            jobs.append((f'xt2kp_{volt}_p{p0}_ff_nom', build_3bl_netlist(volt, p0, 'ff', 'xtalk_2agg', 'nom', keeper_l_um=kp_l, keeper_w_um=kp_w), None))
            jobs.append((f'dlykp_{volt}_p{p0}_ss_nom', build_3bl_netlist(volt, p0, 'ss', 'delay_clamp1', 'nom', keeper_l_um=kp_l, keeper_w_um=kp_w), None))
            jobs.append((f'dlykp_{volt}_p{p0}_tt_nom', build_3bl_netlist(volt, p0, 'tt', 'delay_clamp1', 'nom', keeper_l_um=kp_l, keeper_w_um=kp_w), None))

            # Case B: Miller delay (ss 125C) & energy (tt 25C)
            for mode in ('single_tlef', 'delay_float1', 'delay_clamp1', 'delay_inphase'):
                jobs.append((f'dly_{volt}_p{p0}_{mode}_ss', build_3bl_netlist(volt, p0, 'ss', mode, 'nom'), None))
                jobs.append((f'dly_{volt}_p{p0}_{mode}_tt', build_3bl_netlist(volt, p0, 'tt', mode, 'nom'), None))

        # Worst-case p0=0.125 corner audit across tt_nom, ff_nom, ff_max, and skewed fs_max
        for stag, sw, sl in CORNER_AUDIT_SIZINGS[volt]:
            for cname, ck, rcx in CORNER_AUDIT_SPEC:
                jobs.append((
                    f'aud_{volt}_{stag}_{cname}',
                    build_3bl_netlist(volt, 0.125, ck, 'xtalk_2agg', rcx, keeper_l_um=sl, keeper_w_um=sw),
                    None,
                ))
            jobs.append((f'aud_{volt}_{stag}_ss_dly', build_3bl_netlist(volt, 0.125, 'ss', 'delay_clamp1', 'nom', keeper_l_um=sl, keeper_w_um=sw), None))
            jobs.append((f'aud_{volt}_{stag}_tt_dly', build_3bl_netlist(volt, 0.125, 'tt', 'delay_clamp1', 'nom', keeper_l_um=sl, keeper_w_um=sw), None))

        # Persist 5.0V L-sizing sweep at p0=0.125 (W=0.36um, ff_nom + ss/tt clamp1)
        if volt == '5p0':
            for sl in SWEEP_5P0_L:
                jobs.append((f'swp_5p0_L{sl}_xt', build_3bl_netlist('5p0', 0.125, 'ff', 'xtalk_2agg', 'nom', keeper_l_um=sl, keeper_w_um=0.36), None))
                jobs.append((f'swp_5p0_L{sl}_ss', build_3bl_netlist('5p0', 0.125, 'ss', 'delay_clamp1', 'nom', keeper_l_um=sl, keeper_w_um=0.36), None))
                jobs.append((f'swp_5p0_L{sl}_tt', build_3bl_netlist('5p0', 0.125, 'tt', 'delay_clamp1', 'nom', keeper_l_um=sl, keeper_w_um=0.36), None))

    meas = ['v_pre_v', 'v_min_v', 'v_end_v', 't_agg_acc', 't_pre90', 't_acc', 't_fall', 'q_vdd_v', 'q_kp_eval']
    raw = run_parallel_ngspice(jobs, meas, subdir='part2_miller')

    out = dict(
        extraction_source='OpenRCX (OpenROAD) on exact 3-bitline ROM M1(VSS)/M2(BL)/M3(WL) stack using official rules.openrcx.gf180mcuD.{nom,max}, cross-checked with gf180mcuD-extract.tech defaultsidewall',
        domains={},
    )
    for volt in ('5p0', '3p3'):
        d = DOMAINS[volt]
        kp_w, kp_l = BASE_KEEPER[volt]
        l_bl = 512 * d['y_pitch'] + d['l_oh']
        vdd_tt = d['corners']['tt'][1]
        vdd_ff = d['corners']['ff'][1]

        def _glitch(rec, vdd):
            dr_mv = (vdd - rec['v_min_v']) * 1e3
            return dict(
                v_min_v=round(rec['v_min_v'], 4),
                v_end_v=round(rec['v_end_v'], 4),
                peak_droop_mv=round(dr_mv, 1),
                peak_droop_pct_vdd=round(100.0 * (vdd - rec['v_min_v']) / vdd, 2),
                crosses_half_vdd=bool(rec['v_min_v'] < 0.5 * vdd),
            )

        dom_out = dict(
            pitch_um=d['x_pitch'], width_um=d['m2_w'], spacing_um=d['m2_s'],
            r512_bl_length_um=round(l_bl, 2),
            rcx_nom=dict(
                **d['rcx_nom'],
                c_tot_static_ff_um=round(d['rcx_nom']['c_gnd_ff_um'] + 2 * d['rcx_nom']['c_c_1side_ff_um'], 5),
                r512_c_gnd_ff=round(l_bl * d['rcx_nom']['c_gnd_ff_um'], 2),
                r512_c_c_1side_ff=round(l_bl * d['rcx_nom']['c_c_1side_ff_um'], 2),
            ),
            rcx_max=dict(
                **d['rcx_max'],
                c_tot_static_ff_um=round(d['rcx_max']['c_gnd_ff_um'] + 2 * d['rcx_max']['c_c_1side_ff_um'], 5),
            ),
            magic_sidewall_nom_ff_um=d['magic_sidewall_nom_ff_um'],
            case_a_crosstalk=[],
            case_b_miller_delay_energy=[],
        )
        unkept_p0_0p125 = {}
        for p0 in (0.125, 0.50, 0.9375):
            n = round(p0 * 512)
            x_tt = raw[f'xt2_{volt}_p{p0}_tt_nom']
            x_ff = raw[f'xt2_{volt}_p{p0}_ff_nom']
            x_mx = raw[f'xt2_{volt}_p{p0}_ff_max']
            x_1a = raw[f'xt1_{volt}_p{p0}_ff_nom']
            x_kp = raw[f'xt2kp_{volt}_p{p0}_ff_nom']
            d_kp_ss = raw[f'dlykp_{volt}_p{p0}_ss_nom']
            d_kp_tt = raw[f'dlykp_{volt}_p{p0}_tt_nom']
            e_bl_kp_tt = abs(d_kp_tt['q_vdd_v']) * vdd_tt * 1e15
            e_cont_tt = abs(d_kp_tt['q_kp_eval']) * vdd_tt * 1e15

            dom_out['case_a_crosstalk'].append(dict(
                p0=p0, n_nmos=n,
                two_agg_tt_nom=_glitch(x_tt, vdd_tt),
                two_agg_ff_nom=_glitch(x_ff, vdd_ff),
                two_agg_ff_max=_glitch(x_mx, vdd_ff),
                one_agg_ff_nom=_glitch(x_1a, vdd_ff),
                mitigation_weak_keeper_ff_nom=dict(
                    keeper_w_um=kp_w,
                    keeper_l_um=kp_l,
                    **_glitch(x_kp, vdd_ff),
                    ss_clamp1_t_acc_ns=round(d_kp_ss['t_acc'] * 1e9, 3),
                    tt_clamp1_e_bl_fj=round(e_bl_kp_tt, 1),
                    tt_keeper_contention_fj=round(e_cont_tt, 1),
                    tt_keeper_contention_expected_fj=round(e_cont_tt * p0, 1),
                ),
            ))

            # Case B
            modes_res = {}
            for mode in ('single_tlef', 'delay_float1', 'delay_clamp1', 'delay_inphase'):
                ss = raw[f'dly_{volt}_p{p0}_{mode}_ss']
                tt = raw[f'dly_{volt}_p{p0}_{mode}_tt']
                e_bl_tt = abs(tt['q_vdd_v']) * vdd_tt * 1e15
                modes_res[mode] = dict(
                    ss_t_acc_ns=round(ss['t_acc'] * 1e9, 3),
                    ss_t_pre90_ns=round(ss['t_pre90'] * 1e9, 3),
                    ss_t_fall_90_10_ns=round(ss['t_fall'] * 1e9, 3),
                    tt_e_bl_fj=round(e_bl_tt, 1),
                    tt_e_expected_fj=round(e_bl_tt * p0, 1),
                )
            if p0 == 0.125:
                unkept_p0_0p125 = dict(
                    ss_clamp1_t_acc_ns=modes_res['delay_clamp1']['ss_t_acc_ns'],
                    tt_clamp1_e_bl_fj=modes_res['delay_clamp1']['tt_e_bl_fj'],
                )
            ref_acc = modes_res['single_tlef']['ss_t_acc_ns']
            ref_ebl = modes_res['single_tlef']['tt_e_bl_fj']
            dom_out['case_b_miller_delay_energy'].append(dict(
                p0=p0, n_nmos=n,
                **modes_res,
                delta_t_acc_float1_vs_single_pct=round(100.0 * (modes_res['delay_float1']['ss_t_acc_ns'] - ref_acc) / ref_acc, 1),
                delta_t_acc_clamp1_vs_single_pct=round(100.0 * (modes_res['delay_clamp1']['ss_t_acc_ns'] - ref_acc) / ref_acc, 1),
                delta_e_bl_clamp1_vs_single_pct=round(100.0 * (modes_res['delay_clamp1']['tt_e_bl_fj'] - ref_ebl) / ref_ebl, 1),
            ))

        if volt == '5p0':
            swp_list = []
            for sl in SWEEP_5P0_L:
                rx = raw[f'swp_5p0_L{sl}_xt']
                rs = raw[f'swp_5p0_L{sl}_ss']
                rt = raw[f'swp_5p0_L{sl}_tt']
                swp_list.append(dict(
                    keeper_w_um=0.36,
                    keeper_l_um=sl,
                    **_glitch(rx, vdd_ff),
                    ss_clamp1_t_acc_ns=round(rs['t_acc'] * 1e9, 3),
                    tt_clamp1_e_bl_fj=round(abs(rt['q_vdd_v']) * vdd_tt * 1e15, 1),
                    tt_keeper_contention_fj=round(abs(rt['q_kp_eval']) * vdd_tt * 1e15, 1),
                ))
            dom_out['keeper_sizing_sweep_p0_0p125'] = swp_list

        # Full corner audit at p0=0.125 (including skewed fs_max)
        audit_list = []
        for stag, sw, sl in CORNER_AUDIT_SIZINGS[volt]:
            corners_res = {}
            all_pass = True
            for cname, ck, rcx in CORNER_AUDIT_SPEC:
                vdd_c = d['corners'][ck][1]
                g = _glitch(raw[f'aud_{volt}_{stag}_{cname}'], vdd_c)
                g['vdd_v'] = vdd_c
                g['corner_lib'] = d['corners'][ck][0]
                g['temp_c'] = d['corners'][ck][2]
                g['rcx'] = rcx
                corners_res[cname] = g
                if g['crosses_half_vdd']:
                    all_pass = False
            rs = raw[f'aud_{volt}_{stag}_ss_dly']
            rt = raw[f'aud_{volt}_{stag}_tt_dly']
            ss_acc = round(rs['t_acc'] * 1e9, 3)
            e_bl = round(abs(rt['q_vdd_v']) * vdd_tt * 1e15, 1)
            e_cont = round(abs(rt['q_kp_eval']) * vdd_tt * 1e15, 1)
            u_acc = unkept_p0_0p125['ss_clamp1_t_acc_ns']
            u_ebl = unkept_p0_0p125['tt_clamp1_e_bl_fj']
            audit_list.append(dict(
                sizing_id=stag,
                keeper_w_um=sw,
                keeper_l_um=sl,
                p0=0.125,
                all_corners_pass_half_vdd=all_pass,
                **corners_res,
                ss_clamp1_t_acc_ns=ss_acc,
                ss_clamp1_t_acc_delta_vs_unkept_ns=round(ss_acc - u_acc, 3),
                ss_clamp1_t_acc_delta_vs_unkept_pct=round(100.0 * (ss_acc - u_acc) / u_acc, 2),
                tt_clamp1_e_bl_fj=e_bl,
                tt_e_bl_delta_vs_unkept_fj=round(e_bl - u_ebl, 1),
                tt_keeper_contention_fj=e_cont,
                tt_keeper_contention_expected_p0_0p125_fj=round(e_cont * 0.125, 1),
            ))
        dom_out['keeper_corner_audit_p0_0p125'] = audit_list
        out['domains'][volt] = dom_out
    return out


# ============================================================================
# PART 3: Active CMOS StdCell Receiver & Realistic Driver Slews + Non-Overlap
# ============================================================================
def build_active_rx_netlist(
    p0: float,
    ck: str,
    slew_ns: float,
    pre_slew_ns: float | None = None,
    t_nonoverlap_ns: float = 0.5,
    rows: int = 512,
    period_ns: float = 120.0,
) -> str:
    d = DOMAINS['5p0']
    lib_ck, vdd, temp = d['corners'][ck]
    l_bl = rows * d['y_pitch'] + d['l_oh']
    c_m2 = l_bl * d['c_unit_tlef_ff_um']
    r_m2 = (l_bl / d['m2_w']) * d['r_sq']
    n_rc = 4
    c_seg = c_m2 / n_rc
    r_seg = r_m2 / n_rc
    n_nmos = round(p0 * rows)
    pslew = pre_slew_ns if pre_slew_ns is not None else slew_ns
    half = period_ns / 2.0

    # Cycle timing:
    # PRE_B falls at t = 1n (start precharge), rises at t = 1 + half - pslew (end precharge)
    # Wait: define exact 50%-to-50% non-overlap margin!
    # Let PRE_B fall at 1n (width = half - 2n), so PRE_B 50% rise is at t_pre_rise50 = 1 + (half - 2) + 0.5*pslew
    # Let WL 50% rise be at t_wl_rise50 = t_pre_rise50 + t_nonoverlap_ns
    # And WL falls well before next PRE_B fall (1n + period_ns)
    pre_pw = half - 4.0
    t_pre_rise_start = 1.0 + pslew + pre_pw
    t_pre_rise50 = t_pre_rise_start + 0.5 * pslew
    t_wl_rise50 = t_pre_rise50 + t_nonoverlap_ns
    t_wl_rise_start = t_wl_rise50 - 0.5 * slew_ns
    # Ensure WL falls 2 ns before next PRE_B fall (at period_ns + 1n)
    t_wl_fall_start = period_ns - 1.5 - slew_ns
    wl_pw = max(10.0, t_wl_fall_start - (t_wl_rise_start + slew_ns))

    lines = [
        f"* Active Receiver 5.0V R={rows} p0={p0} {ck} wl_slew={slew_ns}n pre_slew={pslew}n nov={t_nonoverlap_ns}n",
        '.include /pdk/gf180mcuD/libs.tech/ngspice/design.ngspice',
        f'.lib /pdk/gf180mcuD/libs.tech/ngspice/sm141064.ngspice {lib_ck}',
        '.include /pdk/gf180mcuD/libs.ref/gf180mcu_fd_sc_mcu7t5v0/spice/gf180mcu_fd_sc_mcu7t5v0.spice',
        f'.temp {temp}',
        '.options reltol=1e-3 abstol=1e-11 vntol=1e-5',
        f'VDD_BL  vdd_bl  0 {vdd}',
        f'VDD_RX  vdd_rx  0 {vdd}',
        'VVSS_RX vss_rx  0 0',
        f'VDD_LD  vdd_ld  0 {vdd}',
        f'VPRE pre_b  0 PULSE({vdd} 0 1n {pslew:.3f}n {pslew:.3f}n {pre_pw:.3f}n {period_ns:.3f}n)',
        f'VWL  wl_act 0 PULSE(0 {vdd} {t_wl_rise_start:.3f}n {slew_ns:.3f}n {slew_ns:.3f}n {wl_pw:.3f}n {period_ns:.3f}n)',
        'VCLK_D clk_d 0 0',
        'VSEL   sel_m 0 0',
    ]
    for f in range(4):
        lines.append(
            f"XMP{f} bl0 pre_b vdd_bl vdd_bl {d['pmos']} L={d['l_p']}u W={d['w_p']}u "
            f"AD={d['ad_p']}p AS={d['ad_p']}p PD={d['pd_p']}u PS={d['pd_p']}u"
        )
    for i in range(n_rc):
        lines.append(f'R{i} bl{i} bl{i + 1} {r_seg:.4f}')
    lines.append(f'C0 bl0 0 {c_seg / 2.0:.4f}f')
    for i in range(1, n_rc):
        lines.append(f'C{i} bl{i} 0 {c_seg:.4f}f')
    lines.append(f'C{n_rc} bl{n_rc} 0 {c_seg / 2.0:.4f}f')
    lines.append(
        f"XMN_ACT bl{n_rc} wl_act 0 0 {d['nmos']} L={d['l_n']}u W={d['w_n']}u "
        f"AD={d['ad_n']}p AS={d['ad_n']}p PD={d['pd_n']}u PS={d['pd_n']}u"
    )
    for i, cnt in enumerate(dist_counts(max(0, n_nmos - 1), n_rc), start=1):
        if cnt > 0:
            lines.append(
                f"XMN_OFF{i} bl{i} 0 0 0 {d['nmos']} L={d['l_n']}u W={d['w_n']}u "
                f"AD={d['ad_n']}p AS={d['ad_n']}p PD={d['pd_n']}u PS={d['pd_n']}u M={cnt}"
            )
    # Official GF180MCU stdcell receiver chain: inv_2 -> mux2_1 -> dffq_1 (D pin)
    lines += [
        f'XRX_INV bl{n_rc} rx_zn vdd_rx vdd_rx vss_rx vss_rx gf180mcu_fd_sc_mcu7t5v0__inv_2',
        'XRX_MUX rx_zn 0 sel_m mux_z vdd_ld vdd_ld 0 0 gf180mcu_fd_sc_mcu7t5v0__mux2_1',
        'XRX_DFF mux_z clk_d dff_q vdd_ld vdd_ld 0 0 gf180mcu_fd_sc_mcu7t5v0__dffq_1',
        'CWIRE_RX rx_zn 0 5f',
        'CWIRE_MX mux_z 0 5f',
    ]
    ic_nodes = ' '.join(f'V(bl{i})=0' for i in range(n_rc + 1))
    # Cycle 2 windows:
    # Precharge window: [period_ns, period_ns + t_pre_rise_start + pslew + 1n]
    # Wait: make split cleanly between precharge and evaluate
    t_c2_start = period_ns
    t_c2_mid = period_ns + min(t_pre_rise_start, t_wl_rise_start) - 1.0
    t_c2_end = 2.0 * period_ns
    lines += [
        f'.ic {ic_nodes}',
        f'.tran 0.05n {t_c2_end:.3f}n',
        f'.meas tran t_pre90     TRIG V(pre_b) VAL={vdd * 0.5:.4f} FALL=2 TARG V(bl{n_rc}) VAL={vdd * 0.9:.4f} RISE=2',
        f'.meas tran t_acc_bl    TRIG V(wl_act) VAL={vdd * 0.5:.4f} RISE=2 TARG V(bl{n_rc}) VAL={vdd * 0.5:.4f} FALL=2',
        f'.meas tran t_acc_inv   TRIG V(wl_act) VAL={vdd * 0.5:.4f} RISE=2 TARG V(rx_zn) VAL={vdd * 0.5:.4f} RISE=2',
        f'.meas tran t_acc_mux   TRIG V(wl_act) VAL={vdd * 0.5:.4f} RISE=2 TARG V(mux_z) VAL={vdd * 0.5:.4f} RISE=2',
        f'.meas tran t_bl_fall   TRIG V(bl{n_rc}) VAL={vdd * 0.9:.4f} FALL=2 TARG V(bl{n_rc}) VAL={vdd * 0.1:.4f} FALL=2',
        f'.meas tran q_bl_cyc    INTEG I(VDD_BL) FROM={t_c2_start:.3f}n TO={t_c2_end:.3f}n',
        f'.meas tran q_bl_eval   INTEG I(VDD_BL) FROM={t_c2_mid:.3f}n TO={t_c2_end:.3f}n',
        f'.meas tran q_rx_cyc    INTEG I(VDD_RX) FROM={t_c2_start:.3f}n TO={t_c2_end:.3f}n',
        # Pure short-circuit crowbar charge in inv_2:
        #   - During BL rising (precharge, rx_zn falling): ALL current out of VDD_RX is pure crowbar!
        #   - During BL falling (evaluate, rx_zn rising): ALL current into VSS_RX is pure crowbar!
        f'.meas tran q_sc_pre    INTEG I(VDD_RX) FROM={t_c2_start:.3f}n TO={t_c2_mid:.3f}n',
        f'.meas tran q_sc_eval   INTEG I(VVSS_RX) FROM={t_c2_mid:.3f}n TO={t_c2_end:.3f}n',
        '.end',
    ]
    return '\n'.join(lines) + '\n'


def run_part3_active_receiver() -> dict:
    jobs = []
    # Slew sweep across p0 in {0.125, 0.50, 0.9375} and slew in {0.25, 0.5, 1.0, 1.5} ns at tt 25C & ss 125C
    for p0 in (0.125, 0.50, 0.9375):
        for slew in (0.25, 0.5, 1.0, 1.5):
            for ck in ('tt', 'ss'):
                jobs.append((f'rx_p{p0}_s{slew}_{ck}', build_active_rx_netlist(p0, ck, slew, slew, 0.5), None))

    # Non-overlap contention sweep at tt 25C (clean PRE_B slew = 0.5ns vs unfixed PRE_B slew = 4.66ns!)
    for p0 in (0.125, 0.50):
        for pre_tag, pslew in (('clean_0p5ns', 0.5), ('unfixed_4p66ns', 4.66)):
            for nov in (-0.5, 0.0, 0.25, 0.5, 1.0):
                jobs.append((f'nov_p{p0}_{pre_tag}_n{nov}', build_active_rx_netlist(p0, 'tt', 0.5, pslew, nov), None))

    meas = ['t_pre90', 't_acc_bl', 't_acc_inv', 't_acc_mux', 't_bl_fall',
            'q_bl_cyc', 'q_bl_eval', 'q_rx_cyc', 'q_sc_pre', 'q_sc_eval']
    raw = run_parallel_ngspice(jobs, meas, subdir='part3_receiver')

    vdd_tt = 5.0
    slew_sweep = []
    for p0 in (0.125, 0.50, 0.9375):
        n = round(p0 * 512)
        for slew in (0.25, 0.5, 1.0, 1.5):
            tt = raw[f'rx_p{p0}_s{slew}_tt']
            ss = raw[f'rx_p{p0}_s{slew}_ss']
            e_bl = abs(tt['q_bl_cyc']) * vdd_tt * 1e15
            e_rx_tot = abs(tt['q_rx_cyc']) * vdd_tt * 1e15
            e_sc_pre = abs(tt['q_sc_pre']) * vdd_tt * 1e15
            e_sc_eval = abs(tt['q_sc_eval']) * vdd_tt * 1e15
            e_sc_tot = e_sc_pre + e_sc_eval
            slew_sweep.append(dict(
                p0=p0, n_nmos=n, driver_slew_ns=slew,
                tt_bl_fall_90_10_ns=round(tt['t_bl_fall'] * 1e9, 3),
                tt_e_bl_fj=round(e_bl, 1),
                tt_e_rx_total_fj=round(e_rx_tot, 2),
                tt_e_sc_pre_fj=round(e_sc_pre, 2),
                tt_e_sc_eval_fj=round(e_sc_eval, 2),
                tt_e_sc_total_fj=round(e_sc_tot, 2),
                tt_e_sc_pct_of_bl=round(100.0 * e_sc_tot / max(e_bl, 1e-6), 2),
                tt_t_acc_bl_ns=round(tt['t_acc_bl'] * 1e9, 3),
                tt_t_acc_mux_ns=round(tt['t_acc_mux'] * 1e9, 3),
                ss_bl_fall_90_10_ns=round(ss['t_bl_fall'] * 1e9, 3),
                ss_t_acc_bl_ns=round(ss['t_acc_bl'] * 1e9, 3),
                ss_t_acc_inv_ns=round(ss['t_acc_inv'] * 1e9, 3),
                ss_t_acc_mux_ns=round(ss['t_acc_mux'] * 1e9, 3),
                ss_t_pre90_ns=round(ss['t_pre90'] * 1e9, 3),
            ))

    nonoverlap = []
    for p0 in (0.125, 0.50):
        for pre_tag, pslew in (('clean_0p5ns', 0.5), ('unfixed_4p66ns', 4.66)):
            for nov in (-0.5, 0.0, 0.25, 0.5, 1.0):
                tt = raw[f'nov_p{p0}_{pre_tag}_n{nov}']
                e_bl = abs(tt['q_bl_cyc']) * vdd_tt * 1e15
                e_cont = abs(tt['q_bl_eval']) * vdd_tt * 1e15
                nonoverlap.append(dict(
                    p0=p0, pre_b_case=pre_tag, pre_b_slew_ns=pslew,
                    t_nonoverlap_50pct_ns=nov,
                    e_bl_total_fj=round(e_bl, 1),
                    e_contention_eval_fj=round(e_cont, 2),
                    contention_pct_of_bl=round(100.0 * e_cont / max(e_bl, 1e-6), 2),
                    t_acc_bl_ns=round(tt['t_acc_bl'] * 1e9, 3),
                ))

    return dict(
        receiver_chain='gf180mcu_fd_sc_mcu7t5v0__inv_2 -> mux2_1 -> dffq_1 (official PDK SPICE subcircuits)',
        voltage='5.0V thick-oxide',
        rows=512,
        slew_sweep=slew_sweep,
        pre_wl_nonoverlap=nonoverlap,
    )


# ============================================================================
# PART 4: Monte Carlo Vth/u0 Variation (N = 200, official PDK sw_stat_mismatch=1)
# ============================================================================
def build_mc_netlist(volt: str, p0: float, rows: int = 512, period_ns: float = 120.0) -> str:
    d = DOMAINS[volt]
    lib_ck, vdd, temp = d['corners']['ss']
    l_bl = rows * d['y_pitch'] + d['l_oh']
    c_m2 = l_bl * d['c_unit_tlef_ff_um']
    r_m2 = (l_bl / d['m2_w']) * d['r_sq']
    n_rc = 4
    c_seg = c_m2 / n_rc
    r_seg = r_m2 / n_rc
    n_nmos = round(p0 * rows)
    slew = d['slew_ns']
    half = period_ns / 2.0

    lines = [
        f"* Monte Carlo ss 125C {volt} R={rows} p0={p0} (official PDK sw_stat_mismatch=1)",
        '.include /pdk/gf180mcuD/libs.tech/ngspice/design.ngspice',
        '.param sw_stat_mismatch=1',
        f'.lib /pdk/gf180mcuD/libs.tech/ngspice/sm141064.ngspice {lib_ck}',
    ]
    if volt == '5p0':
        lines.append('.include /pdk/gf180mcuD/libs.ref/gf180mcu_fd_sc_mcu7t5v0/spice/gf180mcu_fd_sc_mcu7t5v0.spice')
    lines += [
        f'.temp {temp}',
        '.options reltol=1e-3 abstol=1e-11 vntol=1e-5',
        f'VDD vdd 0 {vdd}',
        f'VPRE pre_b 0 PULSE({vdd} 0 1n {slew}n {slew}n {half - slew:.3f}n {period_ns}n)',
        f'VWL wl_act 0 PULSE(0 {vdd} {1.0 + half:.3f}n {slew}n {slew}n {half - 1.0 - slew:.3f}n {period_ns}n)',
    ]
    for f in range(4):
        lines.append(
            f"XMP{f} bl0 pre_b vdd vdd {d['pmos']} L={d['l_p']}u W={d['w_p']}u "
            f"AD={d['ad_p']}p AS={d['ad_p']}p PD={d['pd_p']}u PS={d['pd_p']}u"
        )
    for i in range(n_rc):
        lines.append(f'R{i} bl{i} bl{i + 1} {r_seg:.4f}')
    lines.append(f'C0 bl0 0 {c_seg / 2.0:.4f}f')
    for i in range(1, n_rc):
        lines.append(f'C{i} bl{i} 0 {c_seg:.4f}f')
    lines.append(f'C{n_rc} bl{n_rc} 0 {c_seg / 2.0:.4f}f')
    lines.append(
        f"XMN_ACT bl{n_rc} wl_act 0 0 {d['nmos']} L={d['l_n']}u W={d['w_n']}u "
        f"AD={d['ad_n']}p AS={d['ad_n']}p PD={d['pd_n']}u PS={d['pd_n']}u"
    )
    for i, cnt in enumerate(dist_counts(max(0, n_nmos - 1), n_rc), start=1):
        if cnt > 0:
            lines.append(
                f"XMN_OFF{i} bl{i} 0 0 0 {d['nmos']} L={d['l_n']}u W={d['w_n']}u "
                f"AD={d['ad_n']}p AS={d['ad_n']}p PD={d['pd_n']}u PS={d['pd_n']}u M={cnt}"
            )
    if volt == '5p0':
        lines += [
            f'XRX_INV bl{n_rc} rx_zn vdd vdd 0 0 gf180mcu_fd_sc_mcu7t5v0__inv_2',
            'CLOAD rx_zn 0 15f',
        ]
    else:
        lines.append(f'CLOAD bl{n_rc} 0 15f')
    ic_nodes = ' '.join(f'V(bl{i})=0' for i in range(n_rc + 1))
    lines += [
        f'.ic {ic_nodes}',
        f'.tran 0.05n {2.0 * period_ns}n',
        f'.meas tran t_pre90 TRIG V(pre_b) VAL={vdd * 0.5:.4f} FALL=2 TARG V(bl{n_rc}) VAL={vdd * 0.9:.4f} RISE=2',
        f'.meas tran t_acc   TRIG V(wl_act) VAL={vdd * 0.5:.4f} RISE=2 TARG V(bl{n_rc}) VAL={vdd * 0.5:.4f} FALL=2',
    ]
    if volt == '5p0':
        lines.append(f'.meas tran t_acc_inv TRIG V(wl_act) VAL={vdd * 0.5:.4f} RISE=2 TARG V(rx_zn) VAL={vdd * 0.5:.4f} RISE=2')
    lines.append('.end')
    return '\n'.join(lines) + '\n'


def summarize_mc(vals_ns: list[float]) -> dict:
    s = sorted(vals_ns)
    n = len(s)
    mu = statistics.mean(s)
    sd = statistics.stdev(s)
    p95 = s[min(n - 1, int(math.ceil(0.95 * n)) - 1)]
    p99 = s[min(n - 1, int(math.ceil(0.99 * n)) - 1)]
    return dict(
        n=n,
        mean_ns=round(mu, 3),
        std_ns=round(sd, 3),
        cv_pct=round(100.0 * sd / mu, 2),
        min_ns=round(s[0], 3),
        p95_ns=round(p95, 3),
        p99_ns=round(p99, 3),
        max_ns=round(s[-1], 3),
        mean_plus_3sigma_ns=round(mu + 3.0 * sd, 3),
    )


def run_part4_monte_carlo(n_trials: int = 200) -> dict:
    jobs = []
    # Reuse 4 netlist templates via separate tags or write per-trial? Writing 800 tiny files is <0.1s.
    base_nets = {}
    for volt in ('5p0', '3p3'):
        for p0 in (0.125, 0.50):
            base_nets[(volt, p0)] = build_mc_netlist(volt, p0)
            for k in range(n_trials):
                seed = 10001 + k
                jobs.append((f'mc_{volt}_p{p0}_k{k:03d}', base_nets[(volt, p0)], seed))

    raw = run_parallel_ngspice(jobs, ['t_pre90', 't_acc', 't_acc_inv'], n_workers=16, subdir='part4_mc')
    out = dict(
        method='Official gf180mcuD sm141064.ngspice fets_mm local mismatch (sw_stat_mismatch=1, independent per-trial rndseed)',
        corner='ss 125C',
        rows=512,
        n_trials=n_trials,
        domains={},
    )
    for volt in ('5p0', '3p3'):
        dom = dict(
            vdd_v=DOMAINS[volt]['corners']['ss'][1],
            pdk_mismatch=DOMAINS[volt]['pdk_mismatch'],
            cases=[],
        )
        for p0 in (0.125, 0.50):
            t_acc_list, t_pre_list, t_inv_list = [], [], []
            for k in range(n_trials):
                r = raw[f'mc_{volt}_p{p0}_k{k:03d}']
                if r['errors'] or 't_acc' not in r or 't_pre90' not in r:
                    raise RuntimeError(f'MC trial failed: {volt} p0={p0} k={k}: {r}')
                t_acc_list.append(r['t_acc'] * 1e9)
                t_pre_list.append(r['t_pre90'] * 1e9)
                if volt == '5p0' and 't_acc_inv' in r:
                    t_inv_list.append(r['t_acc_inv'] * 1e9)
            rec = dict(
                p0=p0, n_nmos=round(p0 * 512),
                t_acc=summarize_mc(t_acc_list),
                t_pre90=summarize_mc(t_pre_list),
            )
            if t_inv_list:
                rec['t_acc_with_inv2'] = summarize_mc(t_inv_list)
            dom['cases'].append(rec)
        out['domains'][volt] = dom
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--only-part2', action='store_true', help='Re-run only Part 2 (Miller crosstalk & keeper audit) and update spice_safety.json in place')
    args = ap.parse_args()

    out_path = OUT_DIR / 'spice_safety.json'
    t0 = time.time()
    if args.only_part2:
        existing = json.loads(out_path.read_text())
        print('[2/4] Running 3-bitline Metal2 OpenRCX Miller coupling & keeper corner audit...')
        existing['miller_crosstalk'] = run_part2_miller()
        out_path.write_text(json.dumps(existing, indent=2) + '\n')
        print(f'Updated miller_crosstalk in {out_path} ({out_path.stat().st_size:,} bytes) in {time.time() - t0:.1f}s')
        return

    print('[1/4] Running worst-case ff 125C leakage droop...')
    p1 = run_part1_leakage()
    print(f'      Done ({time.time() - t0:.1f}s)')

    t1 = time.time()
    print('[2/4] Running 3-bitline Metal2 OpenRCX Miller coupling & crosstalk...')
    p2 = run_part2_miller()
    print(f'      Done ({time.time() - t1:.1f}s)')

    t2 = time.time()
    print('[3/4] Running active CMOS stdcell receiver & PRE_B/WL non-overlap...')
    p3 = run_part3_active_receiver()
    print(f'      Done ({time.time() - t2:.1f}s)')

    t3 = time.time()
    print('[4/4] Running N=200 official PDK Monte Carlo Vth/u0 variation (800 runs)...')
    p4 = run_part4_monte_carlo(200)
    print(f'      Done ({time.time() - t3:.1f}s)')

    result = dict(
        simulator='ngspice-42 (permacast-ngspice:latest)',
        pdk='gf180mcuD (design.ngspice + sm141064.ngspice + gf180mcu_fd_sc_mcu7t5v0.spice + OpenRCX)',
        total_runtime_s=round(time.time() - t0, 1),
        leakage_droop=p1,
        miller_crosstalk=p2,
        active_receiver=p3,
        monte_carlo=p4,
    )
    out_path.write_text(json.dumps(result, indent=2) + '\n')
    print(f'\nWrote {out_path} ({out_path.stat().st_size:,} bytes) in {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
