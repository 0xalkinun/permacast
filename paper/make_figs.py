#!/usr/bin/env python3
"""Generate all 6 publication-grade vector PDF figures for Paper 1 (PER-5).

Reads verified measured/extracted data from out/paper1_data/paper1_metrics.json
and die micrographs from boards/*-die.png, producing deterministic vector PDFs
in paper/figs/fig1..6.pdf.
"""
from __future__ import annotations

import json
import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / 'out/paper1_data/paper1_metrics.json'
OUT_DIR = ROOT / 'paper/figs'

# Colorblind-safe Okabe-Ito / Tol academic palette
NAVY = '#1B365D'
TEAL = '#008080'
ORANGE = '#D95F02'
CRIMSON = '#B2182B'
SLATE = '#4D4D4D'
GOLD = '#E6AB02'
LIGHT_SLATE = '#94A3B8'
BLUE = '#2B6CB0'
PALE_TEAL = '#E6F4F4'
PALE_RED = '#FDECEC'
PALE_NAVY = '#EBF0F7'
PALE_GOLD = '#FEF7E0'
GRID_C = '#E2E8F0'


def fmt_hu(val: float, digits: int = 1) -> str:
    """Half-up decimal formatting to avoid Python banker's-rounding drift."""
    q = Decimal('1') if digits == 0 else Decimal('1.' + '0' * digits)
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def apply_style() -> None:
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Liberation Sans', 'Arial'],
        'mathtext.fontset': 'dejavusans',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'font.size': 8.0,
        'axes.titlesize': 8.3,
        'axes.titleweight': 'bold',
        'axes.labelsize': 7.8,
        'xtick.labelsize': 7.2,
        'ytick.labelsize': 7.2,
        'legend.fontsize': 7.0,
        'axes.linewidth': 0.65,
        'axes.edgecolor': '#334155',
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.minor.width': 0.45,
        'ytick.minor.width': 0.45,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'grid.color': GRID_C,
        'grid.linewidth': 0.55,
        'savefig.dpi': 300,
    })


def clean_ax(ax, grid_axis: str = 'both') -> None:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle='--', alpha=0.85, linewidth=0.5)


def save_fig(fig: plt.Figure, name: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    fig.savefig(path, format='pdf', bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 1: Co-Design Overview Schematic
# ---------------------------------------------------------------------------
def make_fig1(data: dict) -> Path:
    fig = plt.figure(figsize=(7.0, 2.85))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.34, 1.34, 1.02], wspace=0.14)

    # --- Panel (a): 1T NOR Bitcell & sym3 Mapping ---
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')
    ax.text(5.0, 9.88, '(a) 1T NOR Bitcell & sym3', fontsize=7.3,
            fontweight='bold', color=NAVY, ha='center', va='top')

    # Left bitcell box: bit = 1 (NMOS omitted)
    ax.add_patch(FancyBboxPatch((0.15, 4.95), 4.55, 4.20, boxstyle='round,pad=0.10',
                                facecolor=PALE_TEAL, edgecolor=TEAL, linewidth=0.85))
    ax.text(2.42, 8.84, 'Stored bit = 1', fontsize=6.5, fontweight='bold', color=TEAL, ha='center')
    ax.plot([2.95, 2.95], [6.15, 8.40], color=NAVY, lw=1.45)
    ax.text(3.16, 8.18, 'BL', fontsize=5.9, fontweight='bold', color=NAVY)
    ax.plot([0.55, 2.02], [7.30, 7.30], color=ORANGE, lw=1.30)
    ax.text(0.55, 7.56, 'WL', fontsize=5.9, fontweight='bold', color=ORANGE)
    ax.add_patch(Rectangle((2.10, 6.72), 0.72, 1.15, fill=False, edgecolor=TEAL,
                           linestyle='--', linewidth=0.85))
    ax.text(2.46, 7.30, 'X', fontsize=7.5, fontweight='bold', color=TEAL, ha='center', va='center')
    ax.text(2.42, 5.48, 'NMOS omitted\n0 cap, 0 discharge', fontsize=5.4,
            color='#0F4C4C', ha='center', va='center', linespacing=1.18)

    # Right bitcell box: bit = 0 (NMOS present)
    ax.add_patch(FancyBboxPatch((5.20, 4.95), 4.65, 4.20, boxstyle='round,pad=0.10',
                                facecolor=PALE_RED, edgecolor=CRIMSON, linewidth=0.85))
    ax.text(7.52, 8.84, 'Stored bit = 0', fontsize=6.5, fontweight='bold', color=CRIMSON, ha='center')
    ax.plot([8.10, 8.10], [6.22, 8.40], color=NAVY, lw=1.45)
    ax.text(8.30, 8.18, 'BL', fontsize=5.9, fontweight='bold', color=NAVY)
    ax.plot([5.55, 7.02], [7.30, 7.30], color=ORANGE, lw=1.30)
    ax.text(5.55, 7.56, 'WL', fontsize=5.9, fontweight='bold', color=ORANGE)
    ax.plot([7.02, 7.02], [6.80, 7.80], color=CRIMSON, lw=1.45)
    ax.plot([7.25, 7.25], [6.80, 7.80], color=CRIMSON, lw=1.25)
    ax.plot([7.25, 8.10], [7.68, 7.68], color=CRIMSON, lw=1.15)
    ax.plot([8.10], [7.68], 'o', color=CRIMSON, ms=2.3)
    ax.plot([7.25, 7.66, 7.66], [6.90, 6.90, 6.40], color=CRIMSON, lw=1.15)
    ax.plot([7.38, 7.94], [6.40, 6.40], color=SLATE, lw=1.15)
    ax.plot([7.50, 7.82], [6.26, 6.26], color=SLATE, lw=0.85)
    ax.text(7.66, 6.02, 'VSS', fontsize=5.1, color=SLATE, ha='center')
    ax.text(7.52, 5.40, 'NMOS present\n+$C_d$, pulls BL low', fontsize=5.4,
            color='#7F1D1D', ha='center', va='center', linespacing=1.18)

    # Bottom half: clean non-overlapping sym3 mapping table
    ax.add_patch(FancyBboxPatch((0.15, 0.20), 9.70, 4.32, boxstyle='round,pad=0.08',
                                facecolor='#FFFFFF', edgecolor='#CBD5E1', linewidth=0.75))
    ax.text(0.32, 4.16, 'Weight', fontsize=5.4, fontweight='bold', color=SLATE)
    ax.text(3.75, 4.16, "Raw 2's", fontsize=5.4, fontweight='bold', color=CRIMSON, ha='center')
    ax.text(7.05, 4.16, 'sym3', fontsize=5.4, fontweight='bold', color=TEAL, ha='center')
    ax.text(9.65, 4.16, 'NMOS', fontsize=5.4, fontweight='bold', color=NAVY, ha='right')
    ax.plot([0.28, 9.70], [3.86, 3.86], color='#CBD5E1', lw=0.6)

    rows_sym = [
        ('w = 0', '000 (3T)', '111', '0T', TEAL, PALE_TEAL),
        ('-1,+1,-2', '111/001/110', '110/101/011', '1T', NAVY, None),
        ('+2,+3,-3', '010/011/101', '001/010/100', '2T', SLATE, None),
        ('w = -4', '100 (2T)', '000', '3T', CRIMSON, None),
    ]
    y_pos = [3.36, 2.48, 1.60, 0.72]
    for (lbl, raw_s, s3_s, nt, col, bg), yp in zip(rows_sym, y_pos):
        if bg:
            ax.add_patch(Rectangle((0.26, yp - 0.34), 9.48, 0.72, facecolor=bg, edgecolor='none'))
        ax.text(0.32, yp, lbl, fontsize=5.15, color=col, fontweight='bold' if bg else 'normal', va='center')
        ax.text(3.75, yp, raw_s, fontsize=4.95, color=CRIMSON if bg else SLATE, ha='center', va='center',
                fontweight='bold' if bg else 'normal')
        ax.text(7.05, yp, s3_s, fontsize=4.95, color=col, ha='center', va='center',
                fontweight='bold' if bg else 'normal')
        ax.text(9.65, yp, nt, fontsize=5.35, color=col, ha='right', va='center', fontweight='bold')

    # --- Panel (b): Physical ANT.1 Feedback & Segmented Poly2 ---
    ax2 = fig.add_subplot(gs[1])
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis('off')
    ax2.text(5.0, 9.88, '(b) ANT.1 & Segmented Poly2', fontsize=7.3,
             fontweight='bold', color=NAVY, ha='center', va='top')

    # Top box: Continuous Poly2 failure
    ax2.add_patch(FancyBboxPatch((0.15, 5.05), 9.70, 4.10, boxstyle='round,pad=0.10',
                                 facecolor=PALE_RED, edgecolor=CRIMSON, linewidth=0.85))
    ax2.text(5.00, 8.85, 'Continuous Poly2 (1,536 cols, 1,326 µm)', fontsize=5.25,
             fontweight='bold', color=CRIMSON, ha='center', va='center')
    ax2.add_patch(Rectangle((0.48, 7.50), 9.04, 0.44, facecolor=CRIMSON, edgecolor='#7F1D1D', lw=0.65))
    ax2.text(5.55, 7.72, 'Unbroken Poly2 Wordline', fontsize=5.5, color='white',
             fontweight='bold', ha='center', va='center')
    ax2.add_patch(Rectangle((1.65, 6.95), 0.34, 1.52, facecolor=NAVY, edgecolor='white', lw=0.55, zorder=4))
    ax2.annotate('Sparse QAT:\n1 NMOS gate', xy=(1.82, 6.92), xytext=(2.15, 5.95),
                 fontsize=5.2, color=NAVY, fontweight='bold', va='center', ha='center',
                 arrowprops=dict(arrowstyle='->', color=NAVY, lw=0.8))
    ax2.add_patch(FancyBboxPatch((4.45, 5.36), 5.12, 1.18, boxstyle='round,pad=0.06',
                                 facecolor='#FFFFFF', edgecolor=CRIMSON, lw=0.75))
    ax2.text(7.01, 5.95, 'ANT.1 up to 2,455\n(>200 limit: 103 rows)',
             fontsize=5.15, color=CRIMSON, fontweight='bold', ha='center', va='center', linespacing=1.18)

    # Bottom box: Segmented Poly2 + Trimmed M3
    ax2.add_patch(FancyBboxPatch((0.15, 0.20), 9.70, 4.45, boxstyle='round,pad=0.10',
                                 facecolor=PALE_TEAL, edgecolor=TEAL, linewidth=0.85))
    ax2.text(5.00, 4.36, 'Segmented Poly2 (16-col) + Trimmed M3', fontsize=5.25,
             fontweight='bold', color=TEAL, ha='center', va='center')

    ax2.add_patch(Rectangle((0.48, 3.36), 6.62, 0.24, facecolor=BLUE, edgecolor=NAVY, lw=0.55))
    ax2.text(5.00, 3.82, 'M3 WL strap (trimmed at last active block)', fontsize=5.1,
             color=NAVY, ha='center', fontweight='bold')
    blk_xs = [(0.48, 2.44, True, 'Blk 0\n(active)'),
              (2.81, 4.77, False, 'Blk 1\n(all-1)'),
              (5.14, 7.10, True, 'Blk 2\n(active)'),
              (7.47, 9.43, False, 'Blk 3\n(all-1)')]
    for x0, x1, active, blbl in blk_xs:
        if active:
            ax2.add_patch(Rectangle((x0, 2.38), x1 - x0, 0.34, facecolor=TEAL, edgecolor='#0F4C4C', lw=0.65))
            sx = x1 - 0.16
            ax2.plot([sx, sx], [2.72, 3.36], color=ORANGE, lw=1.35)
            ax2.plot([sx], [3.48], 's', color=ORANGE, ms=2.8)
            ax2.add_patch(Rectangle((x0 + 0.50, 2.04), 0.28, 1.00, facecolor=NAVY, edgecolor='white', lw=0.45))
            ax2.text((x0 + x1) / 2, 1.56, blbl, fontsize=5.1, color='#0F4C4C',
                     ha='center', va='center', fontweight='bold', linespacing=1.08)
        else:
            ax2.add_patch(Rectangle((x0, 2.38), x1 - x0, 0.34, fill=False, edgecolor='#94A3B8',
                                    linestyle=':', lw=0.75))
            ax2.text((x0 + x1) / 2, 2.55, 'omitted', fontsize=4.95, color=SLATE, ha='center', va='center')
            ax2.text((x0 + x1) / 2, 1.56, blbl, fontsize=5.1, color=SLATE,
                     ha='center', va='center', linespacing=1.08)

    ax2.add_patch(FancyBboxPatch((0.36, 0.42), 9.28, 0.72, boxstyle='round,pad=0.05',
                                 facecolor='#FFFFFF', edgecolor=TEAL, lw=0.75))
    ax2.text(5.00, 0.78, '12.2 µm seg: ANT.1 ≤ 23.7 (0 vio, 0 µm²)',
             fontsize=4.75, color=TEAL, fontweight='bold', ha='center', va='center')

    # --- Panel (c): Closed-Loop Co-Design Stack ---
    ax3 = fig.add_subplot(gs[2])
    ax3.set_xlim(0, 10)
    ax3.set_ylim(0, 10)
    ax3.axis('off')
    ax3.text(4.6, 9.88, '(c) Co-Design Stack', fontsize=7.3,
             fontweight='bold', color=NAVY, ha='center', va='top')

    stages = [
        ('1. Transistor-Del. QAT', '--nmos-reg (w → 0)', PALE_GOLD, GOLD, '#7C4D00'),
        ('2. Bit-Level Encoding', 'sym3 + col_inv (0 → 111)', PALE_TEAL, TEAL, '#0F4C4C'),
        ('3. Segmented 1T Array', '16-col Poly2, BSIM3', PALE_NAVY, NAVY, NAVY),
        ('4. ICG + clkbuf_4', '7.09× lower standby', '#FFF1E6', ORANGE, '#8A3B00'),
        ('5. 9-Corner GDSII', '12.92 mm², 0 deep DRC', '#EEF2FF', '#3730A3', '#312E81'),
    ]
    ys = [7.78, 5.92, 4.06, 2.20, 0.34]
    bw, bh = 8.00, 1.32
    bx = 0.15
    for i, ((t1, t2, bg, ec, tc), y0) in enumerate(zip(stages, ys)):
        ax3.add_patch(FancyBboxPatch((bx, y0), bw, bh, boxstyle='round,pad=0.08',
                                     facecolor=bg, edgecolor=ec, linewidth=0.85))
        ax3.text(bx + bw / 2, y0 + 0.88, t1, fontsize=5.8, fontweight='bold', color=tc, ha='center', va='center')
        ax3.text(bx + bw / 2, y0 + 0.36, t2, fontsize=5.2, color=SLATE, ha='center', va='center')
        if i < len(stages) - 1:
            ax3.annotate('', xy=(bx + bw / 2, ys[i + 1] + bh + 0.06), xytext=(bx + bw / 2, y0 - 0.04),
                         arrowprops=dict(arrowstyle='->', color=SLATE, lw=1.0))

    fb_x = 8.85
    ax3.plot([bx + bw + 0.10, fb_x, fb_x], [4.72, 4.72, 8.44], color=CRIMSON, lw=1.0, linestyle='--')
    ax3.annotate('', xy=(bx + bw + 0.10, 8.44), xytext=(fb_x, 8.44),
                 arrowprops=dict(arrowstyle='->', color=CRIMSON, lw=1.0))
    ax3.text(9.55, 6.58, 'SPICE & ANT.1\nfeedback', fontsize=5.2, fontweight='bold',
             color=CRIMSON, rotation=90, ha='center', va='center', linespacing=1.12)

    return save_fig(fig, 'fig1_codesign_overview.pdf')


# ---------------------------------------------------------------------------
# Figure 2: Superlinear BSIM3 Bitline Energy & Precharge Scaling
# ---------------------------------------------------------------------------
def make_fig2(data: dict) -> Path:
    bsim = data['bsim3_scaling']
    fits = bsim['fits']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.72))
    fig.subplots_adjust(wspace=0.33, top=0.80, bottom=0.17)

    r_vals = [128, 256, 512, 1024]
    r_colors = {128: SLATE, 256: TEAL, 512: ORANGE, 1024: CRIMSON}
    r_markers = {128: 's', 256: '^', 512: 'D', 1024: 'o'}

    p0_dense = np.linspace(0.05, 0.96, 120)

    for volt, ls, mfc_mode in (('5p0', '-', 'filled'), ('3p3', '--', 'hollow')):
        finfo = fits[volt]
        c0, cw, cd, vdd = finfo['C0_ff'], finfo['Cw_ff_per_row'], finfo['Cd_ff_per_nmos'], finfo['vdd_v']
        v2 = vdd ** 2
        pts_by_r = {r: [] for r in r_vals}
        for pt in finfo['points']:
            pts_by_r[pt['rows']].append(pt)

        for r in r_vals:
            col = r_colors[r]
            mk = r_markers[r]
            pts = sorted(pts_by_r[r], key=lambda x: x['p0'])
            xs = [p['p0'] for p in pts]
            ys_e = [p['e_expected_tt_fj'] for p in pts]
            ys_pre = [p['ss_t_pre90_ns'] for p in pts]

            e_curve = p0_dense * (c0 + cw * r + p0_dense * r * cd) * v2
            ax1.plot(p0_dense, e_curve, linestyle=ls, color=col, lw=1.15, alpha=0.92)
            ax1.plot(xs, ys_e, linestyle='none', marker=mk, color=col, ms=4.1,
                     markerfacecolor=col if mfc_mode == 'filled' else 'white',
                     markeredgewidth=0.95, zorder=4)

            ax2.plot(xs, ys_pre, linestyle=ls, marker=mk, color=col, lw=1.15, ms=4.1,
                     markerfacecolor=col if mfc_mode == 'filled' else 'white',
                     markeredgewidth=0.95, zorder=4)

    # Panel (a) formatting
    ax1.set_yscale('log')
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(14, 28000)
    ax1.set_xlabel('Bitline NMOS Occupancy $p_0$')
    ax1.set_ylabel('Expected Bitline Energy $E_{bl} \\cdot p_0$ (fJ, tt)')
    ax1.set_title('(a) Superlinear BSIM3 Energy Scaling', pad=6)
    clean_ax(ax1)

    f5, f3 = fits['5p0'], fits['3p3']
    fit_txt = (
        f'Fit: $p_0(C_0 + C_w R + p_0 R C_d)V_{{DD}}^2$\n'
        f'5.0V: $R^2$={f5["r2_expected"]:.4f}, RMS={f5["rms_rel_err_pct"]:.2f}%\n'
        f'3.3V: $R^2$={f3["r2_expected"]:.4f}, RMS={f3["rms_rel_err_pct"]:.2f}%'
    )
    ax1.text(0.97, 0.04, fit_txt, transform=ax1.transAxes, fontsize=6.0,
             ha='right', va='bottom', color=NAVY,
             bbox=dict(boxstyle='round,pad=0.26', facecolor='white', edgecolor='#CBD5E1', lw=0.7, alpha=0.96),
             zorder=6)

    ax1.annotate('44.1× drop\n(R=512, 5V)', xy=(0.0625, 180.9), xytext=(0.09, 6800),
                 fontsize=6.2, fontweight='bold', color=ORANGE,
                 bbox=dict(boxstyle='round,pad=0.16', fc='white', ec='none', alpha=0.8),
                 arrowprops=dict(arrowstyle='->', color=ORANGE, lw=0.85, connectionstyle='arc3,rad=0.22'))

    # Panel (b) formatting
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0, 24.0)
    ax2.set_xlabel('Bitline NMOS Occupancy $p_0$')
    ax2.set_ylabel('Worst-Case Precharge $t_{pre90}$ (ns, ss 125 °C)')
    ax2.set_title('(b) Worst-Case Precharge vs. Density', pad=6)
    clean_ax(ax2)

    ax2.axhspan(16.7, 24.0, color=PALE_RED, alpha=0.55, zorder=0)
    ax2.axhline(16.7, color=CRIMSON, linestyle=':', lw=1.0, zorder=2)
    ax2.axhline(10.0, color=NAVY, linestyle=':', lw=1.0, zorder=2)
    ax2.text(0.03, 17.25, '30 MHz half-period (16.7 ns)', fontsize=6.2, color=CRIMSON, fontweight='bold')
    ax2.text(0.56, 10.35, '50 MHz half-period (10.0 ns)', fontsize=5.0, color=NAVY, ha='center', fontweight='bold')

    ax2.annotate('Dense R=1024 5V fails\n(21.6 ns > 16.7 ns)', xy=(0.9375, 21.6), xytext=(0.42, 20.5),
                 fontsize=6.2, fontweight='bold', color=CRIMSON, ha='center',
                 arrowprops=dict(arrowstyle='->', color=CRIMSON, lw=0.9))
    ax2.annotate('Encoding + QAT rescues\nR=1024 to 7.8 ns (50 MHz)', xy=(0.125, 7.80), xytext=(0.03, 12.6),
                 fontsize=5.9, fontweight='bold', color=NAVY,
                 bbox=dict(boxstyle='round,pad=0.20', facecolor='white', edgecolor=NAVY, lw=0.6, alpha=0.96),
                 arrowprops=dict(arrowstyle='->', color=NAVY, lw=0.85, connectionstyle='arc3,rad=0.10'),
                 zorder=6)

    handles = [
        plt.Line2D([], [], color=r_colors[r], marker=r_markers[r], ms=4.4, lw=1.2, label=f'R={r}')
        for r in r_vals
    ] + [
        plt.Line2D([], [], color='#1E293B', ls='-', marker='o', mfc='#1E293B', ms=4.1, lw=1.2, label='5.0V thick-ox (solid)'),
        plt.Line2D([], [], color='#1E293B', ls='--', marker='o', mfc='white', ms=4.1, lw=1.2, label='3.3V thin-ox (dashed)'),
    ]
    fig.legend(handles=handles, loc='upper center', ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 0.99), handlelength=1.7, columnspacing=0.95, handletextpad=0.45)

    return save_fig(fig, 'fig2_bsim3_scaling.pdf')


# ---------------------------------------------------------------------------
# Figure 3: 3-Domain QAT Pareto & Encoding Synergy Ablation
# ---------------------------------------------------------------------------
def make_fig3(data: dict) -> Path:
    qp = data['qat_pareto']
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.76))
    fig.subplots_adjust(wspace=0.38, top=0.77, bottom=0.17)

    specs = [
        ('chess', '(a) Chess (4.10 Mb)', 'Top-1 Move Accuracy (%)', (26.9, 30.35), (250, 5300)),
        ('language', '(b) Language (4.13 Mb)', 'Held-Out Bits per Byte (bpb)', (1.044, 1.096), (250, 5300)),
        ('driving', '(c) Driving (4.12 Mb)', 'Trajectory MAE (cm)', (46.8, 54.1), (0, 6650)),
    ]

    for ax, (dom, title, ylabel, ylim, xlim) in zip(axes, specs):
        info = qp[dom]
        pts = info['points']
        lb = info['lossless_lam0_baselines']
        sweet = info['sweet_spot_lambda']

        x_raw = [p['raw']['5p0']['e_arr_fj'] for p in pts]
        y_q = [p['quality']['value'] for p in pts]
        x_auto = [p['auto']['5p0']['e_arr_fj'] for p in pts]

        ax.plot(x_raw, y_q, color=CRIMSON, ls='--', lw=1.35, marker='o', ms=3.8,
                mfc='white', mew=1.0, zorder=3)
        ax.plot(x_auto, y_q, color=NAVY, ls='-', lw=1.55, marker='o', ms=4.1,
                mfc=TEAL, mec=NAVY, mew=0.8, zorder=4)

        y0 = y_q[0]
        ax.axhline(y0, color='#94A3B8', ls=':', lw=0.75, zorder=1)
        ax.plot(lb['raw']['5p0']['e_arr_fj'], y0, marker='s', ms=4.8, color=CRIMSON, mec='white', mew=0.5, zorder=5)
        ax.plot(lb['col_inv']['5p0']['e_arr_fj'], y0, marker='^', ms=5.0, color=ORANGE, mec='white', mew=0.5, zorder=5)
        ax.plot(lb['sym3_only']['5p0']['e_arr_fj'], y0, marker='D', ms=4.3, color=BLUE, mec='white', mew=0.5, zorder=5)
        ax.plot(lb['auto']['5p0']['e_arr_fj'], y0, marker='o', ms=4.6, color=TEAL, mec=NAVY, mew=0.7, zorder=5)

        sp = next(p for p in pts if abs(p['lambda_reg'] - sweet) < 1e-9)
        sx = sp['auto']['5p0']['e_arr_fj']
        sy = sp['quality']['value']
        sratio = sp['auto']['5p0']['energy_ratio_vs_lam0_raw']
        ax.plot(sx, sy, marker='*', ms=9.8, color=GOLD, mec=NAVY, mew=0.8, zorder=6)

        if dom == 'chess':
            ax.annotate(f'λ=0.75: {sratio:.2f}× lower\n29.62% (+0.67%)',
                        xy=(sx, sy), xytext=(1750, 29.88), fontsize=5.8, fontweight='bold', color=NAVY,
                        bbox=dict(boxstyle='round,pad=0.18', fc='white', ec=NAVY, lw=0.55, alpha=0.94),
                        arrowprops=dict(arrowstyle='->', color=NAVY, lw=0.8))
            ax.annotate('+69% worse\n(raw+QAT)', xy=(x_raw[-1], y_q[-1]), xytext=(3050, 27.60),
                        fontsize=5.6, fontweight='bold', color=CRIMSON, ha='center',
                        arrowprops=dict(arrowstyle='->', color=CRIMSON, lw=0.8))
            ax.text(lb['col_inv']['5p0']['e_arr_fj'] - 120, y0 - 0.34, '+col', fontsize=5.6, color=ORANGE, fontweight='bold', ha='center')
            ax.text(lb['raw']['5p0']['e_arr_fj'] + 200, y0 - 0.34, 'raw', fontsize=5.6, color=CRIMSON, fontweight='bold', ha='center')
            ax.text(0.04, 0.05, 'Better (up)', transform=ax.transAxes, fontsize=6.0, color=TEAL, fontweight='bold')
        elif dom == 'language':
            ax.annotate(f'λ=0.50: {sratio:.2f}× lower\n1.0550 bpb (-0.0006)',
                        xy=(sx, sy), xytext=(1600, 1.0468), fontsize=5.8, fontweight='bold', color=NAVY,
                        bbox=dict(boxstyle='round,pad=0.18', fc='white', ec=NAVY, lw=0.55, alpha=0.94),
                        arrowprops=dict(arrowstyle='->', color=NAVY, lw=0.8))
            ax.annotate('+81% worse\n(raw+QAT)', xy=(x_raw[-1], y_q[-1]), xytext=(2700, 1.0785),
                        fontsize=5.6, fontweight='bold', color=CRIMSON, ha='center',
                        arrowprops=dict(arrowstyle='->', color=CRIMSON, lw=0.8))
            ax.text(lb['col_inv']['5p0']['e_arr_fj'] - 260, y0 + 0.0040, '+col', fontsize=5.6, color=ORANGE, fontweight='bold', ha='center')
            ax.text(lb['raw']['5p0']['e_arr_fj'] + 260, y0 + 0.0036, 'raw', fontsize=5.6, color=CRIMSON, fontweight='bold', ha='center')
            ax.text(0.04, 0.90, 'Better (down)', transform=ax.transAxes, fontsize=6.0, color=TEAL, fontweight='bold')
        else:  # driving
            ax.annotate(f'λ=25: {sratio:.2f}× lower\n48.2 cm (-3.4 cm)',
                        xy=(sx, sy), xytext=(1050, 48.85), fontsize=5.5, fontweight='bold', color=NAVY,
                        bbox=dict(boxstyle='round,pad=0.18', fc='white', ec=NAVY, lw=0.55, alpha=0.94),
                        arrowprops=dict(arrowstyle='->', color=NAVY, lw=0.8, connectionstyle='arc3,rad=0.12'))
            ax.annotate('λ=150: 15.5×', xy=(x_auto[-1], y_q[-1]), xytext=(850, 53.45),
                        fontsize=5.4, fontweight='bold', color=TEAL,
                        arrowprops=dict(arrowstyle='->', color=TEAL, lw=0.8))
            ax.annotate('+71% worse\n(raw+QAT)', xy=(x_raw[-1], y_q[-1]), xytext=(4600, 52.35),
                        fontsize=5.35, fontweight='bold', color=CRIMSON, ha='center',
                        arrowprops=dict(arrowstyle='->', color=CRIMSON, lw=0.8))
            ax.text(lb['col_inv']['5p0']['e_arr_fj'] + 120, y0 + 0.30, '+col', fontsize=5.6, color=ORANGE, fontweight='bold')
            ax.text(lb['raw']['5p0']['e_arr_fj'] - 400, y0 + 0.35, 'raw', fontsize=5.6, color=CRIMSON, fontweight='bold')
            ax.text(0.96, 0.04, 'Better (down)', transform=ax.transAxes, fontsize=5.9, color=TEAL,
                    fontweight='bold', ha='right')

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel('5.0V Array Energy $E_{arr}$ (fJ/arr-bit)')
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=6)
        clean_ax(ax)

    handles = [
        plt.Line2D([], [], color=CRIMSON, ls='--', lw=1.35, marker='o', mfc='white', ms=3.9, label="Raw 2's-comp + QAT"),
        plt.Line2D([], [], color=NAVY, ls='-', lw=1.55, marker='o', mfc=TEAL, ms=4.1, label='sym3 + col_inv + QAT'),
        plt.Line2D([], [], color='none', marker='s', mfc=CRIMSON, mec='white', ms=5.0, label='λ=0 raw'),
        plt.Line2D([], [], color='none', marker='^', mfc=ORANGE, mec='white', ms=5.2, label='λ=0 +col_inv'),
        plt.Line2D([], [], color='none', marker='D', mfc=BLUE, mec='white', ms=4.6, label='λ=0 +sym3'),
        plt.Line2D([], [], color='none', marker='*', mfc=GOLD, mec=NAVY, ms=8.2, label='QAT sweet spot'),
    ]
    fig.legend(handles=handles, loc='upper center', ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 0.99), handlelength=1.45, columnspacing=0.85, handletextpad=0.35)

    return save_fig(fig, 'fig3_qat_pareto_ablation.pdf')


# ---------------------------------------------------------------------------
# Figure 4: Empirical ANT.1 CCDF & Open-PDK Memory Area Crossover
# ---------------------------------------------------------------------------
def make_fig4(data: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.70))
    fig.subplots_adjust(wspace=0.33, top=0.86, bottom=0.17)

    # --- Panel (a): Empirical ANT.1 CCDF ---
    dq = data['ant1_analysis']['dies']['driving_qat']
    cont = np.array(dq['matrix_row_ratios_sorted']['continuous_ant1'], dtype=float)
    seg = np.array(dq['matrix_row_ratios_sorted']['segmented_ant1'], dtype=float)
    n_nz = len(cont)
    ccdf_pct = (np.arange(n_nz, 0, -1) / n_nz) * 100.0

    ax1.step(cont, ccdf_pct, where='post', color=CRIMSON, lw=1.5, label='Continuous Poly2')
    ax1.step(seg, ccdf_pct, where='post', color=TEAL, lw=1.5, label='Segmented Poly2 (16-col)')
    ax1.plot([seg[-1], seg[-1]], [ccdf_pct[-1], 0.01], color=TEAL, lw=1.5)

    ax1.axvspan(200.0, 4500.0, color=PALE_RED, alpha=0.65, zorder=0)
    ax1.axvline(200.0, color=CRIMSON, ls='--', lw=1.0, zorder=3)
    ax1.text(220.0, 7.0, 'GF180 ANT.1\nlimit = 200', fontsize=6.2, fontweight='bold', color=CRIMSON)

    vio_n = dq['matrix_banks_summary']['cont_ant1_vio_rows']
    vio_pct = dq['matrix_banks_summary']['cont_ant1_vio_pct_of_nonzero']
    peak_c = dq['matrix_banks_summary']['peak_cont_ant1_ratio']
    peak_s = dq['matrix_banks_summary']['peak_seg_ant1_ratio']
    ax1.plot([200.0], [vio_pct], 'o', color=CRIMSON, ms=4.5, zorder=5)
    ax1.annotate(f'{vio_n} rows ({vio_pct:.2f}%)\nviolate ANT.1 > 200',
                 xy=(200.0, vio_pct), xytext=(44.0, 0.36),
                 fontsize=6.0, fontweight='bold', color=CRIMSON,
                 bbox=dict(boxstyle='round,pad=0.18', fc='white', ec=CRIMSON, lw=0.6, alpha=0.95),
                 arrowprops=dict(arrowstyle='->', color=CRIMSON, lw=0.85, connectionstyle='arc3,rad=0.18'))
    ax1.annotate(f'Peak: {peak_c:,.0f}\n(12.3× limit)', xy=(peak_c, ccdf_pct[-1]), xytext=(1650.0, 0.068),
                 fontsize=5.8, fontweight='bold', color='#7F1D1D', ha='right', va='center',
                 arrowprops=dict(arrowstyle='->', color='#7F1D1D', lw=0.8))
    ax1.annotate(f'Max {peak_s:.1f}\n(0 vio, 0 µm²)', xy=(peak_s, 1.5), xytext=(4.0, 0.14),
                 fontsize=6.0, fontweight='bold', color=TEAL,
                 bbox=dict(boxstyle='round,pad=0.18', fc='white', ec=TEAL, lw=0.6, alpha=0.95),
                 arrowprops=dict(arrowstyle='->', color=TEAL, lw=0.85, connectionstyle='arc3,rad=-0.15'))

    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_xlim(3.5, 4200)
    ax1.set_ylim(0.02, 140)
    ax1.set_yticks([0.1, 1, 10, 100])
    ax1.set_yticklabels(['0.1%', '1%', '10%', '100%'])
    ax1.set_xlabel('Wordline ANT.1 Sidewall-to-Gate Ratio')
    ax1.set_ylabel('Non-Empty Matrix Rows ≥ Ratio')
    ax1.set_title('(a) Driving QAT ANT.1 Tail (2,853 Rows)', pad=6)
    ax1.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#CBD5E1',
               framealpha=0.96, fontsize=6.0, handlelength=1.5)
    clean_ax(ax1)

    # --- Panel (b): Open-PDK gf180mcuD Memory-Hierarchy Area Crossover ---
    xover = data['fullchip_and_baselines']['rom_crossover_gf180']
    dense = sorted([r for r in xover if r['source'] == 'chess_dense'], key=lambda x: x['kb'])
    sparse = sorted([r for r in xover if r['source'] == 'driving_sparse'], key=lambda x: x['kb'])

    kb_all = np.array([r['kb'] for r in dense], dtype=float)
    sram_a = np.array([r['sram_mm2'] for r in dense], dtype=float)
    mrom5_a = np.array([r['mask_rom_5v_mm2'] for r in dense], dtype=float)
    mrom3_a = np.array([r['mask_rom_3v_mm2'] for r in dense], dtype=float)

    d_log = [(r['kb'], r['logic_rom_mm2']) for r in dense if r['logic_rom_mm2'] is not None]
    s_log = [(r['kb'], r['logic_rom_mm2']) for r in sparse if r['logic_rom_mm2'] is not None]

    ax2.axvspan(160, 7000, color='#F8FAFC', zorder=0)
    ax2.axvline(256, color='#94A3B8', ls=':', lw=0.9, zorder=1)
    ax2.text(285, 0.0018, 'ABC OOM / timeout\nwall (≥256 Kb)', fontsize=5.8,
             color=SLATE, fontweight='bold', va='bottom')

    ax2.axhline(12.92, color=NAVY, ls=':', lw=0.8, alpha=0.8, zorder=1)
    ax2.text(2200, 15.3, '1×1 die (12.92 mm²)', fontsize=4.8, color=NAVY, ha='center', va='bottom', fontweight='bold')

    ax2.plot(kb_all, sram_a, color=SLATE, ls='-.', marker='s', ms=3.7, lw=1.2, label='Foundry SRAM (5V)')
    ax2.plot([x[0] for x in d_log], [x[1] for x in d_log], color=ORANGE, ls='--', marker='^', ms=4.2, lw=1.35,
             label='Logic-ROM (dense chess)')
    ax2.plot([x[0] for x in s_log], [x[1] for x in s_log], color=GOLD, ls='--', marker='v', ms=4.2, lw=1.35,
             label='Logic-ROM (sparse QAT)')
    ax2.plot([64], [d_log[-1][1]], marker='o', ms=6.0, mfc='none', mec=CRIMSON, mew=0.9, zorder=5)
    ax2.plot(kb_all, mrom5_a, color=NAVY, ls='-', marker='o', ms=3.9, lw=1.5, label='1T Mask-ROM 5.0V')
    ax2.plot(kb_all, mrom3_a, color=TEAL, ls='-', marker='D', ms=3.7, lw=1.4, label='1T Mask-ROM 3.3V')

    ax2.axvline(16, color=ORANGE, ls=':', lw=0.75, alpha=0.65)
    ax2.text(20.0, 0.0014, '16 Kb\n(IHP 130nm)', fontsize=5.6, color=ORANGE, ha='left', va='bottom', fontweight='bold')
    ax2.axvline(4096, color=TEAL, ls=':', lw=0.75, alpha=0.75)
    ax2.text(3550, 0.040, '4.1 Mb\n(GF180\nchips)', fontsize=5.6, color=TEAL, ha='right', va='bottom', fontweight='bold')

    ax2.annotate('Dense crossover\n~48–64 Kb', xy=(56, 0.165), xytext=(2.8, 0.23),
                 fontsize=5.9, fontweight='bold', color=NAVY,
                 bbox=dict(boxstyle='round,pad=0.14', fc='white', ec='none', alpha=0.85),
                 arrowprops=dict(arrowstyle='->', color=NAVY, lw=0.8, connectionstyle='arc3,rad=-0.12'))

    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlim(0.75, 6500)
    ax2.set_ylim(0.001, 500)
    ax2.set_xticks([1, 4, 16, 64, 256, 1024, 4096])
    ax2.set_xticklabels(['1K', '4K', '16K', '64K', '256K', '1M', '4M'])
    ax2.set_xlabel('ROM Capacity (bits)')
    ax2.set_ylabel('Total Physical Area (mm$^2$)')
    ax2.set_title('(b) Open-PDK gf180mcuD Area Crossover', pad=6)
    ax2.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='#CBD5E1',
               framealpha=0.95, fontsize=5.6, handlelength=1.5, labelspacing=0.22)
    clean_ax(ax2)

    return save_fig(fig, 'fig4_ant1_and_crossover.pdf')


# ---------------------------------------------------------------------------
# Figure 5: Three Signed-Off 12.92 mm^2 GF180MCU Die Micrographs
# ---------------------------------------------------------------------------
def make_fig5(data: dict) -> Path:
    dies = data['fullchip_and_baselines']['signed_off_dies']
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.55))
    fig.subplots_adjust(wspace=0.10, top=0.91, bottom=0.14, left=0.01, right=0.99)

    items = [
        ('chess_icg', '(a) Chess (+ICG)'),
        ('driving_qat_icg', '(b) Driving QAT (+ICG)'),
        ('stories_icg', '(c) Language (+ICG)'),
    ]

    for idx, (ax, (key, title)) in enumerate(zip(axes, items)):
        d = dies[key]
        im = Image.open(ROOT / d['die_png'])
        arr = np.array(im)
        crop = arr[22:1376, 14:986]
        ch, cw = crop.shape[:2]
        ax.imshow(crop, interpolation='bilinear')
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor('#334155')
            sp.set_linewidth(0.75)

        ax.set_title(title, fontsize=8.4, fontweight='bold', color=NAVY, pad=4)

        e = d['energy']
        fmax_tt = 1000.0 / (1000.0 / 30.0 - d['setup_ws_ns']['nom_tt'])
        sub = (
            f'{d["rom_banks"]} ROM + {d["sram_macros"]} SRAM | {fmt_hu(d["gds_mib"], 1)} MiB GDSII | '
            f'{fmt_hu(fmax_tt, 1)} MHz tt\n'
            f'0 deep DRC | 0/9 hold | {fmt_hu(e["total_5v_uj"], 1)} / {fmt_hu(e["total_3v3_uj"], 1)} µJ (5V/3.3V)'
        )
        ax.set_xlabel(sub, fontsize=6.4, color='#1E293B', labelpad=4)

        # Exact 1.0 mm scale bar on Panel (a) (3.04 mm die across 953 px -> 313.5 px / mm)
        if idx == 0:
            bar_px = 313.5
            x1 = cw - 36
            x0 = x1 - bar_px
            y_bar = ch - 38
            ax.add_patch(Rectangle((x0 - 20, y_bar - 72), bar_px + 40, 92,
                                   facecolor='black', alpha=0.78, edgecolor='white', lw=0.7, zorder=5))
            ax.plot([x0, x1], [y_bar, y_bar], color='white', lw=2.3, zorder=6)
            ax.plot([x0, x0], [y_bar - 10, y_bar + 10], color='white', lw=1.3, zorder=6)
            ax.plot([x1, x1], [y_bar - 10, y_bar + 10], color='white', lw=1.3, zorder=6)
            ax.text((x0 + x1) / 2, y_bar - 40, '1.0 mm', color='white', fontsize=6.8,
                    fontweight='bold', ha='center', va='center', zorder=6)

        # Callout on Driving QAT highlighting transistor-deleted bands in rom_mat_b1 / b3
        if idx == 1:
            box_xy = (515, 735)
            ax.annotate(
                f'Transistor-deleted bands (b1, b3)\n(-{fmt_hu(d["rom_nmos_saved_pct"], 1)}% NMOS, {fmt_hu(d["gds_mib"], 1)} vs 643/647 MiB)',
                xy=(765, 165), xytext=box_xy,
                fontsize=5.8, fontweight='bold', color='#7F1D1D', ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor=CRIMSON, lw=0.95, alpha=0.95),
                arrowprops=dict(arrowstyle='->', color=CRIMSON, lw=1.35, connectionstyle='arc3,rad=0.22'),
                zorder=7,
            )
            ax.annotate('', xy=(755, 475), xytext=(590, 685),
                        arrowprops=dict(arrowstyle='->', color=CRIMSON, lw=1.35, connectionstyle='arc3,rad=0.12'),
                        zorder=7)

    return save_fig(fig, 'fig5_dies_visual.pdf')


# ---------------------------------------------------------------------------
# Figure 6: Full-Chip 5.0V Energy Breakdown & Cross-Platform Comparison
# ---------------------------------------------------------------------------
def make_fig6(data: dict) -> Path:
    fb = data['fullchip_and_baselines']
    dies = fb['signed_off_dies']
    ung = fb['driving_qat_ungated_baseline']['energy']
    plat = fb['platform_energy_baselines']['models']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.88), gridspec_kw={'width_ratios': [1.02, 1.20]})
    fig.subplots_adjust(wspace=0.28, top=0.76, bottom=0.19)

    # --- Panel (a): Stacked 5.0V Energy Breakdown @ 30 MHz ---
    labels_a = ['Driving QAT\n(no ICG)', 'Driving QAT\n(+ICG)', 'Chess\n(+ICG)', 'Language\n(+ICG)']
    entries_a = [
        ung,
        dies['driving_qat_icg']['energy'],
        dies['chess_icg']['energy'],
        dies['stories_icg']['energy'],
    ]
    top_v = np.array([e['top_logic_5v_uj'] for e in entries_a])
    per_v = np.array([e['bank_periph_5v_uj'] for e in entries_a])
    rom_v = np.array([e['rom_array_5v_uj'] for e in entries_a])
    srm_v = np.array([e['sram_5v_uj'] for e in entries_a])
    tot_v = top_v + per_v + rom_v + srm_v

    x = np.arange(len(labels_a))
    w = 0.54
    ax1.bar(x, top_v, w, color=NAVY, label='TopLogic + CTS')
    ax1.bar(x, per_v, w, bottom=top_v, color=ORANGE, label='ROM Bank Periph')
    ax1.bar(x, rom_v, w, bottom=top_v + per_v, color=TEAL, label='1T ROM Array')
    ax1.bar(x, srm_v, w, bottom=top_v + per_v + rom_v, color=LIGHT_SLATE, label='Foundry SRAM')

    for i, t in enumerate(tot_v):
        ax1.text(i, t + 6.5, fmt_hu(float(t), 1), ha='center', va='bottom',
                 fontsize=6.8, fontweight='bold', color=NAVY)

    ax1.annotate('ICG: 1.95×\nless periph', xy=(1.27, top_v[1] + per_v[1] * 0.55),
                 xytext=(1.75, 378), fontsize=5.9, fontweight='bold', color=ORANGE, ha='center',
                 bbox=dict(boxstyle='round,pad=0.18', fc='white', ec=ORANGE, lw=0.65, alpha=0.95),
                 arrowprops=dict(arrowstyle='->', color=ORANGE, lw=0.85, connectionstyle='arc3,rad=0.16'))
    rom_pct_dq = 100.0 * rom_v[1] / tot_v[1]
    ax1.annotate(f'ROM: {fmt_hu(float(rom_pct_dq), 1)}%',
                 xy=(1.27, top_v[1] + per_v[1] + rom_v[1] * 0.55),
                 xytext=(2.02, 312), fontsize=5.9, fontweight='bold', color=TEAL, ha='center',
                 bbox=dict(boxstyle='round,pad=0.14', fc='white', ec=TEAL, lw=0.6, alpha=0.95),
                 arrowprops=dict(arrowstyle='->', color=TEAL, lw=0.85, connectionstyle='arc3,rad=0.22'))

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a, fontsize=6.6)
    ax1.set_ylim(0, 440)
    ax1.set_ylabel('Energy per Step (µJ, 5.0V @ 30 MHz)')
    ax1.set_title('(a) Full-Chip 5.0V Energy Breakdown', pad=6)
    ax1.legend(loc='upper center', bbox_to_anchor=(0.48, 1.32), ncol=2, frameon=False,
               fontsize=6.0, columnspacing=0.9, handlelength=1.1, handletextpad=0.35)
    clean_ax(ax1, grid_axis='y')

    # --- Panel (b): Cross-Platform Log-Scale Energy per Step ---
    doms_b = ['Chess', 'Driving', 'Language']
    gpu1 = [
        plat['chess-gf180']['gpu_1stream_uj_per_step'],
        plat['driving-gf180-qat']['gpu_1stream_uj_per_step'],
        plat['mingru6-gf180']['gpu_1stream_uj_per_step'],
    ]
    cpu1 = [
        plat['chess-gf180']['cpu_1core_uj_per_step'],
        plat['driving-gf180-v4']['cpu_1core_uj_per_step'],
        plat['mingru6-gf180']['cpu_1core_uj_per_step'],
    ]
    asic5 = [
        dies['chess_icg']['energy']['total_5v_uj'],
        dies['driving_qat_icg']['energy']['total_5v_uj'],
        dies['stories_icg']['energy']['total_5v_uj'],
    ]
    asic3 = [
        dies['chess_icg']['energy']['total_3v3_uj'],
        dies['driving_qat_icg']['energy']['total_3v3_uj'],
        dies['stories_icg']['energy']['total_3v3_uj'],
    ]
    gpu1k = [
        plat['chess-gf180']['gpu_1024stream_uj_per_step'],
        plat['driving-gf180-qat']['gpu_1024stream_uj_per_step'],
        plat['mingru6-gf180']['gpu_1024stream_uj_per_step'],
    ]

    xb = np.arange(len(doms_b))
    bw = 0.155
    series = [
        (-2, gpu1, CRIMSON, None, '1-stream RTX 3090'),
        (-1, cpu1, ORANGE, None, '1-core i7-12700KF'),
        (0, asic5, NAVY, None, 'GF180 5.0V ASIC'),
        (1, asic3, TEAL, None, 'GF180 3.3V ASIC'),
        (2, gpu1k, LIGHT_SLATE, '///', '1,024-stream RTX 3090'),
    ]
    for off, vals, col, hatch, lbl in series:
        bars = ax2.bar(xb + off * bw, vals, bw * 0.92, color=col, edgecolor='#1E293B' if hatch else 'none',
                       linewidth=0.45 if hatch else 0.0, hatch=hatch, label=lbl, zorder=3)
        for bi, (bar, v) in enumerate(zip(bars, vals)):
            if v >= 1000:
                txt = f'{fmt_hu(v / 1000.0, 1)}k'
            else:
                txt = fmt_hu(v, 0)
            if off == -1 and bi == 1:
                txt += '*'
            ax2.text(bar.get_x() + bar.get_width() / 2, v * 1.14, txt,
                     ha='center', va='bottom', fontsize=5.6, color='#1E293B',
                     fontweight='bold' if off in (0, 1) else 'normal', rotation=90)

    ax2.set_yscale('log')
    ax2.set_ylim(20, 34000)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(doms_b, fontsize=7.5)
    ax2.set_ylabel('Energy per Step (µJ, log scale)')
    ax2.set_title('(b) Cross-Platform Energy per Step', pad=6)
    ax2.legend(loc='upper center', bbox_to_anchor=(0.48, 1.32), ncol=3, frameon=False,
               fontsize=5.9, columnspacing=0.75, handlelength=1.05, handletextpad=0.32)
    ax2.text(0.99, -0.20, '*Driving CPU measured on matched-topology driving-gf180-v4 (420.5 µJ)',
             transform=ax2.transAxes, fontsize=5.6, color=SLATE, ha='right', style='italic')
    clean_ax(ax2, grid_axis='y')

    return save_fig(fig, 'fig6_system_energy.pdf')


def main() -> None:
    apply_style()
    data = json.loads(DATA_PATH.read_text())
    outs = [
        make_fig1(data),
        make_fig2(data),
        make_fig3(data),
        make_fig4(data),
        make_fig5(data),
        make_fig6(data),
    ]
    for p in outs:
        print(f'Generated {p.relative_to(ROOT)} ({p.stat().st_size:,} bytes)')


if __name__ == '__main__':
    main()
