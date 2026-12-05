#!/usr/bin/env python3
"""Generate all 7 IEEE/JSSC-grade vector PDF figures for Permacast Paper 1 (v3).

Reads 100% canonical measured/extracted data from:
  - out/paper1_v3/master_paper1_data.json
  - out/paper1_v2/gds_crops/crop_*_polys.json
  - boards/*-die.png

Produces 7 deterministic vector PDFs in paper/figs/:
  1. fig1_circuit_layout.pdf
  2. fig2_arch_pipeline.pdf
  3. fig3_bsim3_and_safety.pdf
  4. fig4_qat_pareto_and_l1.pdf
  5. fig5_eda_ant1_crossover.pdf
  6. fig6_silicon_dies_and_crops.pdf
  7. fig7_system_energy.pdf
"""
from __future__ import annotations

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, ConnectionPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MASTER_PATH = ROOT / 'out/paper1_v3/master_paper1_data.json'
GDS_CROPS_DIR = ROOT / 'out/paper1_v2/gds_crops'
OUT_DIR = ROOT / 'paper/figs'

# Restrained Okabe-Ito / IEEE JSSC academic palette
NAVY = '#1B365D'
BLUE = '#0072B2'
TEAL = '#00796B'
ORANGE = '#D55E00'
CRIMSON = '#B2182B'
PURPLE = '#7A3E9D'
SLATE = '#4A5568'
GOLD = '#E69F00'
LIGHT_SLATE = '#94A3B8'
PALE_RED = '#FDECEC'
PALE_TEAL = '#E6F4F1'
PALE_BLUE = '#EEF4FA'
PALE_ORANGE = '#FEF3E7'
PALE_GRAY = '#F4F6F8'
GRID_C = '#E2E8F0'
INK = '#1E293B'

# Bottom-to-top physical EDA layer stack for GDSII vector rendering
GDS_LAYER_STYLE = [
    ('COMP',    dict(fc='#2E8B57', ec='#1B5E20', alpha=0.58, lw=0.35, z=1, label='COMP')),
    ('POLY2',   dict(fc='#C0392B', ec='#7B241C', alpha=0.68, lw=0.35, z=2, label='Poly2')),
    ('METAL1',  dict(fc='#2980B9', ec='#1A5276', alpha=0.38, lw=0.28, z=3, label='Metal1')),
    ('CONTACT', dict(fc='#111111', ec='#000000', alpha=0.95, lw=0.15, z=4, label='Contact')),
    ('METAL2',  dict(fc='#5D6D7E', ec='#2C3E50', alpha=0.28, lw=0.25, z=5, label='Metal2')),
    ('VIA1',    dict(fc='#154360', ec='#0B2538', alpha=0.85, lw=0.15, z=6, label='Via1')),
    ('METAL3',  dict(fc='#D68910', ec='#9A6300', alpha=0.34, lw=0.28, z=7, label='Metal3')),
    ('VIA2',    dict(fc='#6E2C00', ec='#4A1E00', alpha=0.92, lw=0.20, z=8, label='Via2')),
]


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
        'axes.titlesize': 8.2,
        'axes.titleweight': 'bold',
        'axes.labelsize': 7.6,
        'xtick.labelsize': 7.1,
        'ytick.labelsize': 7.1,
        'legend.fontsize': 6.8,
        'axes.linewidth': 0.65,
        'axes.edgecolor': '#334155',
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.minor.width': 0.45,
        'ytick.minor.width': 0.45,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'grid.color': GRID_C,
        'grid.linewidth': 0.50,
        'savefig.dpi': 300,
    })


def clean_ax(ax, grid_axis: str = 'both') -> None:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle=':', alpha=0.9, linewidth=0.55)


def save_fig(fig: plt.Figure, name: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    fig.savefig(path, format='pdf', pad_inches=0.02)
    plt.close(fig)
    return path


def draw_gds_polygons(ax, poly_json_path: Path, scale_um: float) -> dict:
    """Render extracted GDSII rectangles as crisp vector PatchCollections."""
    raw = json.loads(poly_json_path.read_text())
    meta = raw['meta']
    layers = raw['layers']
    w_um = meta['bbox_um']['width']
    h_um = meta['bbox_um']['height']

    ax.set_facecolor('#FFFFFF')
    ax.set_xlim(0, w_um)
    ax.set_ylim(0, h_um)
    ax.set_aspect('equal')

    for lname, st in GDS_LAYER_STYLE:
        rects = layers.get(lname, [])
        if not rects:
            continue
        patches = [Rectangle((x0, y0), x1 - x0, y1 - y0) for (x0, y0, x1, y1) in rects]
        pc = PatchCollection(
            patches,
            facecolor=st['fc'],
            edgecolor=st['ec'],
            alpha=st['alpha'],
            linewidth=st['lw'],
            zorder=st['z'],
            antialiased=True,
        )
        ax.add_collection(pc)

    for sp in ax.spines.values():
        sp.set_color('#334155')
        sp.set_linewidth(0.65)
    ax.tick_params(axis='both', which='major', labelsize=6.5, length=2.4, width=0.55,
                   colors='#334155', pad=1.8)

    sb_pad_x = 0.55
    sb_pad_y = 0.50
    sb_x1 = w_um - sb_pad_x
    sb_x0 = sb_x1 - scale_um
    sb_y = sb_pad_y
    box_pad_x = max(0.50, scale_um * 0.24)
    box_h = max(1.65, h_um * 0.125)
    box_x0 = sb_x0 - box_pad_x
    box_w = scale_um + 2 * box_pad_x
    # Clamp inside right edge cleanly
    if box_x0 + box_w > w_um - 0.18:
        shift = (box_x0 + box_w) - (w_um - 0.18)
        box_x0 -= shift
        sb_x0 -= shift
        sb_x1 -= shift
    ax.add_patch(FancyBboxPatch(
        (box_x0, sb_y - 0.16),
        box_w,
        box_h,
        boxstyle='round,pad=0.0,rounding_size=0.22',
        facecolor='white',
        edgecolor='#475569',
        linewidth=0.50,
        alpha=0.95,
        zorder=20,
    ))
    bar_y = sb_y + 0.22
    ax.plot([sb_x0, sb_x1], [bar_y, bar_y], color='#111111', lw=1.6,
            solid_capstyle='butt', zorder=21)
    ax.plot([sb_x0, sb_x0], [bar_y - 0.14, bar_y + 0.14], color='#111111', lw=0.9, zorder=21)
    ax.plot([sb_x1, sb_x1], [bar_y - 0.14, bar_y + 0.14], color='#111111', lw=0.9, zorder=21)
    ax.text((sb_x0 + sb_x1) / 2, bar_y + 0.24, f'{scale_um:g} µm', ha='center', va='bottom',
            fontsize=6.2, fontweight='bold', color='#111111', zorder=21)
    return meta


def gds_legend_handles() -> list:
    return [
        Rectangle((0, 0), 1, 1, facecolor=st['fc'], edgecolor=st['ec'],
                  alpha=min(1.0, st['alpha'] + 0.22), lw=0.55, label=st['label'])
        for _, st in GDS_LAYER_STYLE
    ]


# ---------------------------------------------------------------------------
# Circuit schematic helpers for Figure 1(a)
# ---------------------------------------------------------------------------
def draw_pmos(ax, x_chan: float, y_mid: float, h: float = 0.52, w: float = 0.34,
              color: str = NAVY, gate_side: str = 'left') -> dict:
    """Draw a standard IEEE PMOS symbol oriented vertically."""
    lw = 0.95
    y_top = y_mid + h / 2
    y_bot = y_mid - h / 2
    r_bub = 0.085
    if gate_side == 'left':
        x_gate = x_chan - 0.14
        x_sd = x_chan + w
        ax.plot([x_chan, x_chan], [y_bot - 0.04, y_top + 0.04], color=color, lw=lw + 0.22)
        ax.plot([x_gate, x_gate], [y_bot + 0.03, y_top - 0.03], color=color, lw=lw)
        ax.plot([x_chan, x_sd], [y_top, y_top], color=color, lw=lw)
        ax.plot([x_chan, x_sd], [y_bot, y_bot], color=color, lw=lw)
        ax.add_patch(Circle((x_gate - r_bub, y_mid), r_bub, facecolor='white',
                            edgecolor=color, lw=0.85, zorder=5))
        return dict(gate=(x_gate - 2 * r_bub, y_mid), top=(x_sd, y_top), bot=(x_sd, y_bot))
    else:
        x_gate = x_chan + 0.14
        x_sd = x_chan - w
        ax.plot([x_chan, x_chan], [y_bot - 0.04, y_top + 0.04], color=color, lw=lw + 0.22)
        ax.plot([x_gate, x_gate], [y_bot + 0.03, y_top - 0.03], color=color, lw=lw)
        ax.plot([x_chan, x_sd], [y_top, y_top], color=color, lw=lw)
        ax.plot([x_chan, x_sd], [y_bot, y_bot], color=color, lw=lw)
        ax.add_patch(Circle((x_gate + r_bub, y_mid), r_bub, facecolor='white',
                            edgecolor=color, lw=0.85, zorder=5))
        return dict(gate=(x_gate + 2 * r_bub, y_mid), top=(x_sd, y_top), bot=(x_sd, y_bot))


def draw_gnd(ax, x: float, y: float, color: str = CRIMSON) -> None:
    """Draw a crisp 3-bar VSS ground symbol hanging from (x, y)."""
    ax.plot([x, x], [y, y - 0.13], color=color, lw=0.88)
    ax.plot([x - 0.19, x + 0.19], [y - 0.13, y - 0.13], color=color, lw=0.92)
    ax.plot([x - 0.12, x + 0.12], [y - 0.22, y - 0.22], color=color, lw=0.82)
    ax.plot([x - 0.05, x + 0.05], [y - 0.31, y - 0.31], color=color, lw=0.72)


# ---------------------------------------------------------------------------
# Figure 1: 1T NOR Bitline Schematic + Physical GDSII Segmented-Poly2 Layout
# ---------------------------------------------------------------------------
def make_fig1() -> Path:
    fig = plt.figure(figsize=(7.16, 2.72))

    fig.text(0.242, 0.975, '(a) 1T NOR Bitcell Circuit & sym3 Codebook',
             fontsize=7.6, fontweight='bold', color=NAVY, ha='center', va='top')
    fig.text(0.755, 0.975, '(b) Extracted GF180MCU Segmented-Poly2 Layout',
             fontsize=7.6, fontweight='bold', color=NAVY, ha='center', va='top')

    # --- Panel (a): Left ~48% width ---
    ax_a = fig.add_axes([0.008, 0.015, 0.478, 0.905])
    ax_a.set_xlim(0, 10.6)
    ax_a.set_ylim(0, 10.2)
    ax_a.axis('off')

    x_bl = 3.56
    x_chan = 2.92

    # VDD rail + 4x PMOS precharge
    ax_a.plot([3.06, 4.06], [9.52, 9.52], color=NAVY, lw=1.55)
    ax_a.text(3.56, 9.64, 'VDD', fontsize=6.1, fontweight='bold', color=NAVY, ha='center', va='bottom')
    pm = draw_pmos(ax_a, x_bl - 0.34, 8.88, h=0.52, w=0.34, color=NAVY, gate_side='left')
    ax_a.plot([x_bl, x_bl], [pm['top'][1], 9.52], color=NAVY, lw=1.0)
    ax_a.plot([2.58, pm['gate'][0]], [pm['gate'][1], pm['gate'][1]], color=NAVY, lw=0.95)
    ax_a.text(0.06, 9.20, 'PRE_B = NOR(clk, cen_q)', fontsize=4.85, fontweight='bold', color=NAVY,
              ha='left', va='center')
    ax_a.text(0.06, 8.54, 'clk=1 pre | clk=0 eval', fontsize=4.8, color=SLATE,
              ha='left', va='center')
    ax_a.text(3.78, 9.12, '4× PMOS\nprecharge', fontsize=5.35, fontweight='bold', color=NAVY,
              ha='left', va='center', linespacing=1.10)

    # Optional weak PMOS keeper in clean dashed box on upper-right of BL (generous right padding)
    kx0, ky0, kw, kh = 5.65, 7.56, 4.86, 2.18
    ax_a.add_patch(FancyBboxPatch((kx0, ky0), kw, kh, boxstyle='round,pad=0.04,rounding_size=0.14',
                                  facecolor='#F7FBFA', edgecolor=TEAL, ls='--', lw=0.8, zorder=1))
    ax_a.text(kx0 + 0.14, ky0 + kh - 0.12, 'Optional weak keeper (sparse QAT)',
              fontsize=5.05, fontweight='bold', color=TEAL, ha='left', va='top')
    # Keeper VDD + PMOS + feedback line from BL
    x_kp = 6.18
    ax_a.plot([x_kp - 0.22, x_kp + 0.22], [9.14, 9.14], color=TEAL, lw=1.15)
    kp = draw_pmos(ax_a, x_kp + 0.32, 8.58, h=0.44, w=0.32, color=TEAL, gate_side='right')
    ax_a.plot([x_kp, x_kp], [kp['top'][1], 9.14], color=TEAL, lw=0.85)
    ax_a.plot([x_bl, x_kp, x_kp], [8.10, 8.10, kp['bot'][1]], color=TEAL, lw=0.85, ls='--')
    ax_a.plot([x_bl], [8.10], 'o', color=TEAL, ms=2.2, zorder=6)
    # Tiny feedback inverter symbol to keeper gate
    ax_a.plot([kp['gate'][0], 7.18, 7.18], [kp['gate'][1], kp['gate'][1], 8.10], color=TEAL, lw=0.75, ls='--')
    ax_a.plot([x_kp, 7.18], [8.10, 8.10], color=TEAL, lw=0.75, ls='--')
    inv_tri = Polygon([[7.00, 8.18], [7.36, 8.18], [7.18, 8.46]], closed=True,
                      facecolor='white', edgecolor=TEAL, lw=0.75, zorder=5)
    ax_a.add_patch(inv_tri)
    ax_a.add_patch(Circle((7.18, 8.52), 0.052, facecolor='white', edgecolor=TEAL, lw=0.75, zorder=6))
    ax_a.text(7.48, 8.60, '0.36×0.50 µm (fs_max)\nPMOS keeper\n(crosstalk recov.)',
              fontsize=4.75, color=TEAL, ha='left', va='center', linespacing=1.18)

    # Vertical Metal2 Bitline BL
    y_bl_top = pm['bot'][1]
    y_bl_bot = 3.72
    ax_a.plot([x_bl, x_bl], [5.18, y_bl_top], color=NAVY, lw=1.45, zorder=3)
    ax_a.plot([x_bl, x_bl], [y_bl_bot, 4.66], color=NAVY, lw=1.45, zorder=3)
    for yd in (5.05, 4.92, 4.79):
        ax_a.plot([x_bl], [yd], 'o', color=NAVY, ms=1.35, zorder=4)
    ax_a.text(x_bl + 0.16, 8.44, 'BL (M2)', fontsize=5.6, fontweight='bold', color=NAVY,
              ha='left', va='center')

    def draw_pulldown_cell(y_mid: float, wl_name: str, bit_lbl: str, present: bool, note: str) -> None:
        h = 0.48
        y_t = y_mid + h / 2
        y_b = y_mid - h / 2
        x_g = x_chan - 0.14
        ax_a.text(0.05, y_mid + 0.05, wl_name, fontsize=5.9, fontweight='bold', color=ORANGE,
                  ha='left', va='bottom')
        ax_a.text(0.05, y_mid - 0.07, bit_lbl, fontsize=5.4,
                  color=CRIMSON if present else TEAL, ha='left', va='top')
        if present:
            ax_a.plot([1.25, x_g], [y_mid, y_mid], color=ORANGE, lw=1.0)
            ax_a.plot([x_g, x_g], [y_b + 0.03, y_t - 0.03], color=CRIMSON, lw=1.0)
            ax_a.plot([x_chan, x_chan], [y_b - 0.04, y_t + 0.04], color=CRIMSON, lw=1.2)
            ax_a.plot([x_chan, x_bl], [y_t, y_t], color=CRIMSON, lw=1.0)
            ax_a.plot([x_bl], [y_t], 'o', color=NAVY, ms=2.5, zorder=5)
            x_src = x_chan + 0.28
            ax_a.plot([x_chan, x_src], [y_b, y_b], color=CRIMSON, lw=1.0)
            draw_gnd(ax_a, x_src, y_b, color=CRIMSON)
            if note:
                ax_a.text(x_bl + 0.20, y_mid, note, fontsize=5.8, color=CRIMSON,
                          ha='left', va='center')
        else:
            # Cleanly terminate dashed WL wire before dashed open box (zero overlap)
            box_x0 = x_g - 0.12
            box_w = 0.78
            ax_a.plot([1.25, box_x0 - 0.06], [y_mid, y_mid], color=ORANGE, lw=0.95, ls='--')
            ax_a.add_patch(Rectangle((box_x0, y_b - 0.10), box_w, h + 0.20,
                                     facecolor=PALE_TEAL, edgecolor=TEAL,
                                     ls='--', lw=0.75, zorder=2))
            ax_a.text(box_x0 + box_w / 2, y_mid, 'open', fontsize=5.3, color=TEAL,
                      ha='center', va='center', style='italic', fontweight='bold', zorder=4)
            if note:
                ax_a.text(x_bl + 0.20, y_mid, note, fontsize=5.8, color=TEAL,
                          ha='left', va='center', fontweight='bold')

    draw_pulldown_cell(7.05, 'WL[0]', 'bit = 0', True, '+$C_d$, pulls BL low')
    draw_pulldown_cell(5.84, 'WL[1]', 'bit = 1', False, 'NMOS omitted (0 $C_d$, 0 discharge)')
    draw_pulldown_cell(4.14, 'WL[R-1]', 'bit = 0', True, 'NMOS pull-down to VSS')

    # Bottom readout chain: BL -> inv_2 -> col_inv XOR (pre-FF) -> D-FF -> sym3 LUT (post-FF) -> w
    y_ro = 3.16
    ax_a.plot([x_bl, x_bl, 3.88], [y_bl_bot, y_ro, y_ro], color=NAVY, lw=1.10)
    tri = Polygon([[3.88, y_ro + 0.26], [3.88, y_ro - 0.26], [4.32, y_ro]],
                  closed=True, facecolor='#F8FAFC', edgecolor=NAVY, lw=0.9, zorder=4)
    ax_a.add_patch(tri)
    ax_a.add_patch(Circle((4.39, y_ro), 0.06, facecolor='white', edgecolor=NAVY, lw=0.85, zorder=5))
    ax_a.text(4.12, y_ro - 0.34, 'inv_2', fontsize=5.0, color=SLATE, ha='center', va='top')
    ax_a.plot([4.45, 4.68], [y_ro, y_ro], color=NAVY, lw=0.95)

    xor_x, xor_w, xor_h = 4.68, 1.56, 0.64
    ax_a.add_patch(Rectangle((xor_x, y_ro - xor_h / 2), xor_w, xor_h,
                             facecolor=PALE_BLUE, edgecolor=BLUE, lw=0.85, zorder=4))
    ax_a.text(xor_x + xor_w / 2, y_ro, 'col_inv\nXOR', fontsize=4.9, fontweight='bold',
              color=NAVY, ha='center', va='center', linespacing=1.05, zorder=5)
    ax_a.plot([xor_x + xor_w, 6.50], [y_ro, y_ro], color=NAVY, lw=0.95)

    dff_x, dff_w, dff_h = 6.50, 0.90, 0.64
    ax_a.add_patch(Rectangle((dff_x, y_ro - dff_h / 2), dff_w, dff_h,
                             facecolor='#F8FAFC', edgecolor=NAVY, lw=0.9, zorder=4))
    ax_a.text(dff_x + dff_w / 2, y_ro + 0.04, 'D-FF', fontsize=5.5, fontweight='bold',
              color=NAVY, ha='center', va='center', zorder=5)
    ax_a.add_patch(Polygon([[dff_x + 0.36, y_ro - dff_h / 2],
                            [dff_x + 0.54, y_ro - dff_h / 2],
                            [dff_x + 0.45, y_ro - dff_h / 2 + 0.13]],
                           closed=True, facecolor='white', edgecolor=NAVY, lw=0.65, zorder=5))
    ax_a.plot([dff_x + dff_w, 7.66], [y_ro, y_ro], color=NAVY, lw=0.95)

    lut_x, lut_w, lut_h = 7.66, 1.92, 0.64
    ax_a.add_patch(Rectangle((lut_x, y_ro - lut_h / 2), lut_w, lut_h,
                             facecolor=PALE_TEAL, edgecolor=TEAL, lw=0.9, zorder=4))
    ax_a.text(lut_x + lut_w / 2, y_ro, 'sym3 LUT', fontsize=5.35, fontweight='bold',
              color=TEAL, ha='center', va='center', zorder=5)
    ax_a.annotate('', xy=(10.12, y_ro), xytext=(lut_x + lut_w, y_ro),
                  arrowprops=dict(arrowstyle='->', color=NAVY, lw=1.0))
    ax_a.text(10.22, y_ro, 'w', fontsize=6.7, fontweight='bold', style='italic',
              color=NAVY, ha='left', va='center')

    # Compact minimalist 4-row sym3 codebook table (booktabs style)
    y_hdr = 2.18
    ax_a.plot([0.08, 10.48], [y_hdr + 0.22, y_hdr + 0.22], color=NAVY, lw=0.95)
    ax_a.plot([0.08, 10.48], [y_hdr - 0.22, y_hdr - 0.22], color='#94A3B8', lw=0.65)
    ax_a.plot([0.08, 10.48], [0.14, 0.14], color=NAVY, lw=0.95)

    cols_x = [0.18, 3.90, 7.45, 10.38]
    ax_a.text(cols_x[0], y_hdr, 'Weight w', fontsize=5.7, fontweight='bold', color=NAVY, va='center')
    ax_a.text(cols_x[1], y_hdr, "Raw 2's-comp", fontsize=5.7, fontweight='bold', color=CRIMSON, ha='center', va='center')
    ax_a.text(cols_x[2], y_hdr, 'sym3 code', fontsize=5.7, fontweight='bold', color=TEAL, ha='center', va='center')
    ax_a.text(cols_x[3], y_hdr, 'NMOS', fontsize=5.7, fontweight='bold', color=NAVY, ha='right', va='center')

    table_rows = [
        ('w = 0',  '000 (3T)',    '111',         '0T', TEAL,    True),
        ('±1, -2', '001,111,110', '101,110,011', '1T', NAVY,    False),
        ('+2, ±3', '010,011,101', '001,010,100', '2T', SLATE,   False),
        ('w = -4', '100 (2T)',    '000',         '3T', CRIMSON, False),
    ]
    ys_t = [1.70, 1.26, 0.82, 0.38]
    for (w_s, raw_s, s3_s, nt_s, col, hi), yt in zip(table_rows, ys_t):
        if hi:
            ax_a.add_patch(Rectangle((0.08, yt - 0.20), 10.40, 0.41,
                                     facecolor=PALE_TEAL, edgecolor='none', zorder=0))
        fw = 'bold' if hi else 'normal'
        ax_a.text(cols_x[0], yt, w_s, fontsize=5.7, fontweight=fw, color=col, va='center')
        ax_a.text(cols_x[1], yt, raw_s, fontsize=5.5, fontweight=fw,
                  color=CRIMSON if hi else SLATE, ha='center', va='center')
        ax_a.text(cols_x[2], yt, s3_s, fontsize=5.5, fontweight=fw, color=col, ha='center', va='center')
        ax_a.text(cols_x[3], yt, nt_s, fontsize=5.8, fontweight='bold', color=col, ha='right', va='center')

    # --- Panel (b): Physical GDSII 16-Column Segmented Poly2 Layout ---
    ax_b = fig.add_axes([0.535, 0.175, 0.452, 0.635])
    meta = draw_gds_polygons(ax_b, GDS_CROPS_DIR / 'crop_poly2_seg_polys.json', scale_um=5.0)
    w_um = meta['bbox_um']['width']
    h_um = meta['bbox_um']['height']
    tap_l = meta['landmarks']['tap_x_local_um'][0]
    tap_r = meta['landmarks']['tap_x_local_um'][1]
    st_l = meta['landmarks']['stitch_x_local_um'][0]

    ax_b.set_xlabel('X (µm)', fontsize=6.8, labelpad=1.2, color=INK)
    ax_b.set_ylabel('Y (µm)', fontsize=6.8, labelpad=1.4, color=INK)
    ax_b.axvline(tap_r, color='#334155', ls='--', lw=0.85, alpha=0.85, zorder=15)

    ax_b.text(tap_r / 2, h_um + 0.28,
              f"Block {meta['left_block_idx']}: {meta['left_block_nmos']} NMOS\n8/9 active Poly2 16-col seg.",
              ha='center', va='bottom', fontsize=5.7, fontweight='bold', color='#7B241C',
              linespacing=1.12, clip_on=False)
    ax_b.text((tap_r + w_um) / 2, h_um + 0.28,
              f"Block {meta['right_block_idx']}: {meta['right_block_nmos']} NMOS\n6/9 all-1 omitted (ANT.1 ≤ 23.74)",
              ha='center', va='bottom', fontsize=5.7, fontweight='bold', color=TEAL,
              linespacing=1.12, clip_on=False)

    # Clear physical callouts positioned on open regions
    ax_b.annotate('M3 WL strap\n+ stitch',
                  xy=(st_l - 0.05, 12.28), xytext=(11.1, 13.72),
                  ha='center', va='center', fontsize=5.3, fontweight='bold', color='#6E2C00',
                  linespacing=1.08,
                  bbox=dict(boxstyle='square,pad=0.10', fc='white', ec='none', alpha=0.90),
                  arrowprops=dict(arrowstyle='->', color='#6E2C00', lw=0.85, shrinkA=1, shrinkB=2),
                  zorder=22)

    ax_b.annotate('P-tap',
                  xy=(tap_r, 5.2), xytext=(tap_r + 2.2, 4.15),
                  ha='left', va='center', fontsize=5.3, fontweight='bold', color='#1B5E20',
                  bbox=dict(boxstyle='square,pad=0.10', fc='white', ec='none', alpha=0.90),
                  arrowprops=dict(arrowstyle='->', color='#1B5E20', lw=0.80, shrinkA=1, shrinkB=2),
                  zorder=22)

    ax_b.annotate('NCOMP drain',
                  xy=(4.8, 10.48), xytext=(4.5, 13.65),
                  ha='center', va='center', fontsize=5.3, fontweight='bold', color='#1B5E20',
                  bbox=dict(boxstyle='square,pad=0.10', fc='white', ec='none', alpha=0.90),
                  arrowprops=dict(arrowstyle='->', color='#1B5E20', lw=0.80, shrinkA=1, shrinkB=2),
                  zorder=22)

    ax_b.annotate('M2 BL',
                  xy=(18.4, 12.8), xytext=(21.6, 13.70),
                  ha='center', va='center', fontsize=5.4, fontweight='bold', color='#2C3E50',
                  bbox=dict(boxstyle='square,pad=0.10', fc='white', ec='none', alpha=0.90),
                  arrowprops=dict(arrowstyle='->', color='#2C3E50', lw=0.80, shrinkA=1, shrinkB=2),
                  zorder=22)

    ax_b.annotate('Poly2 & stitch\nomitted (all-1)',
                  xy=(22.5, 8.88), xytext=(22.4, 6.75),
                  ha='center', va='center', fontsize=5.5, fontweight='bold', color=TEAL,
                  linespacing=1.10,
                  bbox=dict(boxstyle='square,pad=0.10', fc='white', ec='none', alpha=0.92),
                  arrowprops=dict(arrowstyle='->', color=TEAL, lw=0.85, shrinkA=1, shrinkB=2),
                  zorder=22)

    fig.legend(
        handles=gds_legend_handles(),
        loc='lower center',
        bbox_to_anchor=(0.752, 0.008),
        ncol=8,
        frameon=False,
        fontsize=5.45,
        handlelength=0.85,
        handleheight=0.65,
        columnspacing=0.52,
        handletextpad=0.22,
    )

    return save_fig(fig, 'fig1_circuit_layout.pdf')


# ---------------------------------------------------------------------------
# Figure 2: Chip Microarchitecture & Hardened Zero-DRV ROM Bank Pipeline
# ---------------------------------------------------------------------------
def make_fig2(data: dict) -> Path:
    fig = plt.figure(figsize=(7.16, 2.48))
    ax = fig.add_axes([0.005, 0.01, 0.99, 0.98])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34.5)
    ax.axis('off')

    def draw_box(x, y, w, h, title, sub='', fc='white', ec=NAVY, title_c=NAVY,
                 sub_c=SLATE, lw=0.95, title_fs=6.2, sub_fs=5.1, radius=0.55, z=3,
                 title_y=None, sub_y=None):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f'round,pad=0.0,rounding_size={radius}',
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
        ))
        if sub:
            ty = title_y if title_y is not None else (0.71 if '\n' in title else 0.66)
            sy = sub_y if sub_y is not None else (0.26 if '\n' in title else 0.29)
            ax.text(x + w / 2, y + h * ty, title, ha='center', va='center',
                    fontsize=title_fs, fontweight='bold', color=title_c, linespacing=1.08, zorder=z + 1)
            ax.text(x + w / 2, y + h * sy, sub, ha='center', va='center',
                    fontsize=sub_fs, color=sub_c, linespacing=1.14, zorder=z + 1)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha='center', va='center',
                    fontsize=title_fs, fontweight='bold', color=title_c, linespacing=1.15, zorder=z + 1)

    def arrow(p0, p1, color=NAVY, lw=0.95, style='->', ls='-', z=5):
        ax.annotate('', xy=p1, xytext=p0,
                    arrowprops=dict(arrowstyle=style, color=color, lw=lw, ls=ls,
                                    shrinkA=0, shrinkB=0, mutation_scale=8.5),
                    zorder=z)

    # --- Outer zone (a): Full Chip Microarchitecture (left ~46%) ---
    ax.add_patch(FancyBboxPatch((0.6, 0.9), 45.4, 32.8,
                                boxstyle='round,pad=0.0,rounding_size=0.8',
                                facecolor='#F8FAFC', edgecolor='#94A3B8', lw=0.85, zorder=0))
    ax.text(23.3, 32.45, '(a) 12.92 mm² GF180MCU Integer Accelerator',
            ha='center', va='center', fontsize=6.6, fontweight='bold', color=NAVY)

    # Left column: UART + Control FSM
    draw_box(2.0, 21.8, 11.4, 7.2, 'UART I/O', '115.2 kbaud\nstream in/out',
             fc='white', ec=SLATE, title_c=INK, sub_c=SLATE)
    draw_box(2.0, 11.0, 11.4, 7.8, 'Control FSM', 'Deterministic\nschedule\n(25k-34k cyc)',
             fc=PALE_BLUE, ec=NAVY, title_c=NAVY, sub_c=SLATE, title_y=0.74, sub_y=0.33)

    # Center column: 64x1 Int MAC Vector Core + Fused Argmax
    draw_box(16.4, 16.0, 13.4, 13.0, '64×1 Int MAC\nVector Core',
             '3b wt / exact-int\ndatapath; sparse\nzero-toggle drop',
             fc='#EBF3FA', ec=BLUE, title_c=NAVY, sub_c=INK, lw=1.1, title_fs=6.3, title_y=0.73, sub_y=0.31)
    draw_box(16.4, 6.8, 13.4, 6.6, 'Fused Argmax\n& Post-Proc', 'Fixed-latency\noutput stage',
             fc='white', ec=NAVY, title_c=NAVY, sub_c=SLATE, title_fs=5.9, sub_fs=4.9, title_y=0.70, sub_y=0.25)

    # Right column inside (a): Foundry SRAMs + Hardened Mask-ROM Banks
    draw_box(32.4, 19.8, 12.2, 9.2, 'Foundry SRAMs', '7–13× 256×8/512×8\n(14–48 Kb total)\nactivations/state',
             fc='#FFFBF0', ec=GOLD, title_c='#8A5A00', sub_c=SLATE, lw=1.05, title_y=0.75, sub_y=0.35)

    # Stacked shadow cards for 8-10 ROM Banks
    for off in (0.9, 0.45):
        ax.add_patch(FancyBboxPatch((32.4 + off, 4.6 + off), 12.2, 11.4,
                                    boxstyle='round,pad=0.0,rounding_size=0.55',
                                    facecolor='#E2F1EE', edgecolor=TEAL, lw=0.7, zorder=1))
    draw_box(32.4, 4.6, 12.2, 11.4, '8–10× Hardened\nMask-ROM Banks',
             'rom_mat_b*\n4.1–4.3 Mb total\n192b/cyc | ICG',
             fc=PALE_TEAL, ec=TEAL, title_c=TEAL, sub_c=INK, lw=1.35, title_fs=6.0, sub_fs=4.95,
             title_y=0.74, sub_y=0.30, z=3)

    # Clean orthogonal routing inside (a)
    arrow((7.7, 21.8), (7.7, 18.8), color=SLATE, style='<->')
    arrow((13.4, 17.6), (16.4, 17.6), color=NAVY)
    ax.text(14.9, 18.6, 'ctrl', fontsize=4.8, color=SLATE, ha='center',
            bbox=dict(boxstyle='square,pad=0.06', fc='#F8FAFC', ec='none', alpha=0.92), zorder=6)
    # FSM -> ROM addr/cen (single clean vertical entry into ROM Banks)
    ax.plot([7.7, 7.7, 38.5], [11.0, 2.5, 2.5], color=NAVY, lw=0.9, zorder=4)
    arrow((38.5, 2.5), (38.5, 4.6), color=NAVY)
    ax.text(23.0, 3.15, 'bank addr, cen, clk_en', fontsize=5.0, color=NAVY, ha='center', fontweight='bold')
    # MAC <-> SRAM
    arrow((29.8, 24.4), (32.4, 24.4), color='#8A5A00', style='<->')
    # ROM -> MAC (192b weights)
    ax.plot([32.4, 31.1, 31.1], [10.4, 10.4, 19.0], color=TEAL, lw=1.15, zorder=4)
    arrow((31.1, 19.0), (29.8, 19.0), color=TEAL, lw=1.15)
    ax.text(30.9, 14.4, '192b', fontsize=5.0, fontweight='bold', color=TEAL, ha='right', rotation=90)
    # MAC -> Fused Argmax -> UART/FSM
    arrow((23.1, 16.0), (23.1, 13.4), color=NAVY)
    ax.plot([16.4, 14.8, 14.8], [10.1, 10.1, 25.4], color=SLATE, lw=0.85, ls='--', zorder=4)
    arrow((14.8, 25.4), (13.4, 25.4), color=SLATE, lw=0.85)

    # --- Outer zone (b): Zoomed Hardened Zero-DRV ROM Bank (right ~51%) ---
    ax.add_patch(FancyBboxPatch((48.4, 0.9), 51.0, 32.8,
                                boxstyle='round,pad=0.0,rounding_size=0.8',
                                facecolor='#F5FBF9', edgecolor=TEAL, lw=1.1, zorder=0))
    ax.text(73.9, 32.45, '(b) Hardened Zero-DRV ROM Bank (rom_mat_b*, 512×1536)',
            ha='center', va='center', fontsize=6.5, fontweight='bold', color=TEAL)

    # Zoom connector from (a) ROM bank to (b)
    arrow((44.9, 11.2), (48.4, 17.2), color=TEAL, lw=1.25, ls='--')

    # Top-left: Dual ICG + CTS
    draw_box(49.8, 24.0, 16.4, 6.7, 'Dual icgtp_4 ICG\n+ clkbuf_4/8/12 CTS',
             'Active-bank clock gating\n0 hold vio (9 corners)',
             fc=PALE_BLUE, ec=NAVY, title_c=NAVY, sub_c=SLATE, title_fs=5.55, sub_fs=4.75,
             title_y=0.71, sub_y=0.25)

    # Top-right: 24-segment PRE_B balanced tree
    draw_box(69.2, 24.0, 29.0, 6.7, '24-Seg PRE_B[0..23] Balanced Tree',
             'nor2_4 → 4× clkbuf_8 → 24× clkbuf_12 (64 cols/seg)\nPRE_B slew 4.66 → 0.40 ns (11.6×) | cap 0.135 pF',
             fc=PALE_ORANGE, ec=ORANGE, title_c='#9A3D00', sub_c=INK, title_fs=5.8, sub_fs=4.72,
             title_y=0.74, sub_y=0.31)

    # Middle-left: Row Decoder
    draw_box(49.8, 12.2, 16.4, 9.3, '512-Row Decoder',
             'buf_4 fanout ≤ 8 tree\n512× nand2_2 + inv_8\nWL slew 1.44 ns\n(<7.0 ns .lib limit)',
             fc='white', ec=ORANGE, title_c='#9A3D00', sub_c=SLATE, title_fs=5.8, sub_fs=4.8,
             title_y=0.80, sub_y=0.37)

    # Middle-right: Segmented-Poly2 1T NOR Array
    draw_box(69.2, 12.2, 29.0, 9.3, 'Segmented-Poly2 1T NOR Array (u_array)',
             '16-col Poly2 segments + M3 WL straps (ANT.1 ≤ 23.74)\nSparse-row 0.46×0.46 µm N+ antenna diodes (0 ANT.16)\nOmitted NMOS for bit=1 | 0 deep DRC',
             fc='#FFFFFF', ec=TEAL, title_c=TEAL, sub_c=INK, lw=1.25, title_fs=5.85, sub_fs=4.62,
             title_y=0.78, sub_y=0.35)

    # Bottom readout pipeline (pre-FF col_inv XOR + Col Mux -> Capture FFs -> Post-FF sym3 LUT)
    draw_box(49.8, 4.3, 18.6, 5.4, '8:1 Col Mux + Static col_inv XOR', '1536 → 192b | bl ^ ci_val',
             fc='white', ec=NAVY, title_c=NAVY, sub_c=SLATE, title_fs=4.85, sub_fs=4.70, title_y=0.70, sub_y=0.28)
    draw_box(70.4, 4.3, 12.2, 5.4, 'BL Capture FFs', '192× dffq_1\nreg-to-reg clean',
             fc=PALE_BLUE, ec=NAVY, title_c=NAVY, sub_c=SLATE, title_fs=5.55, sub_fs=4.72, title_y=0.72, sub_y=0.30)
    draw_box(84.6, 4.3, 13.6, 5.4, 'Post-FF sym3 LUT', 'q_raw → q[191:0]',
             fc=PALE_TEAL, ec=TEAL, title_c=TEAL, sub_c=INK, title_fs=5.45, sub_fs=4.8, title_y=0.68, sub_y=0.28)

    # Orthogonal wiring inside (b)
    arrow((66.2, 27.3), (69.2, 27.3), color=NAVY)
    arrow((58.0, 24.0), (58.0, 21.5), color=NAVY)
    # PRE_B[0..23] down into Array
    for xseg in (74.5, 83.7, 92.8):
        arrow((xseg, 24.0), (xseg, 21.5), color=ORANGE, lw=0.85)
    # Row Decoder -> Array (WL[0..511])
    arrow((66.2, 16.9), (69.2, 16.9), color=ORANGE, lw=1.1)
    ax.text(67.7, 17.85, 'WL', fontsize=5.0, fontweight='bold', color=ORANGE, ha='center')
    # Array BL[0..1535] -> Col Mux + col_inv XOR
    ax.plot([83.7, 83.7, 59.1], [12.2, 10.9, 10.9], color=NAVY, lw=1.05, zorder=4)
    arrow((59.1, 10.9), (59.1, 9.7), color=NAVY, lw=1.05)
    ax.text(72.0, 11.2, 'BL[0..1535] (Metal2)', fontsize=4.9, fontweight='bold', color=NAVY, ha='center')
    # Col Mux+XOR -> FFs -> Post-FF sym3 LUT
    arrow((68.4, 7.0), (70.4, 7.0), color=NAVY)
    arrow((82.6, 7.0), (84.6, 7.0), color=NAVY)

    # Bottom status banner inside (b)
    ax.add_patch(FancyBboxPatch((49.8, 1.45), 48.4, 2.05,
                                boxstyle='round,pad=0.0,rounding_size=0.35',
                                facecolor='#E6F4F1', edgecolor='#80CBC4', lw=0.65, zorder=2))
    ax.text(74.0, 2.48,
            '9-corner STA: 0 slew/cap/fanout/setup/hold  |  4096/4096 GL-sim bit-exact  |  +0.005% power',
            ha='center', va='center', fontsize=4.6, fontweight='bold', color=NAVY, zorder=3)

    return save_fig(fig, 'fig2_arch_pipeline.pdf')


# ---------------------------------------------------------------------------
# Figure 3: 40-Point BSIM3 Scaling, OpenRCX Crosstalk Safety & Receiver/MC
# ---------------------------------------------------------------------------
def make_fig3(data: dict) -> Path:
    bsim = data['bsim3_sweep']
    fits = bsim['fits']
    safety = data['spice_safety']
    xtalk = safety['miller_crosstalk']['domains']
    leak = safety['leakage_droop']
    rx_sw = safety['active_receiver']['slew_sweep']
    mc = safety['monte_carlo']['domains']

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.16, 2.58),
                                        gridspec_kw={'width_ratios': [1.06, 1.04, 0.98]})
    fig.subplots_adjust(left=0.068, right=0.988, top=0.81, bottom=0.18, wspace=0.31)

    # --- Panel (a): 40-Point BSIM3 Superlinear Bitline Energy ---
    r_vals = [128, 256, 512, 1024]
    r_colors = {128: SLATE, 256: TEAL, 512: ORANGE, 1024: CRIMSON}
    r_markers = {128: 's', 256: '^', 512: 'D', 1024: 'o'}
    p0_dense = np.linspace(0.05, 0.96, 120)

    for volt, ls, mfc_mode in (('5p0', '-', 'filled'), ('3p3', '--', 'hollow')):
        finfo = fits[volt]
        c0 = finfo['C0_ff']
        cw = finfo['Cw_ff_per_row']
        cd = finfo['Cd_ff_per_nmos']
        v2 = finfo['vdd_v'] ** 2
        pts_by_r = {r: [] for r in r_vals}
        for pt in finfo['points']:
            pts_by_r[pt['rows']].append(pt)

        for r in r_vals:
            col = r_colors[r]
            mk = r_markers[r]
            pts = sorted(pts_by_r[r], key=lambda x: x['p0'])
            xs = [p['p0'] for p in pts]
            ys_e = [p['e_expected_tt_fj'] for p in pts]
            e_curve = p0_dense * (c0 + cw * r + p0_dense * r * cd) * v2
            ax1.plot(p0_dense, e_curve, linestyle=ls, color=col, lw=1.0, alpha=0.90)
            ax1.plot(xs, ys_e, linestyle='none', marker=mk, color=col, ms=3.3,
                     markerfacecolor=col if mfc_mode == 'filled' else 'white',
                     markeredgewidth=0.85, zorder=4)

    ax1.set_yscale('log')
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(16, 29000)
    ax1.set_xlabel('Bitline NMOS Occupancy $p_0$')
    ax1.set_ylabel('Expected $E_{\\mathrm{BL}} \\cdot p_0$ (fJ, tt)')
    ax1.set_title('(a) 40-Pt BSIM3 Bitline Energy', pad=20, fontsize=7.4, color=NAVY)
    clean_ax(ax1)

    f5, f3 = fits['5p0'], fits['3p3']
    fit_txt = (
        '$p_0(C_0+C_w R+p_0 R C_d)V_{\\mathrm{DD}}^2$\n'
        f'5.0 V: <0.08% max err ({f5["rms_rel_err_pct"]:.2f}% RMS)\n'
        f'3.3 V: {f3["max_rel_err_pct"]:.2f}% max err ({f3["rms_rel_err_pct"]:.2f}% RMS)'
    )
    ax1.text(0.97, 0.04, fit_txt, transform=ax1.transAxes, fontsize=5.2,
             ha='right', va='bottom', color=NAVY, linespacing=1.20,
             bbox=dict(boxstyle='square,pad=0.14', fc='white', ec='#CBD5E1', lw=0.45, alpha=0.92),
             zorder=6)

    ax1.annotate('44.1x\n(R=512, 5 V)', xy=(0.0625, 180.9), xytext=(0.05, 5800),
                 fontsize=5.6, fontweight='bold', color=ORANGE, ha='left', linespacing=1.1,
                 arrowprops=dict(arrowstyle='->', color=ORANGE, lw=0.8, connectionstyle='arc3,rad=0.16'))

    h_a = [
        plt.Line2D([], [], color=r_colors[r], marker=r_markers[r], ms=3.4, lw=1.05, label=f'R={r}')
        for r in r_vals
    ] + [
        plt.Line2D([], [], color=INK, ls='-', marker='o', mfc=INK, ms=3.2, lw=1.0, label='5V'),
        plt.Line2D([], [], color=INK, ls='--', marker='o', mfc='white', ms=3.2, lw=1.0, label='3.3V'),
    ]
    ax1.legend(handles=h_a, loc='upper center', bbox_to_anchor=(0.48, 1.18), ncol=3,
               frameon=False, fontsize=5.3, handlelength=1.15, columnspacing=0.65, handletextpad=0.25)

    # --- Panel (b): OpenRCX 2-Aggressor Metal2 Crosstalk (R=512) ---
    c5 = xtalk['5p0']['case_a_crosstalk']
    c3 = xtalk['3p3']['case_a_crosstalk']
    aud5 = xtalk['5p0']['keeper_corner_audit_p0_0p125']
    aud3 = xtalk['3p3']['keeper_corner_audit_p0_0p125']
    k5_050 = next(r for r in aud5 if r['sizing_id'] == 'W0p36_L0p50')
    k3_070 = next(r for r in aud3 if r['sizing_id'] == 'W0p36_L0p70')

    p0_x = [r['p0'] for r in c5]
    d5_unkept = [r['two_agg_tt_nom']['peak_droop_pct_vdd'] for r in c5]
    d3_unkept = [r['two_agg_tt_nom']['peak_droop_pct_vdd'] for r in c3]
    # Consistent keeper L across all p0: 0.36x0.75 um (5V) and 0.36x0.70 um (3.3V)
    d5_keeper = [r['mitigation_weak_keeper_ff_nom']['peak_droop_pct_vdd'] for r in c5]
    d3_keeper = [r['mitigation_weak_keeper_ff_nom']['peak_droop_pct_vdd'] for r in c3]

    max_leak_pct = max(
        max(c['droop_50ns_pct_vdd'] for c in leak['5p0']['cases']),
        max(c['droop_50ns_pct_vdd'] for c in leak['3p3']['cases']),
    )

    ax2.axhspan(50.0, 74.0, color=PALE_RED, alpha=0.70, zorder=0)
    ax2.axhline(50.0, color=CRIMSON, ls=':', lw=1.0, zorder=2)
    ax2.text(0.95, 51.3, '50% VDD trip', fontsize=5.3, fontweight='bold', color=CRIMSON, ha='right')

    ax2.axhspan(0.0, max_leak_pct, color='#E2E8F0', alpha=0.85, zorder=1)
    ax2.text(0.54, 4.8, f'ff 125°C 50 ns leakage (≤ {max_leak_pct:.1f}%)',
             fontsize=5.05, color=SLATE, ha='center', va='bottom', fontweight='bold')

    ax2.plot(p0_x, d5_unkept, color=CRIMSON, ls='-', marker='o', ms=4.1, lw=1.35, label='5V unkept')
    ax2.plot(p0_x, d3_unkept, color=ORANGE, ls='--', marker='s', ms=3.9, mfc='white', mew=0.95,
             lw=1.25, label='3.3V unkept')
    ax2.plot(p0_x, d5_keeper, color=TEAL, ls='-', marker='^', ms=4.4, lw=1.35, label='5V keeper (0.75 µm)')
    ax2.plot(p0_x, d3_keeper, color=BLUE, ls='--', marker='D', ms=3.7, mfc='white', mew=0.95,
             lw=1.20, label='3.3V keeper (0.70 µm)')

    # Mark fs_max-safe 5V 0.36x0.50 um point at p0=0.125 (ff_nom=41.2%, worst fs_max=47.9%)
    k5_ff = k5_050['two_agg_ff_nom']['peak_droop_pct_vdd']
    k5_fs = k5_050['two_agg_fs_minvdd_max']['peak_droop_pct_vdd']
    k5_vmin_pct = 100.0 * k5_050['two_agg_fs_minvdd_max']['v_min_v'] / k5_050['two_agg_fs_minvdd_max']['vdd_v']
    k3_vmin_pct = 100.0 * k3_070['two_agg_fs_minvdd_max']['v_min_v'] / k3_070['two_agg_fs_minvdd_max']['vdd_v']
    ax2.plot([0.125], [k5_ff], marker='*', ms=7.8, color=GOLD, mec=NAVY, mew=0.65, zorder=7)

    ax2.annotate('64.4% (5V)\n55.0% (3.3V)',
                 xy=(0.125, 64.4), xytext=(0.45, 65.0),
                 fontsize=5.2, fontweight='bold', color=CRIMSON, ha='left', va='center',
                 linespacing=1.12,
                 arrowprops=dict(arrowstyle='->', color=CRIMSON, lw=0.8))

    ax2.annotate(
        f'6/6-corner fs_max safe:\n'
        f'5V 0.50 µm: {k5_ff:.1f}% ff / {k5_fs:.1f}% fs_max\n'
        f'  (V_min ≥ {k5_vmin_pct:.1f}% VDD); 3.3V ≥ {k3_vmin_pct:.1f}%',
        xy=(0.125, k5_ff), xytext=(0.08, 13.5),
        fontsize=4.45, fontweight='bold', color=NAVY, ha='left', va='center',
        linespacing=1.15,
        bbox=dict(boxstyle='square,pad=0.12', fc='white', ec='#80CBC4', lw=0.50, alpha=0.96),
        arrowprops=dict(arrowstyle='->', color=NAVY, lw=0.8, connectionstyle='arc3,rad=-0.16'),
        zorder=8,
    )

    ax2.set_xlim(0.04, 1.00)
    ax2.set_ylim(0, 73.5)
    ax2.set_xticks([0.125, 0.5, 0.9375])
    ax2.set_xticklabels(['0.125', '0.50', '0.938'])
    ax2.set_xlabel('Bitline NMOS Occupancy $p_0$')
    ax2.set_ylabel("Worst '1' Victim Droop (% VDD)")
    ax2.set_title('(b) OpenRCX Crosstalk (R=512)', pad=20, fontsize=7.4, color=NAVY)
    ax2.legend(loc='upper center', bbox_to_anchor=(0.49, 1.18), ncol=2, frameon=False,
               fontsize=4.75, handlelength=1.10, columnspacing=0.45, handletextpad=0.22)
    clean_ax(ax2)

    # --- Panel (c): Active Receiver Crowbar + Mismatch MC & Precharge Closure ---
    rx_05 = sorted([r for r in rx_sw if abs(r['driver_slew_ns'] - 0.5) < 1e-6],
                   key=lambda r: r['p0'], reverse=True)
    p0_labels = ['0.938', '0.50', '0.125']
    e_cb = [r['p0'] * r['tt_e_sc_total_fj'] for r in rx_05]
    cb_ratio = e_cb[0] / e_cb[-1]

    xc = np.arange(len(rx_05))
    bar_cols = [CRIMSON, ORANGE, TEAL]
    bars = ax3.bar(xc, e_cb, width=0.50, color=bar_cols, edgecolor='none', zorder=3)
    for bi, (bar, v) in enumerate(zip(bars, e_cb)):
        ax3.text(bar.get_x() + bar.get_width() / 2, v + 95, f'{v:,.0f}',
                 ha='center', va='bottom', fontsize=6.1, fontweight='bold', color=bar_cols[bi])

    ax3.annotate(f'{cb_ratio:.1f}× reduction',
                 xy=(2.0, e_cb[2] + 380), xytext=(1.22, 2400),
                 fontsize=5.8, fontweight='bold', color=TEAL, ha='center',
                 arrowprops=dict(arrowstyle='->', color=TEAL, lw=0.95, connectionstyle='arc3,rad=0.18'))

    # Clean verified summary card for N=200 MC + R=1024 ss precharge closure
    mc5_lo = mc['5p0']['cases'][0]['t_acc']['cv_pct']
    mc5_hi = mc['5p0']['cases'][1]['t_acc']['cv_pct']
    mc3_lo = mc['3p3']['cases'][0]['t_acc']['cv_pct']
    mc3_hi = mc['3p3']['cases'][1]['t_acc']['cv_pct']
    r1024_5 = sorted([p for p in fits['5p0']['points'] if p['rows'] == 1024], key=lambda x: x['p0'])
    r1024_3 = sorted([p for p in fits['3p3']['points'] if p['rows'] == 1024], key=lambda x: x['p0'])
    summary_txt = (
        f'N=200 Mismatch MC (ss 125°C):\n'
        f'  CV = {mc5_lo:.2f}–{mc5_hi:.2f}% (5V)\n'
        f'  CV = {mc3_lo:.2f}–{mc3_hi:.2f}% (3.3V)\n'
        f'R=1024 ss t_pre90 closure:\n'
        f'  5V: {r1024_5[-1]["ss_t_pre90_ns"]:.1f} → {r1024_5[0]["ss_t_pre90_ns"]:.1f} ns\n'
        f'  3.3V: {r1024_3[-1]["ss_t_pre90_ns"]:.1f} → {r1024_3[0]["ss_t_pre90_ns"]:.1f} ns'
    )
    ax3.text(0.98, 0.98, summary_txt, transform=ax3.transAxes, fontsize=4.85,
             ha='right', va='top', color=INK, linespacing=1.20,
             bbox=dict(boxstyle='round,pad=0.22', fc='#F8FAFC', ec='#94A3B8', lw=0.55, alpha=0.96),
             zorder=6)

    ax3.set_xticks(xc)
    ax3.set_xticklabels(p0_labels)
    ax3.set_ylim(0, 4850)
    ax3.set_xlabel('Bitline NMOS Occupancy $p_0$')
    ax3.set_ylabel('Expected inv_2 Crowbar (fJ/bit)')
    ax3.set_title('(c) Crowbar, MC & Precharge', pad=20, fontsize=7.4, color=NAVY)
    clean_ax(ax3, grid_axis='y')

    return save_fig(fig, 'fig3_bsim3_and_safety.pdf')


# ---------------------------------------------------------------------------
# Figure 4: 3-Seed W3A8 ResNet-20, Driving L1 vs c_sym3, Full-Budget Chess/Lang
# ---------------------------------------------------------------------------
def make_fig4(data: dict) -> Path:
    qa = data['qat_pareto_and_ablation']
    r3 = qa['resnet20_3seed_w3a32_w3a8']['modes']['W3A8']
    lm = qa['l1_and_magprune_vs_csym3']
    fb = qa['full_budget_converged_qat']

    fig = plt.figure(figsize=(7.16, 2.74))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.05, 1.05, 1.02],
                  height_ratios=[1.0, 1.0], left=0.068, right=0.988,
                  top=0.76, bottom=0.16, wspace=0.31, hspace=0.24)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[:, 1])
    ax_c1 = fig.add_subplot(gs[0, 2])
    ax_c2 = fig.add_subplot(gs[1, 2], sharex=ax_c1)

    # --- Panel (a): CIFAR-10 ResNet-20 W3A8 (3-seed) vs L1+sym3 & MagPrune ---
    rn = lm['resnet20_3b']
    raw_e5_rn = rn['lam0_raw_5v_e_arr_fj']
    fp32_rn = rn['fp32_top1_pct']

    w3_lams = ['lam_0.0', 'lam_1.0', 'lam_5.0']
    w3_x = [r3[k]['e_5v_fj_mean'] for k in w3_lams]
    w3_xerr = [r3[k]['e_5v_fj_std'] for k in w3_lams]
    w3_y = [r3[k]['top1_mean'] for k in w3_lams]
    w3_yerr = [r3[k]['top1_std'] for k in w3_lams]

    l1_rn = rn['l1_v_sweep']
    l1_x = [p['auto']['5p0']['e_arr_fj'] for p in l1_rn]
    l1_y = [p['exact_int_test_top1_pct'] for p in l1_rn]

    mp_rn = rn['mag_prune_sweep']
    mp_rec_x = [p['recovery_15ep']['auto']['5p0']['e_arr_fj'] for p in mp_rn]
    mp_rec_y = [p['recovery_15ep']['exact_int_test_top1_pct'] for p in mp_rn]
    mp_dir30_x = mp_rn[0]['direct']['auto']['5p0']['e_arr_fj']
    mp_dir30_y = mp_rn[0]['direct']['exact_int_test_top1_pct']
    mp_dir50_y = mp_rn[1]['direct']['exact_int_test_top1_pct']

    ax_a.axhline(fp32_rn, color=SLATE, ls=':', lw=0.85, zorder=1)
    ax_a.text(2540, fp32_rn + 0.14, f'FP32: {fp32_rn:.2f}%', fontsize=5.3,
              fontweight='bold', color=SLATE, ha='right', va='bottom')

    ax_a.plot(raw_e5_rn, w3_y[0], marker='s', ms=4.5, color=CRIMSON, mec='white', mew=0.4, zorder=5)
    ax_a.text(raw_e5_rn - 45, w3_y[0] - 0.55, 'λ=0 raw', fontsize=5.3, color=CRIMSON,
              ha='right', va='top', fontweight='bold')

    ax_a.errorbar(w3_x, w3_y, xerr=w3_xerr, yerr=w3_yerr, color=NAVY, ls='-', lw=1.45,
                  marker='o', ms=4.0, capsize=2.0, elinewidth=0.9, zorder=5,
                  label='c_sym3 W3A8 (3-seed)')
    ax_a.plot(l1_x, l1_y, color=TEAL, ls='--', lw=1.25, marker='D', ms=3.5, mfc='white',
              mew=0.9, zorder=4, label='L1(v)+sym3 (W3A32)')
    ax_a.plot(mp_rec_x, mp_rec_y, color=ORANGE, ls=':', lw=1.2, marker='^', ms=3.6,
              zorder=3, label='MagPrune+15ep (W3A32)')
    ax_a.plot([mp_dir30_x], [mp_dir30_y], marker='x', ms=5.2, mew=1.3, color=CRIMSON,
              linestyle='none', zorder=5, label='MagPrune dir. (W3A32)')

    # Star at lam=1.0 (3.71x)
    ax_a.plot(w3_x[1], w3_y[1], marker='*', ms=8.5, color=GOLD, mec=NAVY, mew=0.7, zorder=6)
    ax_a.annotate(f'λ=1 ({raw_e5_rn / w3_x[1]:.2f}×)', xy=(w3_x[1], w3_y[1]),
                  xytext=(1280, 89.2), fontsize=5.4, fontweight='bold', color=NAVY,
                  arrowprops=dict(arrowstyle='->', color=NAVY, lw=0.75))
    ax_a.annotate(f'λ=5 ({raw_e5_rn / w3_x[2]:.2f}×)', xy=(w3_x[2], w3_y[2]),
                  xytext=(920, 86.2), fontsize=5.35, fontweight='bold', color=NAVY,
                  arrowprops=dict(arrowstyle='->', color=NAVY, lw=0.75, connectionstyle='arc3,rad=-0.12'))
    ax_a.annotate(f'Direct 30%: {mp_dir30_y:.1f}%\n(50%: {mp_dir50_y:.1f}%)',
                  xy=(mp_dir30_x, mp_dir30_y), xytext=(1260, 82.8),
                  fontsize=5.2, fontweight='bold', color=CRIMSON, linespacing=1.15,
                  arrowprops=dict(arrowstyle='->', color=CRIMSON, lw=0.8))

    ax_a.set_xlim(-30, 2620)
    ax_a.set_ylim(79.8, 93.0)
    ax_a.set_xlabel('5.0 V $E_{\\mathrm{arr}}$ (fJ/arr-bit)')
    ax_a.set_ylabel('Exact-Int Top-1 Acc. (%)')
    ax_a.set_title('(a) ResNet-20 W3A8 (3-Seed)', pad=25, fontsize=7.4, color=NAVY)
    ax_a.legend(loc='upper center', bbox_to_anchor=(0.49, 1.22), ncol=2, frameon=False,
                fontsize=4.45, handlelength=0.90, columnspacing=0.68, handletextpad=0.22)
    clean_ax(ax_a)

    # --- Panel (b): Autonomous Driving (comma2k19) c_sym3 vs L1+sym3 ---
    dr = lm['driving_5k']
    raw_e5_dr = dr['lam0_raw_5v_e_arr_fj']
    cs_dr = dr['csym3_reference']
    l1_dr = dr['l1_v_sweep']

    cs_x = [p['auto']['5p0']['e_arr_fj'] for p in cs_dr]
    cs_y = [p['mae_cm'] for p in cs_dr]
    l1d_x = [p['auto']['5p0']['e_arr_fj'] for p in l1_dr]
    l1d_y = [p['mae_cm'] for p in l1_dr]

    ax_b.plot(cs_x, cs_y, color=NAVY, ls='-', lw=1.45, marker='o', ms=4.0, zorder=5,
              label='c_sym3 QAT (5k)')
    ax_b.plot(l1d_x, l1d_y, color=TEAL, ls='--', lw=1.3, marker='D', ms=3.8, mfc='white',
              mew=0.95, zorder=4, label='L1(v) + sym3 (5k)')

    # Star at lam=25 silicon chip operating point (405.7 fJ, 48.16 cm, 9.00x vs lam=0 raw)
    sw_pt = next(p for p in cs_dr if abs(p['lam'] - 25.0) < 1e-6)
    sw_x = sw_pt['auto']['5p0']['e_arr_fj']
    sw_y = sw_pt['mae_cm']
    sw_rat = sw_pt['energy_ratio_5v_vs_lam0_raw']
    ax_b.plot(sw_x, sw_y, marker='*', ms=9.5, color=GOLD, mec=NAVY, mew=0.75, zorder=6)

    # Vertical comparison arrows at matched energy (~410 fJ and ~316 fJ)
    l1_424 = next(p for p in l1_dr if abs(p['lam_l1'] - 3.0) < 1e-6)
    ax_b.annotate('', xy=(sw_x, sw_y + 0.18), xytext=(l1_424['auto']['5p0']['e_arr_fj'], l1_424['mae_cm'] - 0.18),
                  arrowprops=dict(arrowstyle='<->', color=CRIMSON, lw=1.0), zorder=6)
    ax_b.text(440, 49.95, '-3.40 cm', fontsize=5.5, fontweight='bold', color=CRIMSON, ha='left', va='center',
              bbox=dict(boxstyle='square,pad=0.10', fc='white', ec='none', alpha=0.88), zorder=7)

    cs_317 = next(p for p in cs_dr if abs(p['lam'] - 60.0) < 1e-6)
    l1_316 = next(p for p in l1_dr if abs(p['lam_l1'] - 8.0) < 1e-6)
    ax_b.annotate('', xy=(cs_317['auto']['5p0']['e_arr_fj'], cs_317['mae_cm'] + 0.16),
                  xytext=(l1_316['auto']['5p0']['e_arr_fj'], l1_316['mae_cm'] - 0.16),
                  arrowprops=dict(arrowstyle='<->', color=CRIMSON, lw=0.95), zorder=6)
    ax_b.text(314, 53.05, '-2.04 cm', fontsize=5.4, fontweight='bold', color=CRIMSON, ha='center', va='bottom')

    ax_b.annotate(f'5k c_sym3 (λ=25):\n{sw_y:.2f} cm, {sw_x:.0f} fJ ({sw_rat:.1f}×)',
                  xy=(sw_x, sw_y), xytext=(515, 48.55),
                  fontsize=4.95, fontweight='bold', color=NAVY, ha='left', va='center',
                  linespacing=1.14,
                  bbox=dict(boxstyle='square,pad=0.10', fc='white', ec='none', alpha=0.88),
                  arrowprops=dict(arrowstyle='->', color=NAVY, lw=0.8, connectionstyle='arc3,rad=-0.10'),
                  zorder=7)

    ax_b.text(0.97, 0.96, f'λ=0 raw: {raw_e5_dr:,.0f} fJ\n↓ lower MAE is better',
              transform=ax_b.transAxes, fontsize=5.15, color=SLATE, ha='right', va='top',
              linespacing=1.18,
              bbox=dict(boxstyle='square,pad=0.14', fc='white', ec='#CBD5E1', lw=0.45, alpha=0.90))

    ax_b.set_xlim(130, 890)
    ax_b.set_ylim(47.1, 55.2)
    ax_b.set_xlabel('5.0 V $E_{\\mathrm{arr}}$ (fJ/arr-bit)')
    ax_b.set_ylabel('Trajectory MAE (cm, ↓ better)')
    ax_b.set_title('(b) Driving: c_sym3 vs. L1', pad=25, fontsize=7.4, color=NAVY)
    ax_b.legend(loc='upper center', bbox_to_anchor=(0.48, 1.18), ncol=2, frameon=False,
                fontsize=5.15, handlelength=1.15, columnspacing=0.55, handletextpad=0.22)
    clean_ax(ax_b)

    # --- Panel (c1): Full-Budget Converged Chess QAT ---
    ch = fb['chess']
    ch_b = ch['baseline']
    ch_raw_e = ch_b['hardware']['modes']['raw_2s']['5p0']['e_arr_fj']
    ch_sym_e = ch_b['hardware']['modes']['sym3_col_inv']['5p0']['e_arr_fj']
    ch_base_y = ch_b['top1_pct']

    ch_pts = [(ch_sym_e, ch_base_y, 0.0, 0.0, 1.0)]
    for r in ch['runs']:
        m = r['hardware']['modes']['sym3_col_inv']['5p0']
        ch_pts.append((m['e_arr_fj'], r['top1_pct'], r['lam'],
                       r['delta_nmos_pct_vs_base_raw'], r['energy_ratio_5v_vs_base_raw']))
    ch_pts.sort(key=lambda t: t[0], reverse=True)

    ax_c1.plot(ch_raw_e, ch_base_y, marker='s', ms=4.3, color=CRIMSON, mec='white', mew=0.4, zorder=5)
    ax_c1.plot([t[0] for t in ch_pts], [t[1] for t in ch_pts], color=NAVY, ls='-', lw=1.35,
               marker='o', ms=3.4, zorder=4)
    ch_star = next(t for t in ch_pts if abs(t[2] - 5.0) < 1e-6)
    ax_c1.plot(ch_star[0], ch_star[1], marker='*', ms=8.5, color=GOLD, mec=NAVY, mew=0.7, zorder=6)
    ax_c1.annotate(f'{ch_star[1]:.2f}%\n({ch_star[3]:.1f}% NMOS, {ch_star[4]:.2f}x)',
                   xy=(ch_star[0], ch_star[1]), xytext=(1260, 29.8),
                   fontsize=5.0, fontweight='bold', color=NAVY, ha='left', va='center',
                   linespacing=1.12,
                   arrowprops=dict(arrowstyle='->', color=NAVY, lw=0.75))
    ax_c1.set_ylim(27.0, 36.6)
    ax_c1.set_ylabel('Chess Top-1 (%)', fontsize=6.8)
    ax_c1.set_title('(c) Converged Chess & Lang.', pad=25, fontsize=7.4, color=NAVY)
    plt.setp(ax_c1.get_xticklabels(), visible=False)
    clean_ax(ax_c1)

    # --- Panel (c2): Full-Budget Converged Language QAT ---
    st = fb['stories']
    st_b = st['baseline']
    st_raw_e = st_b['hardware']['modes']['raw_2s']['5p0']['e_arr_fj']
    st_sym_e = st_b['hardware']['modes']['sym3_col_inv']['5p0']['e_arr_fj']
    st_base_y = st_b['bpb']

    st_pts = [(st_sym_e, st_base_y, 0.0, 0.0, 1.0)]
    for r in st['runs']:
        m = r['hardware']['modes']['sym3_col_inv']['5p0']
        st_pts.append((m['e_arr_fj'], r['bpb'], r['lam'],
                       r['delta_nmos_pct_vs_base_raw'], r['energy_ratio_5v_vs_base_raw']))
    st_pts.sort(key=lambda t: t[0], reverse=True)

    ax_c2.plot(st_raw_e, st_base_y, marker='s', ms=4.3, color=CRIMSON, mec='white', mew=0.4, zorder=5)
    ax_c2.plot([t[0] for t in st_pts], [t[1] for t in st_pts], color=TEAL, ls='-', lw=1.35,
               marker='o', ms=3.4, zorder=4)
    st_star = next(t for t in st_pts if abs(t[2] - 1.25) < 1e-6)
    ax_c2.plot(st_star[0], st_star[1], marker='*', ms=8.5, color=GOLD, mec=NAVY, mew=0.7, zorder=6)
    ax_c2.annotate(f'{st_star[1]:.3f} bpb\n({st_star[3]:.1f}% NMOS, {st_star[4]:.2f}x)',
                   xy=(st_star[0], st_star[1]), xytext=(1420, 0.8796),
                   fontsize=4.95, fontweight='bold', color=TEAL, ha='left', va='center',
                   linespacing=1.12,
                   arrowprops=dict(arrowstyle='->', color=TEAL, lw=0.75, connectionstyle='arc3,rad=-0.12'))

    ax_c2.set_xlim(280, 2820)
    ax_c2.set_ylim(0.858, 0.8855)
    ax_c2.set_xlabel('5.0 V $E_{\\mathrm{arr}}$ (fJ/arr-bit)')
    ax_c2.set_ylabel('Lang. bpb (↓)', fontsize=6.8)
    clean_ax(ax_c2)

    h_c = [
        plt.Line2D([], [], color='none', marker='s', mfc=CRIMSON, mec='white', ms=4.2, label='Raw'),
        plt.Line2D([], [], color=NAVY, ls='-', marker='o', ms=3.1, lw=1.15, label='c_sym3'),
        plt.Line2D([], [], color='none', marker='*', mfc=GOLD, mec=NAVY, ms=6.6, label='Oper. pt'),
    ]
    ax_c1.legend(handles=h_c, loc='upper center', bbox_to_anchor=(0.48, 1.46), ncol=3,
                 frameon=False, fontsize=4.85, handlelength=1.05, columnspacing=0.85, handletextpad=0.35)

    return save_fig(fig, 'fig4_qat_pareto_and_l1.pdf')


# ---------------------------------------------------------------------------
# Figure 5: Wordline ANT.1 Ratios & GF180MCU 1 Kb to 4 Mb Area Crossover
# ---------------------------------------------------------------------------
def make_fig5(data: dict) -> Path:
    ant = data['ant1_and_crossover']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.38))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.18, wspace=0.28)

    # --- Panel (a): Empirical Wordline ANT.1 CCDF ---
    dq = ant['gf180_dies_ant1']['dies']['driving_qat']
    d_cont = np.array(dq['matrix_row_ratios_sorted']['continuous_ant1'], dtype=float)
    d_seg = np.array(dq['matrix_row_ratios_sorted']['segmented_ant1'], dtype=float)
    d_ccdf = (np.arange(len(d_cont), 0, -1) / len(d_cont)) * 100.0

    rn = ant['resnet20_ant1']['all_banks']
    r_cont = np.array(rn['continuous_ant1'], dtype=float)
    r_seg = np.array(rn['segmented_ant1'], dtype=float)
    r_ccdf = (np.arange(len(r_cont), 0, -1) / len(r_cont)) * 100.0

    total_audited = ant['total_wordlines_audited'] + rn['total_rows']

    ax1.step(d_cont, d_ccdf, where='post', color=CRIMSON, lw=1.4, label='Driving QAT cont. Poly2')
    ax1.step(r_cont, r_ccdf, where='post', color=ORANGE, lw=1.35, ls='-', label='ResNet-20 (λ=5) cont. Poly2')
    ax1.step(d_seg, d_ccdf, where='post', color=TEAL, lw=1.4, label='Driving 16-col seg.')
    ax1.plot([d_seg[-1], d_seg[-1]], [d_ccdf[-1], 0.015], color=TEAL, lw=1.4)
    ax1.step(r_seg, r_ccdf, where='post', color=NAVY, lw=1.2, ls='--', label='ResNet-20 16-col seg.')
    ax1.plot([r_seg[-1], r_seg[-1]], [r_ccdf[-1], 0.015], color=NAVY, lw=1.2, ls='--')

    ax1.axvspan(200.0, 4500.0, color=PALE_RED, alpha=0.65, zorder=0)
    ax1.axvline(200.0, color=CRIMSON, ls='--', lw=1.0, zorder=3)
    ax1.text(228.0, 6.2, 'GF180 ANT.1\nlimit = 200', fontsize=5.6, fontweight='bold',
             color=CRIMSON, va='center')

    d_vio = dq['matrix_banks_summary']['cont_ant1_vio_rows']
    d_peak = dq['matrix_banks_summary']['peak_cont_ant1_ratio']
    r_vio = rn['cont_viol_rows']
    r_peak = rn['peak_cont_ratio']

    ax1.annotate(f'Driving: {d_vio} rows\n(peak {d_peak:,.1f}, {d_peak/200:.1f}x)',
                 xy=(d_peak, d_ccdf[-1]), xytext=(3900.0, 1.55),
                 fontsize=5.4, fontweight='bold', color=CRIMSON, ha='right', va='center',
                 bbox=dict(boxstyle='square,pad=0.08', fc='white', ec='none', alpha=0.85),
                 arrowprops=dict(arrowstyle='->', color=CRIMSON, lw=0.8, connectionstyle='arc3,rad=-0.10'))
    ax1.annotate(f'ResNet-20: {r_vio} rows\n(peak {r_peak:.1f})',
                 xy=(r_peak, r_ccdf[-1]), xytext=(70.0, 0.14),
                 fontsize=5.5, fontweight='bold', color=ORANGE, ha='center', va='center',
                 arrowprops=dict(arrowstyle='->', color=ORANGE, lw=0.8, connectionstyle='arc3,rad=0.10'))
    ax1.annotate('16-col seg.\n<= 23.74\n(0 violations)',
                 xy=(23.74, 8.5), xytext=(4.0, 2.3),
                 fontsize=5.4, fontweight='bold', color=TEAL, ha='left', va='center',
                 linespacing=1.12,
                 arrowprops=dict(arrowstyle='->', color=TEAL, lw=0.8))

    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_xlim(3.5, 4200)
    ax1.set_ylim(0.02, 145)
    ax1.set_yticks([0.1, 1, 10, 100])
    ax1.set_yticklabels(['0.1%', '1%', '10%', '100%'])
    ax1.set_xlabel('Wordline ANT.1 Sidewall-to-Gate Ratio')
    ax1.set_ylabel('Non-Empty Rows >= Ratio')
    ax1.set_title(f'(a) Wordline ANT.1 Tail ({total_audited:,} Audited Rows)', pad=5, color=NAVY)
    ax1.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#CBD5E1',
               framealpha=0.95, fontsize=5.35, handlelength=1.35, labelspacing=0.20)
    clean_ax(ax1)

    # --- Panel (b): GF180MCU 1 Kb to 4 Mb Area Crossover ---
    xover = ant['gf180_rom_area_crossover_1kb_to_4mb']
    dense = sorted([r for r in xover if r['source'] == 'chess_dense'], key=lambda x: x['kb'])
    sparse = sorted([r for r in xover if r['source'] == 'driving_sparse'], key=lambda x: x['kb'])

    kb_all = np.array([r['kb'] for r in dense], dtype=float)
    sram_a = np.array([r['sram_mm2'] for r in dense], dtype=float)
    mrom5_a = np.array([r['mask_rom_5v_mm2'] for r in dense], dtype=float)
    mrom3_a = np.array([r['mask_rom_3v_mm2'] for r in dense], dtype=float)
    d_log = [(r['kb'], r['logic_rom_mm2']) for r in dense if r['logic_rom_mm2'] is not None]
    s_log = [(r['kb'], r['logic_rom_mm2']) for r in sparse if r['logic_rom_mm2'] is not None]

    ax2.axvspan(160, 7000, color=PALE_GRAY, zorder=0)
    ax2.axvline(256, color=LIGHT_SLATE, ls=':', lw=0.9, zorder=1)
    ax2.text(295, 0.0016, '>= 256 Kb ABC\nsynthesis wall', fontsize=5.7,
             color=SLATE, fontweight='bold', va='bottom')

    ax2.axhline(12.92, color=NAVY, ls=':', lw=0.8, alpha=0.8, zorder=1)
    ax2.text(5800, 15.6, '12.92 mm² die', fontsize=5.6, color=NAVY, ha='right', va='bottom',
             fontweight='bold')

    ax2.plot(kb_all, sram_a, color=SLATE, ls='-.', marker='s', ms=3.5, lw=1.15, label='Foundry 6T SRAM')
    ax2.plot([x[0] for x in d_log], [x[1] for x in d_log], color=ORANGE, ls='--', marker='^', ms=3.9,
             lw=1.3, label='Logic-ROM (Chess dense)')
    ax2.plot([x[0] for x in s_log], [x[1] for x in s_log], color=GOLD, ls='--', marker='v', ms=3.9,
             lw=1.3, label='Logic-ROM (Driving sparse)')
    ax2.plot(kb_all, mrom5_a, color=NAVY, ls='-', marker='o', ms=3.7, lw=1.45, label='1T Mask-ROM 5.0 V')
    ax2.plot(kb_all, mrom3_a, color=TEAL, ls='-', marker='D', ms=3.5, lw=1.35, label='1T Mask-ROM 3.3 V')

    ax2.annotate('48-64 Kb\ndense crossover', xy=(56, 0.165), xytext=(1.05, 0.18),
                 fontsize=5.7, fontweight='bold', color=NAVY, ha='left', va='center',
                 arrowprops=dict(arrowstyle='->', color=NAVY, lw=0.8, connectionstyle='arc3,rad=-0.10'))

    # 4 Mb density callout strictly from GF180MCU data
    r4m = dense[-1]
    ab4 = r4m['actual_bits']
    u_m5 = r4m['mask_rom_5v_mm2'] * 1e6 / ab4
    u_m3 = r4m['mask_rom_3v_mm2'] * 1e6 / ab4
    u_sr = r4m['sram_mm2'] * 1e6 / ab4
    ax2.annotate(f'4 Mb density:\n5V: {u_m5:.2f} µm²/b\n3.3V: {u_m3:.2f} µm²/b\nSRAM: {u_sr:.1f} µm²/b',
                 xy=(4096, mrom5_a[-1]), xytext=(5200, 0.042),
                 fontsize=5.15, fontweight='bold', color=TEAL, ha='right', va='center',
                 linespacing=1.15,
                 bbox=dict(boxstyle='square,pad=0.14', fc='white', ec='#CBD5E1', lw=0.45, alpha=0.95),
                 arrowprops=dict(arrowstyle='->', color=TEAL, lw=0.8, connectionstyle='arc3,rad=0.12'),
                 zorder=6)

    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlim(0.75, 6500)
    ax2.set_ylim(0.001, 520)
    ax2.set_xticks([1, 4, 16, 64, 256, 1024, 4096])
    ax2.set_xticklabels(['1K', '4K', '16K', '64K', '256K', '1M', '4M'])
    ax2.set_xlabel('ROM Capacity (bits)')
    ax2.set_ylabel('Physical Area (mm²)')
    ax2.set_title('(b) GF180MCU 1 Kb to 4 Mb Area Crossover', pad=5, color=NAVY)
    ax2.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='#CBD5E1',
               framealpha=0.95, fontsize=5.2, handlelength=1.35, labelspacing=0.18)
    clean_ax(ax2)

    return save_fig(fig, 'fig5_eda_ant1_crossover.pdf')


# ---------------------------------------------------------------------------
# Figure 6: 3 Signed-Off 12.92 mm² Dies (Top) + Vector GDSII Crops (Bottom)
# ---------------------------------------------------------------------------
def make_fig6(data: dict) -> Path:
    dies = data['full_chip_signoff']['hardened_dies_12p92mm2']
    fig = plt.figure(figsize=(7.16, 4.48))

    # Top row: 3 equal-size die images (aspect ratio 972 / 1354 = 0.7179)
    die_h_f = 0.382
    die_w_f = (die_h_f * 4.48 * (972.0 / 1354.0)) / 7.16
    die_y0 = 0.572
    gap_top = 0.125
    total_top_w = 3 * die_w_f + 2 * gap_top
    x_start_top = (1.0 - total_top_w) / 2.0

    top_items = [
        ('chess_icg',       '(a) Chess (Lossless)',    '0 DRC, GL-sim PASS'),
        ('driving_qat_icg', '(b) Driving QAT',         '0 DRC, 3-lvl LVS PASS'),
        ('stories_icg',     '(c) Language (Lossless)', '0 DRC, GL-sim PASS'),
    ]

    ax_top_list = []
    b1_rect_anchor = None
    for idx, (key, title, lvs_str) in enumerate(top_items):
        d = dies[key]
        x0 = x_start_top + idx * (die_w_f + gap_top)
        ax = fig.add_axes([x0, die_y0, die_w_f, die_h_f])
        ax_top_list.append(ax)

        im = Image.open(ROOT / d['die_png'])
        arr = np.array(im)
        crop = arr[22:1376, 14:986]
        ch, cw = crop.shape[:2]
        ax.imshow(crop, interpolation='bilinear')
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor('#334155')
            sp.set_linewidth(0.7)

        e5 = d['saif_energy_uj']['saif_5v_30mhz']['total']
        e3 = d['saif_energy_uj']['saif_3v3_exact_lib']['total']
        ax.set_title(title, fontsize=7.9, fontweight='bold', color=NAVY, pad=3.0)
        meta_lbl = (
            f'{d["rom_banks"]} ROM + {d["sram_macros"]} SRAM, {fmt_hu(d["gds_mb_dec"], 1)} MB\n'
            f'SAIF: {fmt_hu(e5, 1)} / {fmt_hu(e3, 1)} µJ (5V / 3.3V)\n'
            f'{lvs_str}'
        )
        ax.set_xlabel(meta_lbl, fontsize=5.85, color=INK, labelpad=2.4, linespacing=1.18)

        if idx == 0:
            bar_px = 313.5
            bx1 = cw - 36
            bx0 = bx1 - bar_px
            by = ch - 42
            ax.add_patch(Rectangle((bx0 - 20, by - 78), bar_px + 40, 98,
                                   facecolor='black', alpha=0.80, edgecolor='white', lw=0.65, zorder=5))
            ax.plot([bx0, bx1], [by, by], color='white', lw=2.0, zorder=6)
            ax.plot([bx0, bx0], [by - 10, by + 10], color='white', lw=1.1, zorder=6)
            ax.plot([bx1, bx1], [by - 10, by + 10], color='white', lw=1.1, zorder=6)
            ax.text((bx0 + bx1) / 2, by - 36, '1.0 mm', color='white', fontsize=6.2,
                    fontweight='bold', ha='center', va='center', zorder=6)

        if idx == 1:
            rx0 = (1564.0 / 3040.0) * cw
            rw = (1460.0 / 3040.0) * cw
            ry0 = ((4250.0 - 4234.0) / 4250.0) * ch + 4.0
            rh = (970.0 / 4250.0) * ch
            ax.add_patch(Rectangle((rx0, ry0), rw, rh, facecolor='none',
                                   edgecolor=CRIMSON, lw=1.55, zorder=8))
            ax.text(rx0 + rw - 16, ry0 + rh - 24, 'b1', fontsize=6.0, fontweight='bold',
                    color='white', ha='right', va='bottom',
                    bbox=dict(boxstyle='square,pad=0.14', fc=CRIMSON, ec='none', alpha=0.92),
                    zorder=9)
            b1_rect_anchor = (rx0 + rw, ry0 + rh * 0.65)

    # Bottom row: 2 equal-scale GDSII bitcell crops (18.08 x 19.40 um)
    crop_h_f = 0.308
    crop_w_f = (crop_h_f * 4.48 * (18.08 / 19.40)) / 7.16
    crop_y0 = 0.106
    ax_d = fig.add_axes([0.168, crop_y0, crop_w_f, crop_h_f])
    ax_e = fig.add_axes([0.642, crop_y0, crop_w_f, crop_h_f])

    meta_d = draw_gds_polygons(ax_d, GDS_CROPS_DIR / 'crop_dense_polys.json', scale_um=2.0)
    meta_e = draw_gds_polygons(ax_e, GDS_CROPS_DIR / 'crop_deleted_polys.json', scale_um=2.0)

    ax_d.set_xlabel('X (µm)', fontsize=6.6, labelpad=1.2, color=INK)
    ax_d.set_ylabel('Y (µm)', fontsize=6.6, labelpad=1.5, color=INK)
    ax_e.set_xlabel('X (µm)', fontsize=6.6, labelpad=1.2, color=INK)
    ax_e.set_ylabel('Y (µm)', fontsize=6.6, labelpad=1.5, color=INK)

    ax_d.set_title(
        f'(d) Dense Bitcell Layout (Chess b0, {meta_d["bbox_um"]["width"]:.1f}x{meta_d["bbox_um"]["height"]:.1f} µm)\n'
        f'{meta_d["nmos_count"]} / {meta_d["total_bitcells"]} NMOS ({fmt_hu(meta_d["p0_pct"], 1)}%)',
        fontsize=6.7, fontweight='bold', color=NAVY, pad=3.2, linespacing=1.18,
    )
    ax_e.set_title(
        f'(e) Transistor-Deleted QAT (Driving b1, {meta_e["bbox_um"]["width"]:.1f}x{meta_e["bbox_um"]["height"]:.1f} µm)\n'
        f'{meta_e["nmos_count"]} / {meta_e["total_bitcells"]} NMOS ({meta_e["p0_pct"]:.2f}%, '
        f'{fmt_hu(meta_e["deleted_pct"], 1)}% omitted)',
        fontsize=6.7, fontweight='bold', color=CRIMSON, pad=3.2, linespacing=1.18,
    )

    if b1_rect_anchor is not None:
        con = ConnectionPatch(
            xyA=b1_rect_anchor, coordsA=ax_top_list[1].transData,
            xyB=(0.12, 1.18), coordsB=ax_e.transAxes,
            color=CRIMSON, ls='--', lw=1.05, alpha=0.85,
            arrowstyle='->', mutation_scale=8.5,
            connectionstyle='arc3,rad=-0.06',
        )
        fig.add_artist(con)

    fig.legend(
        handles=gds_legend_handles(),
        loc='lower center',
        bbox_to_anchor=(0.50, 0.008),
        ncol=8,
        frameon=False,
        fontsize=6.2,
        handlelength=1.1,
        handleheight=0.72,
        columnspacing=0.92,
        handletextpad=0.32,
    )

    return save_fig(fig, 'fig6_silicon_dies_and_crops.pdf')


# ---------------------------------------------------------------------------
# Figure 7: True SAIF 3-Domain Energy Waterfalls & Cross-Platform Comparison
# ---------------------------------------------------------------------------
def make_fig7(data: dict) -> Path:
    fc = data['full_chip_signoff']
    wf = fc['three_domain_saif_waterfalls']['domains']
    plat = fc['desktop_platform_baselines']['models']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.78),
                                   gridspec_kw={'width_ratios': [1.34, 1.00]})
    fig.subplots_adjust(left=0.066, right=0.988, top=0.73, bottom=0.22, wspace=0.22)

    # --- Panel (a): True SAIF-Annotated 3-Domain 5.0 V Waterfalls ---
    # Positions with clear visual grouping across Driving (4 bars), Chess (3 bars), Language (3 bars)
    bar_specs = [
        # (xpos, domain, key, short_label)
        (0.0, 'driving',  'raw_icg',      'Raw\n+ICG'),
        (0.9, 'driving',  'lossless_icg', 'Lossl.\n+ICG'),
        (1.8, 'driving',  'qat_ungated',  'QAT\nno ICG'),
        (2.7, 'driving',  'qat_icg',      'QAT\n+ICG'),
        (4.1, 'chess',    'raw_icg',      'Raw\n+ICG'),
        (5.0, 'chess',    'lossless_icg', 'Lossl.\n+ICG'),
        (5.9, 'chess',    'qat_icg',      'QAT\n+ICG'),
        (7.3, 'language', 'raw_icg',      'Raw\n+ICG'),
        (8.2, 'language', 'lossless_icg', 'Lossl.\n+ICG'),
        (9.1, 'language', 'qat_icg',      'QAT\n+ICG'),
    ]

    xs = np.array([b[0] for b in bar_specs])
    top_v = np.array([wf[b[1]][b[2]]['energy_5v_uj']['top_logic'] for b in bar_specs])
    per_v = np.array([wf[b[1]][b[2]]['energy_5v_uj']['bank_periph'] for b in bar_specs])
    rom_v = np.array([wf[b[1]][b[2]]['energy_5v_uj']['rom_array'] for b in bar_specs])
    srm_v = np.array([wf[b[1]][b[2]]['energy_5v_uj']['sram'] for b in bar_specs])
    tot_v = top_v + per_v + rom_v + srm_v

    bw = 0.66
    ax1.bar(xs, top_v, bw, color=NAVY, label='Top Logic', zorder=3)
    ax1.bar(xs, per_v, bw, bottom=top_v, color=ORANGE, label='Bank Periph', zorder=3)
    ax1.bar(xs, rom_v, bw, bottom=top_v + per_v, color=TEAL, label='ROM Array', zorder=3)
    ax1.bar(xs, srm_v, bw, bottom=top_v + per_v + rom_v, color=LIGHT_SLATE, label='SRAM', zorder=3)

    for i, (xp, tv) in enumerate(zip(xs, tot_v)):
        is_qat_icg = bar_specs[i][2] == 'qat_icg'
        ax1.text(xp, tv + 7.5, fmt_hu(float(tv), 1), ha='center', va='bottom',
                 fontsize=5.55, fontweight='bold' if is_qat_icg else 'normal',
                 color=TEAL if is_qat_icg else INK)

    # Subtle group dividers and domain headers + savings callout badges
    ax1.axvline(3.4, color='#CBD5E1', ls='--', lw=0.8, zorder=1)
    ax1.axvline(6.6, color='#CBD5E1', ls='--', lw=0.8, zorder=1)

    group_meta = [
        (1.35, 'Driving',  wf['driving']['summary']),
        (5.00, 'Chess',    wf['chess']['summary']),
        (8.20, 'Language', wf['language']['summary']),
    ]
    for cx, gname, sm in group_meta:
        tot_drop = sm['total_5v_raw_to_qat_pct']
        comb_drop = sm['mac_toggle_comparison']['qat_vs_lossless_comb_delta_pct']
        e3_qat = sm['qat_3v3_uj']
        ax1.text(cx, 598,
                 f'{gname}: {tot_drop:.1f}% total\nComb {comb_drop:.1f}%\n3.3V: {e3_qat:.1f} µJ',
                 ha='center', va='top', fontsize=5.0, fontweight='bold', color=NAVY,
                 linespacing=1.16,
                 bbox=dict(boxstyle='round,pad=0.20', fc='#F8FAFC', ec='#CBD5E1', lw=0.55, alpha=0.96),
                 zorder=6)

    ax1.set_xticks(xs)
    ax1.set_xticklabels([b[3] for b in bar_specs], fontsize=5.35, linespacing=1.08)
    ax1.set_xlim(-0.55, 9.65)
    ax1.set_ylim(0, 616)
    ax1.set_ylabel('Energy / Step (µJ, 5.0 V SAIF)')
    ax1.set_title('(a) SAIF-Annotated 3-Domain Full-Chip Waterfalls', pad=26, fontsize=7.6, color=NAVY)
    ax1.legend(loc='upper center', bbox_to_anchor=(0.50, 1.18), ncol=4, frameon=False,
               fontsize=5.5, columnspacing=0.80, handlelength=0.95, handletextpad=0.26)
    clean_ax(ax1, grid_axis='y')

    # --- Panel (b): Cross-Platform Energy per Inference (log scale) ---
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
        wf['chess']['summary']['qat_5v_uj'],
        wf['driving']['summary']['qat_5v_uj'],
        wf['language']['summary']['qat_5v_uj'],
    ]
    asic3 = [
        wf['chess']['summary']['qat_3v3_uj'],
        wf['driving']['summary']['qat_3v3_uj'],
        wf['language']['summary']['qat_3v3_uj'],
    ]
    gpu1k = [
        plat['chess-gf180']['gpu_1024stream_uj_per_step'],
        plat['driving-gf180-qat']['gpu_1024stream_uj_per_step'],
        plat['mingru6-gf180']['gpu_1024stream_uj_per_step'],
    ]

    xb = np.arange(len(doms_b))
    bw_b = 0.162
    series = [
        (-2, gpu1,  CRIMSON,     None,  'RTX 3090 B=1'),
        (-1, cpu1,  ORANGE,      None,  'i7-12700KF 1c'),
        (0,  asic5, NAVY,        None,  'GF180 5V QAT'),
        (1,  asic3, TEAL,        None,  'GF180 3.3V QAT'),
        (2,  gpu1k, LIGHT_SLATE, '///', 'RTX 3090 B=1024'),
    ]
    for off, vals, col, hatch, lbl in series:
        bars = ax2.bar(xb + off * bw_b, vals, bw_b * 0.88, color=col,
                       edgecolor=INK if hatch else 'none',
                       linewidth=0.45 if hatch else 0.0, hatch=hatch, label=lbl, zorder=3)
        for bi, (bar, v) in enumerate(zip(bars, vals)):
            txt = f'{fmt_hu(v / 1000.0, 1)}k' if v >= 1000 else fmt_hu(v, 0)
            if off == -1 and bi == 1:
                txt += '*'
            ax2.text(bar.get_x() + bar.get_width() / 2, v * 1.16, txt,
                     ha='center', va='bottom', fontsize=5.3, color=INK,
                     fontweight='bold' if off in (0, 1) else 'normal', rotation=90)

    ax2.set_yscale('log')
    ax2.set_ylim(22, 46000)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(doms_b, fontsize=7.0)
    ax2.set_ylabel('Energy / Step (µJ, log)')
    ax2.set_title('(b) Cross-Platform Energy per Step', pad=26, fontsize=7.6, color=NAVY)
    ax2.legend(loc='upper center', bbox_to_anchor=(0.48, 1.22), ncol=3, frameon=False,
               fontsize=4.95, columnspacing=0.48, handlelength=0.88, handletextpad=0.20)
    ax2.text(0.99, -0.24, '*Matched-topology Driving CPU baseline (420.5 µJ)',
             transform=ax2.transAxes, fontsize=5.35, color=SLATE, ha='right', style='italic')
    clean_ax(ax2, grid_axis='y')

    return save_fig(fig, 'fig7_system_energy.pdf')


def main() -> None:
    apply_style()
    data = json.loads(MASTER_PATH.read_text())
    outs = [
        make_fig1(),
        make_fig2(data),
        make_fig3(data),
        make_fig4(data),
        make_fig5(data),
        make_fig6(data),
        make_fig7(data),
    ]
    for p in outs:
        print(f'Generated {p.relative_to(ROOT)} ({p.stat().st_size:,} bytes)')


if __name__ == '__main__':
    main()
