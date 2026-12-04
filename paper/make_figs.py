#!/usr/bin/env python3
"""Generate all 6 IEEE/ICCAD-grade vector PDF figures for Paper 1 (PER-5).

Reads verified measured/extracted data from:
  - out/paper1_data/paper1_metrics.json
  - out/paper1_v2/resnet20_qat.json
  - out/paper1_v2/resnet20_ant1_rows.json
  - out/paper1_v2/gds_crops/crop_*_polys.json
  - boards/*-die.png

Produces 6 deterministic vector PDFs in paper/figs/.
"""
from __future__ import annotations

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle, ConnectionPatch, Polygon, Rectangle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / 'out/paper1_data/paper1_metrics.json'
RESNET_PATH = ROOT / 'out/paper1_v2/resnet20_qat.json'
RESNET_ANT1_PATH = ROOT / 'out/paper1_v2/resnet20_ant1_rows.json'
GDS_CROPS_DIR = ROOT / 'out/paper1_v2/gds_crops'
OUT_DIR = ROOT / 'paper/figs'

# Restrained IEEE / JSSC academic palette
NAVY = '#1B365D'
TEAL = '#00796B'
ORANGE = '#C85A17'
CRIMSON = '#B2182B'
SLATE = '#4A5568'
GOLD = '#D4A017'
LIGHT_SLATE = '#94A3B8'
PALE_RED = '#FDECEC'
PALE_TEAL = '#E6F4F1'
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
        'axes.titlesize': 8.4,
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

    # Crisp clean scale bar in bottom-right corner
    sb_pad_x = 0.55
    sb_pad_y = 0.55
    sb_x1 = w_um - sb_pad_x
    sb_x0 = sb_x1 - scale_um
    sb_y = sb_pad_y
    box_h = max(1.18, h_um * 0.095)
    ax.add_patch(Rectangle(
        (sb_x0 - 0.35, sb_y - 0.22),
        scale_um + 0.70,
        box_h,
        facecolor='white',
        edgecolor='#475569',
        linewidth=0.55,
        alpha=0.94,
        zorder=20,
    ))
    ax.plot([sb_x0, sb_x1], [sb_y + 0.14, sb_y + 0.14], color='#111111', lw=1.6,
            solid_capstyle='butt', zorder=21)
    ax.plot([sb_x0, sb_x0], [sb_y + 0.03, sb_y + 0.25], color='#111111', lw=0.9, zorder=21)
    ax.plot([sb_x1, sb_x1], [sb_y + 0.03, sb_y + 0.25], color='#111111', lw=0.9, zorder=21)
    ax.text((sb_x0 + sb_x1) / 2, sb_y + 0.32, f'{scale_um:g} µm', ha='center', va='bottom',
            fontsize=6.3, fontweight='bold', color='#111111', zorder=21)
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
def draw_pmos(ax, x_chan: float, y_mid: float, h: float = 0.54, w: float = 0.36,
              color: str = NAVY) -> dict:
    """Draw a standard IEEE PMOS symbol oriented vertically (gate on left)."""
    lw = 1.0
    x_gate = x_chan - 0.15
    y_top = y_mid + h / 2
    y_bot = y_mid - h / 2
    x_sd = x_chan + w

    ax.plot([x_chan, x_chan], [y_bot - 0.04, y_top + 0.04], color=color, lw=lw + 0.25)
    ax.plot([x_gate, x_gate], [y_bot + 0.03, y_top - 0.03], color=color, lw=lw)
    ax.plot([x_chan, x_sd], [y_top, y_top], color=color, lw=lw)
    ax.plot([x_chan, x_sd], [y_bot, y_bot], color=color, lw=lw)

    r_bub = 0.09
    ax.add_patch(Circle((x_gate - r_bub, y_mid), r_bub, facecolor='white',
                        edgecolor=color, lw=0.9, zorder=5))
    return dict(gate=(x_gate - 2 * r_bub, y_mid), top=(x_sd, y_top), bot=(x_sd, y_bot))


def draw_gnd(ax, x: float, y: float, color: str = CRIMSON) -> None:
    """Draw a crisp 3-bar VSS ground symbol hanging from (x, y)."""
    ax.plot([x, x], [y, y - 0.14], color=color, lw=0.9)
    ax.plot([x - 0.21, x + 0.21], [y - 0.14, y - 0.14], color=color, lw=0.95)
    ax.plot([x - 0.13, x + 0.13], [y - 0.23, y - 0.23], color=color, lw=0.85)
    ax.plot([x - 0.05, x + 0.05], [y - 0.32, y - 0.32], color=color, lw=0.75)


# ---------------------------------------------------------------------------
# Figure 1: 1T NOR Bitline Schematic + Real Silicon Segmented Poly2 Layout
# ---------------------------------------------------------------------------
def make_fig1() -> Path:
    fig = plt.figure(figsize=(7.16, 2.65))

    # Synchronized top titles across both panels
    fig.text(0.235, 0.968, '(a) 1T NOR Bitline Schematic & sym3 Codebook',
             fontsize=8.0, fontweight='bold', color=NAVY, ha='center', va='top')
    fig.text(0.742, 0.968, '(b) Physical GDSII 16-Column Segmented Poly2 Layout',
             fontsize=8.0, fontweight='bold', color=NAVY, ha='center', va='top')

    # --- Panel (a): Left ~46% width ---
    ax_a = fig.add_axes([0.008, 0.02, 0.452, 0.90])
    ax_a.set_xlim(0, 10.0)
    ax_a.set_ylim(0, 10.0)
    ax_a.axis('off')

    x_bl = 3.12
    x_chan = 2.50

    # VDD rail + 4x PMOS precharge
    ax_a.plot([2.62, 3.62], [9.40, 9.40], color=NAVY, lw=1.55)
    ax_a.text(3.12, 9.52, 'VDD', fontsize=6.3, fontweight='bold', color=NAVY, ha='center', va='bottom')
    pm = draw_pmos(ax_a, x_bl - 0.36, 8.76, h=0.54, w=0.36, color=NAVY)
    ax_a.plot([x_bl, x_bl], [pm['top'][1], 9.40], color=NAVY, lw=1.0)
    ax_a.plot([1.35, pm['gate'][0]], [pm['gate'][1], pm['gate'][1]], color=NAVY, lw=0.95)
    ax_a.text(1.26, pm['gate'][1], 'PRE_B', fontsize=6.0, fontweight='bold', color=NAVY,
              ha='right', va='center')
    ax_a.text(3.45, 8.76, '4× PMOS precharge', fontsize=6.2, color=NAVY, ha='left', va='center')

    # Vertical Metal2 Bitline BL
    y_bl_top = pm['bot'][1]
    y_bl_bot = 3.70
    ax_a.plot([x_bl, x_bl], [5.24, y_bl_top], color=NAVY, lw=1.45, zorder=3)
    ax_a.plot([x_bl, x_bl], [y_bl_bot, 4.70], color=NAVY, lw=1.45, zorder=3)
    for yd in (5.10, 4.97, 4.84):
        ax_a.plot([x_bl], [yd], 'o', color=NAVY, ms=1.4, zorder=4)
    ax_a.text(x_bl + 0.18, 8.02, 'BL (Metal2)', fontsize=6.0, fontweight='bold', color=NAVY,
              ha='left', va='center')

    def draw_pulldown_cell(y_mid: float, wl_name: str, bit_lbl: str, present: bool, note: str) -> None:
        h = 0.50
        y_t = y_mid + h / 2
        y_b = y_mid - h / 2
        x_g = x_chan - 0.15
        ax_a.text(0.04, y_mid + 0.05, wl_name, fontsize=6.0, fontweight='bold', color=ORANGE,
                  ha='left', va='bottom')
        ax_a.text(0.04, y_mid - 0.07, bit_lbl, fontsize=5.5,
                  color=CRIMSON if present else TEAL, ha='left', va='top')
        if present:
            ax_a.plot([1.22, x_g], [y_mid, y_mid], color=ORANGE, lw=1.0)
            ax_a.plot([x_g, x_g], [y_b + 0.03, y_t - 0.03], color=CRIMSON, lw=1.0)
            ax_a.plot([x_chan, x_chan], [y_b - 0.04, y_t + 0.04], color=CRIMSON, lw=1.2)
            ax_a.plot([x_chan, x_bl], [y_t, y_t], color=CRIMSON, lw=1.0)
            ax_a.plot([x_bl], [y_t], 'o', color=NAVY, ms=2.6, zorder=5)
            x_src = x_chan + 0.28
            ax_a.plot([x_chan, x_src], [y_b, y_b], color=CRIMSON, lw=1.0)
            draw_gnd(ax_a, x_src, y_b, color=CRIMSON)
            if note:
                ax_a.text(x_bl + 0.22, y_mid, note, fontsize=6.0, color=CRIMSON,
                          ha='left', va='center')
        else:
            ax_a.plot([1.22, x_g - 0.06], [y_mid, y_mid], color=ORANGE, lw=1.0, ls='--')
            ax_a.add_patch(Rectangle((x_g - 0.04, y_b - 0.08), 0.56, h + 0.16,
                                     facecolor=PALE_TEAL, edgecolor=TEAL,
                                     ls='--', lw=0.75, zorder=2))
            ax_a.text(x_g + 0.24, y_mid, 'open', fontsize=5.2, color=TEAL,
                      ha='center', va='center', style='italic')
            if note:
                ax_a.text(x_bl + 0.22, y_mid, note, fontsize=6.0, color=TEAL,
                          ha='left', va='center', fontweight='bold')

    draw_pulldown_cell(7.24, 'WL[0]', 'bit = 0', True, '+$C_d$, pulls BL low')
    draw_pulldown_cell(5.96, 'WL[1]', 'bit = 1', False, 'NMOS omitted (0 $C_d$, 0 discharge)')
    draw_pulldown_cell(4.18, 'WL[R-1]', 'bit = 0', True, 'NMOS pull-down to VSS')

    # Bottom readout chain: BL -> triangle sense buffer -> D-FF -> 3-to-3 sym3 LUT -> w
    y_ro = 3.24
    ax_a.plot([x_bl, x_bl, 3.76], [y_bl_bot, y_ro, y_ro], color=NAVY, lw=1.15)
    tri = Polygon([[3.76, y_ro + 0.30], [3.76, y_ro - 0.30], [4.32, y_ro]],
                  closed=True, facecolor='#F8FAFC', edgecolor=NAVY, lw=0.95, zorder=4)
    ax_a.add_patch(tri)
    ax_a.text(3.96, y_ro - 0.42, 'Sense', fontsize=5.3, color=SLATE, ha='center', va='top')
    ax_a.plot([4.32, 4.72], [y_ro, y_ro], color=NAVY, lw=1.0)

    dff_x, dff_w, dff_h = 4.72, 0.94, 0.66
    ax_a.add_patch(Rectangle((dff_x, y_ro - dff_h / 2), dff_w, dff_h,
                             facecolor='#F8FAFC', edgecolor=NAVY, lw=0.95, zorder=4))
    ax_a.text(dff_x + dff_w / 2, y_ro + 0.04, 'D-FF', fontsize=5.9, fontweight='bold',
              color=NAVY, ha='center', va='center', zorder=5)
    ax_a.add_patch(Polygon([[dff_x + 0.37, y_ro - dff_h / 2],
                            [dff_x + 0.57, y_ro - dff_h / 2],
                            [dff_x + 0.47, y_ro - dff_h / 2 + 0.14]],
                           closed=True, facecolor='white', edgecolor=NAVY, lw=0.7, zorder=5))
    ax_a.plot([dff_x + dff_w, 6.06], [y_ro, y_ro], color=NAVY, lw=1.0)

    lut_x, lut_w, lut_h = 6.06, 2.76, 0.66
    ax_a.add_patch(Rectangle((lut_x, y_ro - lut_h / 2), lut_w, lut_h,
                             facecolor=PALE_TEAL, edgecolor=TEAL, lw=0.95, zorder=4))
    ax_a.text(lut_x + lut_w / 2, y_ro, '3-to-3 sym3 LUT', fontsize=5.8, fontweight='bold',
              color=TEAL, ha='center', va='center', zorder=5)
    ax_a.annotate('', xy=(9.52, y_ro), xytext=(lut_x + lut_w, y_ro),
                  arrowprops=dict(arrowstyle='->', color=NAVY, lw=1.05))
    ax_a.text(9.64, y_ro, 'w', fontsize=7.0, fontweight='bold', style='italic',
              color=NAVY, ha='left', va='center')

    # Compact minimalist 4-row sym3 codebook table (booktabs style)
    y_hdr = 2.22
    ax_a.plot([0.10, 9.88], [y_hdr + 0.22, y_hdr + 0.22], color=NAVY, lw=0.95)
    ax_a.plot([0.10, 9.88], [y_hdr - 0.22, y_hdr - 0.22], color='#94A3B8', lw=0.65)
    ax_a.plot([0.10, 9.88], [0.16, 0.16], color=NAVY, lw=0.95)

    cols_x = [0.20, 3.65, 6.95, 9.78]
    ax_a.text(cols_x[0], y_hdr, 'Weight w', fontsize=5.8, fontweight='bold', color=NAVY, va='center')
    ax_a.text(cols_x[1], y_hdr, "Raw 2's-comp", fontsize=5.8, fontweight='bold', color=CRIMSON, ha='center', va='center')
    ax_a.text(cols_x[2], y_hdr, 'sym3 code', fontsize=5.8, fontweight='bold', color=TEAL, ha='center', va='center')
    ax_a.text(cols_x[3], y_hdr, 'NMOS', fontsize=5.8, fontweight='bold', color=NAVY, ha='right', va='center')

    table_rows = [
        ('w = 0',    '000 (3T)',    '111',         '0T', TEAL,    True),
        ('±1, -2',   '001,111,110', '101,110,011', '1T', NAVY,    False),
        ('+2, ±3',   '010,011,101', '001,010,100', '2T', SLATE,   False),
        ('w = -4',   '100 (2T)',    '000',         '3T', CRIMSON, False),
    ]
    ys_t = [1.74, 1.29, 0.84, 0.39]
    for (w_s, raw_s, s3_s, nt_s, col, hi), yt in zip(table_rows, ys_t):
        if hi:
            ax_a.add_patch(Rectangle((0.10, yt - 0.21), 9.78, 0.43,
                                     facecolor=PALE_TEAL, edgecolor='none', zorder=0))
        fw = 'bold' if hi else 'normal'
        ax_a.text(cols_x[0], yt, w_s, fontsize=5.8, fontweight=fw, color=col, va='center')
        ax_a.text(cols_x[1], yt, raw_s, fontsize=5.6, fontweight=fw,
                  color=CRIMSON if hi else SLATE, ha='center', va='center')
        ax_a.text(cols_x[2], yt, s3_s, fontsize=5.6, fontweight=fw, color=col, ha='center', va='center')
        ax_a.text(cols_x[3], yt, nt_s, fontsize=5.9, fontweight='bold', color=col, ha='right', va='center')

    # --- Panel (b): Physical GDSII 16-Column Segmented Poly2 Layout ---
    # Exact physical aspect ratio 27.98 / 14.72 = 1.9008 -> width 0.455*7.16 = 3.258 in -> h = 1.714 in (0.647)
    ax_b = fig.add_axes([0.525, 0.175, 0.460, 0.645])
    meta = draw_gds_polygons(ax_b, GDS_CROPS_DIR / 'crop_poly2_seg_polys.json', scale_um=5.0)
    w_um = meta['bbox_um']['width']
    h_um = meta['bbox_um']['height']
    tap_r = meta['landmarks']['tap_x_local_um'][1]
    st_l = meta['landmarks']['stitch_x_local_um'][0]

    ax_b.set_xlabel('X (µm)', fontsize=6.9, labelpad=1.2, color=INK)
    ax_b.set_ylabel('Y (µm)', fontsize=6.9, labelpad=1.5, color=INK)

    ax_b.axvline(tap_r, color='#334155', ls='--', lw=0.85, alpha=0.85, zorder=15)

    # Crisp 2-line block headers cleanly separated above silicon frame
    ax_b.text(tap_r / 2, h_um + 0.28,
              f"Block {meta['left_block_idx']}: {meta['left_block_nmos']} NMOS\n8/9 active Poly2 + stitch",
              ha='center', va='bottom', fontsize=5.9, fontweight='bold', color='#7B241C',
              linespacing=1.12, clip_on=False)
    ax_b.text((tap_r + w_um) / 2, h_um + 0.28,
              f"Block {meta['right_block_idx']}: {meta['right_block_nmos']} NMOS\n6/9 all-1 omitted (ANT.1 ≤ 23.74)",
              ha='center', va='bottom', fontsize=5.9, fontweight='bold', color=TEAL,
              linespacing=1.12, clip_on=False)

    ax_b.annotate('M3→Poly2 stitch',
                  xy=(st_l - 0.05, 12.28), xytext=(10.9, 13.80),
                  ha='center', va='center', fontsize=5.9, fontweight='bold', color='#6E2C00',
                  bbox=dict(boxstyle='square,pad=0.12', fc='white', ec='none', alpha=0.88),
                  arrowprops=dict(arrowstyle='->', color='#6E2C00', lw=0.9, shrinkA=1, shrinkB=2),
                  zorder=22)

    ax_b.annotate('Poly2 & stitch\nomitted (all-1 row)',
                  xy=(22.4, 8.88), xytext=(22.4, 7.05),
                  ha='center', va='center', fontsize=5.8, fontweight='bold', color=TEAL,
                  linespacing=1.12,
                  bbox=dict(boxstyle='square,pad=0.12', fc='white', ec='none', alpha=0.90),
                  arrowprops=dict(arrowstyle='->', color=TEAL, lw=0.9, shrinkA=1, shrinkB=2),
                  zorder=22)

    fig.legend(
        handles=gds_legend_handles(),
        loc='lower center',
        bbox_to_anchor=(0.745, 0.008),
        ncol=8,
        frameon=False,
        fontsize=5.6,
        handlelength=0.90,
        handleheight=0.68,
        columnspacing=0.60,
        handletextpad=0.25,
    )

    return save_fig(fig, 'fig1_circuit_layout.pdf')


# ---------------------------------------------------------------------------
# Figure 2: Superlinear BSIM3 Bitline Energy & Precharge Scaling
# ---------------------------------------------------------------------------
def make_fig2(data: dict) -> Path:
    bsim = data['bsim3_scaling']
    fits = bsim['fits']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.40))
    fig.subplots_adjust(left=0.078, right=0.985, top=0.77, bottom=0.18, wspace=0.26)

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
            ys_pre = [p['ss_t_pre90_ns'] for p in pts]

            e_curve = p0_dense * (c0 + cw * r + p0_dense * r * cd) * v2
            ax1.plot(p0_dense, e_curve, linestyle=ls, color=col, lw=1.1, alpha=0.92)
            ax1.plot(xs, ys_e, linestyle='none', marker=mk, color=col, ms=3.8,
                     markerfacecolor=col if mfc_mode == 'filled' else 'white',
                     markeredgewidth=0.9, zorder=4)

            ax2.plot(xs, ys_pre, linestyle=ls, marker=mk, color=col, lw=1.1, ms=3.8,
                     markerfacecolor=col if mfc_mode == 'filled' else 'white',
                     markeredgewidth=0.9, zorder=4)

    # Panel (a) formatting
    ax1.set_yscale('log')
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(14, 28000)
    ax1.set_xlabel('Bitline NMOS Occupancy $p_0$')
    ax1.set_ylabel('Expected Energy $E_{\\mathrm{BL}} \\cdot p_0$ (fJ, tt)')
    ax1.set_title('(a) Superlinear BSIM3 Bitline Energy Scaling', pad=5, color=NAVY)
    clean_ax(ax1)

    f5, f3 = fits['5p0'], fits['3p3']
    fit_txt = (
        f'$p_0(C_0 + C_w R + p_0 R C_d)V_{{\\mathrm{{DD}}}}^2$\n'
        f'5.0 V: $R^2$={f5["r2_expected"]:.4f}, RMS {f5["rms_rel_err_pct"]:.2f}%\n'
        f'3.3 V: $R^2$={f3["r2_expected"]:.4f}, RMS {f3["rms_rel_err_pct"]:.2f}%'
    )
    ax1.text(0.97, 0.05, fit_txt, transform=ax1.transAxes, fontsize=6.0,
             ha='right', va='bottom', color=NAVY, linespacing=1.22,
             bbox=dict(boxstyle='square,pad=0.14', facecolor='white', edgecolor='none', alpha=0.88),
             zorder=6)

    ax1.annotate('44.1× (R=512, 5 V)', xy=(0.0625, 200.0), xytext=(0.04, 6400),
                 fontsize=6.3, fontweight='bold', color=ORANGE, ha='left',
                 arrowprops=dict(arrowstyle='->', color=ORANGE, lw=0.85, connectionstyle='arc3,rad=0.14'))

    # Panel (b) formatting
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0, 24.5)
    ax2.set_xlabel('Bitline NMOS Occupancy $p_0$')
    ax2.set_ylabel('Precharge $t_{\\mathrm{pre90}}$ (ns, ss 125 °C)')
    ax2.set_title('(b) Worst-Case Precharge Time vs. Occupancy', pad=5, color=NAVY)
    clean_ax(ax2)

    ax2.axhspan(16.7, 24.5, color=PALE_RED, alpha=0.65, zorder=0)
    ax2.axhline(16.7, color=CRIMSON, linestyle=':', lw=1.0, zorder=2)
    ax2.axhline(10.0, color=NAVY, linestyle=':', lw=1.0, zorder=2)
    ax2.text(0.03, 17.30, '30 MHz (16.7 ns)', fontsize=6.1, color=CRIMSON, fontweight='bold')
    ax2.text(0.68, 10.45, '50 MHz (10.0 ns)', fontsize=6.0, color=NAVY, ha='center', fontweight='bold')

    ax2.annotate('R=1024 5 V fails 30 MHz: 21.6 ns',
                 xy=(0.9375, 21.6), xytext=(0.43, 21.7),
                 fontsize=6.1, fontweight='bold', color=CRIMSON, ha='center', va='center',
                 arrowprops=dict(arrowstyle='->', color=CRIMSON, lw=0.9))
    ax2.annotate('QAT + coding:\n7.8 ns (50 MHz)',
                 xy=(0.125, 7.80), xytext=(0.03, 12.8),
                 fontsize=6.1, fontweight='bold', color=NAVY, linespacing=1.15,
                 bbox=dict(boxstyle='square,pad=0.10', facecolor='white', edgecolor='none', alpha=0.85),
                 arrowprops=dict(arrowstyle='->', color=NAVY, lw=0.85, connectionstyle='arc3,rad=-0.12'),
                 zorder=6)

    handles = [
        plt.Line2D([], [], color=r_colors[r], marker=r_markers[r], ms=4.2, lw=1.2, label=f'R={r}')
        for r in r_vals
    ] + [
        plt.Line2D([], [], color=INK, ls='-', marker='o', mfc=INK, ms=3.9, lw=1.15, label='5.0 V (solid)'),
        plt.Line2D([], [], color=INK, ls='--', marker='o', mfc='white', ms=3.9, lw=1.15, label='3.3 V (dashed)'),
    ]
    fig.legend(handles=handles, loc='upper center', ncol=6, frameon=False,
               bbox_to_anchor=(0.52, 0.992), handlelength=1.6, columnspacing=1.05, handletextpad=0.4)

    return save_fig(fig, 'fig2_bsim3_scaling.pdf')


# ---------------------------------------------------------------------------
# Figure 3: 4-Domain QAT Pareto (Chess, Language, Driving, CIFAR-10 ResNet-20)
# ---------------------------------------------------------------------------
def make_fig3(data: dict, resnet: dict) -> Path:
    qp = data['qat_pareto']
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 3.55))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.865, bottom=0.11, wspace=0.25, hspace=0.34)
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    specs = [
        (ax_a, 'chess',    '(a) Chess (4.10 Mb)',    'Top-1 Move Acc. (%)',  (27.0, 30.25), (300, 5250)),
        (ax_b, 'language', '(b) Language (4.13 Mb)', 'Held-Out bpb',         (1.046, 1.095), (300, 5250)),
        (ax_c, 'driving',  '(c) Driving (4.12 Mb)',  'Trajectory MAE (cm)',  (47.0, 54.0),  (0, 6650)),
    ]

    for ax, dom, title, ylabel, ylim, xlim in specs:
        info = qp[dom]
        pts = info['points']
        lb = info['lossless_lam0_baselines']
        sweet = info['sweet_spot_lambda']

        x_raw = [p['raw']['5p0']['e_arr_fj'] for p in pts]
        y_q = [p['quality']['value'] for p in pts]
        x_auto = [p['auto']['5p0']['e_arr_fj'] for p in pts]

        ax.plot(x_raw, y_q, color=CRIMSON, ls='--', lw=1.25, marker='o', ms=3.8,
                mfc='white', mew=0.95, zorder=3)
        ax.plot(x_auto, y_q, color=NAVY, ls='-', lw=1.45, marker='o', ms=3.9,
                mfc=NAVY, mec=NAVY, mew=0.7, zorder=4)

        y0 = y_q[0]
        ax.axhline(y0, color=LIGHT_SLATE, ls=':', lw=0.75, zorder=1)
        ax.plot(lb['raw']['5p0']['e_arr_fj'], y0, marker='s', ms=4.8, color=CRIMSON, mec='white', mew=0.45, zorder=5)
        ax.plot(lb['col_inv']['5p0']['e_arr_fj'], y0, marker='^', ms=5.0, color=ORANGE, mec='white', mew=0.45, zorder=5)

        sp = next(p for p in pts if abs(p['lambda_reg'] - sweet) < 1e-9)
        sx = sp['auto']['5p0']['e_arr_fj']
        sy = sp['quality']['value']
        sratio = sp['auto']['5p0']['energy_ratio_vs_lam0_raw']
        ax.plot(sx, sy, marker='*', ms=9.5, color=GOLD, mec=NAVY, mew=0.75, zorder=6)

        raw_inc_pct = round((x_raw[-1] / x_raw[0] - 1.0) * 100.0)

        if dom == 'chess':
            ax.annotate(f'λ=0.75 ({sratio:.2f}×)', xy=(sx, sy), xytext=(1750, 29.85),
                        fontsize=6.4, fontweight='bold', color=NAVY, va='center',
                        arrowprops=dict(arrowstyle='->', color=NAVY, lw=0.8))
            ax.annotate(f'+{raw_inc_pct}% worse', xy=(x_raw[-1], y_q[-1]), xytext=(3750, 27.70),
                        fontsize=6.2, fontweight='bold', color=CRIMSON, ha='center',
                        arrowprops=dict(arrowstyle='->', color=CRIMSON, lw=0.8))
            ax.text(0.03, 0.06, '↑ better', transform=ax.transAxes, fontsize=6.2, color=TEAL, fontweight='bold')
        elif dom == 'language':
            ax.annotate(f'λ=0.50 ({sratio:.2f}×)', xy=(sx, sy), xytext=(1550, 1.0505),
                        fontsize=6.4, fontweight='bold', color=NAVY, va='center',
                        arrowprops=dict(arrowstyle='->', color=NAVY, lw=0.8))
            ax.annotate(f'+{raw_inc_pct}% worse', xy=(x_raw[-1], y_q[-1]), xytext=(3600, 1.084),
                        fontsize=6.2, fontweight='bold', color=CRIMSON, ha='center',
                        arrowprops=dict(arrowstyle='->', color=CRIMSON, lw=0.8))
            ax.text(0.97, 0.06, '↓ better', transform=ax.transAxes, fontsize=6.2, color=TEAL,
                    fontweight='bold', ha='right')
        else:
            ax.annotate(f'λ=25 ({sratio:.2f}×)', xy=(sx, sy), xytext=(1250, 48.05),
                        fontsize=6.4, fontweight='bold', color=NAVY, va='center',
                        arrowprops=dict(arrowstyle='->', color=NAVY, lw=0.8))
            ax.annotate(f'+{raw_inc_pct}% worse', xy=(x_raw[-1], y_q[-1]), xytext=(4750, 52.85),
                        fontsize=6.2, fontweight='bold', color=CRIMSON, ha='center',
                        arrowprops=dict(arrowstyle='->', color=CRIMSON, lw=0.8))
            ax.text(0.97, 0.06, '↓ better', transform=ax.transAxes, fontsize=6.2, color=TEAL,
                    fontweight='bold', ha='right')

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=4, color=NAVY)
        clean_ax(ax)

    # Panel (d): CIFAR-10 ResNet-20 (0.81 Mb)
    sw = resnet['sweep_3bit']
    fp32_acc = resnet['fp32_baseline']['test_top1_pct']
    r_x_raw = [r['all_banks']['modes']['none']['5p0']['e_arr_fj'] for r in sw]
    r_x_auto = [r['all_banks']['modes']['auto']['5p0']['e_arr_fj'] for r in sw]
    r_y = [r['exact_int_test_top1_pct'] for r in sw]

    ax_d.plot(r_x_raw, r_y, color=CRIMSON, ls='--', lw=1.25, marker='o', ms=3.8,
              mfc='white', mew=0.95, zorder=3)
    ax_d.plot(r_x_auto, r_y, color=NAVY, ls='-', lw=1.45, marker='o', ms=3.9,
              mfc=NAVY, mec=NAVY, mew=0.7, zorder=4)

    ax_d.axhline(fp32_acc, color=TEAL, ls=':', lw=0.95, zorder=2)
    ax_d.text(5800, fp32_acc + 0.05, f'FP32: {fp32_acc:.2f}%', fontsize=6.1,
              fontweight='bold', color=TEAL, ha='right', va='bottom')
    ax_d.axhline(r_y[0], color=LIGHT_SLATE, ls=':', lw=0.70, zorder=1)

    r0_raw = sw[0]['all_banks']['modes']['none']['5p0']['e_arr_fj']
    r0_col = sw[0]['all_banks']['modes']['col']['5p0']['e_arr_fj']
    ax_d.plot(r0_raw, r_y[0], marker='s', ms=4.8, color=CRIMSON, mec='white', mew=0.45, zorder=5)
    ax_d.plot(r0_col, r_y[0], marker='^', ms=5.0, color=ORANGE, mec='white', mew=0.45, zorder=5)

    p1 = next(r for r in sw if abs(r['lam'] - 1.0) < 1e-9)
    p5 = next(r for r in sw if abs(r['lam'] - 5.0) < 1e-9)
    p1_x = p1['all_banks']['modes']['auto']['5p0']['e_arr_fj']
    p1_y = p1['exact_int_test_top1_pct']
    p1_red = p1['all_banks']['modes']['auto']['5p0']['e_arr_reduction_x_vs_lam0_raw']
    p5_x = p5['all_banks']['modes']['auto']['5p0']['e_arr_fj']
    p5_y = p5['exact_int_test_top1_pct']
    p5_red = p5['all_banks']['modes']['auto']['5p0']['e_arr_reduction_x_vs_lam0_raw']
    r_raw_inc_pct = round((r_x_raw[-1] / r_x_raw[0] - 1.0) * 100.0)

    ax_d.plot(p1_x, p1_y, marker='*', ms=9.5, color=GOLD, mec=NAVY, mew=0.75, zorder=6)
    ax_d.annotate(f'λ=1.0 ({p1_red:.2f}×)', xy=(p1_x, p1_y), xytext=(1580, 91.80),
                  fontsize=6.4, fontweight='bold', color=NAVY, va='center',
                  arrowprops=dict(arrowstyle='->', color=NAVY, lw=0.8))
    ax_d.annotate(f'λ=5.0 ({p5_red:.2f}×)', xy=(p5_x, p5_y), xytext=(1050, 90.82),
                  fontsize=6.1, fontweight='bold', color=SLATE, va='center',
                  arrowprops=dict(arrowstyle='->', color=SLATE, lw=0.75))
    ax_d.annotate(f'+{r_raw_inc_pct}% worse', xy=(r_x_raw[-1], r_y[-1]), xytext=(4150, 90.80),
                  fontsize=6.2, fontweight='bold', color=CRIMSON, ha='center',
                  arrowprops=dict(arrowstyle='->', color=CRIMSON, lw=0.8))
    ax_d.text(0.03, 0.72, '↑ better', transform=ax_d.transAxes, fontsize=6.2, color=TEAL, fontweight='bold')

    ax_d.set_xlim(0, 5950)
    ax_d.set_ylim(90.55, 92.35)
    ax_d.set_ylabel('Exact-Int Top-1 Acc. (%)')
    ax_d.set_title('(d) CIFAR-10 ResNet-20 (0.81 Mb)', pad=4, color=NAVY)
    clean_ax(ax_d)

    ax_c.set_xlabel('5.0 V Array Energy $E_{\\mathrm{arr}}$ (fJ/arr-bit)')
    ax_d.set_xlabel('5.0 V Array Energy $E_{\\mathrm{arr}}$ (fJ/arr-bit)')

    handles = [
        plt.Line2D([], [], color=CRIMSON, ls='--', lw=1.25, marker='o', mfc='white', ms=4.0,
                   label="Raw 2's-comp + QAT"),
        plt.Line2D([], [], color=NAVY, ls='-', lw=1.45, marker='o', mfc=NAVY, ms=4.0,
                   label='sym3 + col_inv + QAT'),
        plt.Line2D([], [], color='none', marker='s', mfc=CRIMSON, mec='white', ms=5.0,
                   label='λ=0 raw'),
        plt.Line2D([], [], color='none', marker='^', mfc=ORANGE, mec='white', ms=5.3,
                   label='+col_inv'),
        plt.Line2D([], [], color='none', marker='*', mfc=GOLD, mec=NAVY, ms=8.4,
                   label='Sweet spot'),
    ]
    fig.legend(handles=handles, loc='upper center', ncol=5, frameon=False,
               bbox_to_anchor=(0.52, 0.992), handlelength=1.55, columnspacing=1.05, handletextpad=0.38)

    return save_fig(fig, 'fig3_qat_pareto.pdf')


# ---------------------------------------------------------------------------
# Figure 4: Empirical Wordline ANT.1 Tail & Open-PDK Area Crossover
# ---------------------------------------------------------------------------
def make_fig4(data: dict, r_ant1: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.40))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.18, wspace=0.28)

    # --- Panel (a): Empirical Wordline ANT.1 CCDF ---
    dq = data['ant1_analysis']['dies']['driving_qat']
    d_cont = np.array(dq['matrix_row_ratios_sorted']['continuous_ant1'], dtype=float)
    d_seg = np.array(dq['matrix_row_ratios_sorted']['segmented_ant1'], dtype=float)
    d_ccdf = (np.arange(len(d_cont), 0, -1) / len(d_cont)) * 100.0

    rn = r_ant1['all_banks']
    r_cont = np.array(rn['continuous_ant1'], dtype=float)
    r_seg = np.array(rn['segmented_ant1'], dtype=float)
    r_ccdf = (np.arange(len(r_cont), 0, -1) / len(r_cont)) * 100.0

    ax1.step(d_cont, d_ccdf, where='post', color=CRIMSON, lw=1.4, label='Driving cont. Poly2')
    ax1.step(r_cont, r_ccdf, where='post', color=ORANGE, lw=1.35, ls='-', label='ResNet-20 cont. Poly2')
    ax1.step(d_seg, d_ccdf, where='post', color=TEAL, lw=1.4, label='Driving 16-col seg.')
    ax1.plot([d_seg[-1], d_seg[-1]], [d_ccdf[-1], 0.015], color=TEAL, lw=1.4)
    ax1.step(r_seg, r_ccdf, where='post', color=NAVY, lw=1.2, ls='--', label='ResNet-20 16-col seg.')
    ax1.plot([r_seg[-1], r_seg[-1]], [r_ccdf[-1], 0.015], color=NAVY, lw=1.2, ls='--')

    ax1.axvspan(200.0, 4500.0, color=PALE_RED, alpha=0.65, zorder=0)
    ax1.axvline(200.0, color=CRIMSON, ls='--', lw=1.0, zorder=3)
    ax1.text(225.0, 6.2, 'GF180 ANT.1\nlimit = 200', fontsize=5.8, fontweight='bold',
             color=CRIMSON, va='center')

    d_vio = dq['matrix_banks_summary']['cont_ant1_vio_rows']
    d_peak = dq['matrix_banks_summary']['peak_cont_ant1_ratio']
    r_vio = rn['cont_viol_rows']
    r_peak = rn['peak_cont_ratio']

    ax1.annotate(f'Driving: {d_vio} rows\n(peak {d_peak:,.0f})',
                 xy=(d_peak, d_ccdf[-1]), xytext=(3980.0, 2.35),
                 fontsize=5.7, fontweight='bold', color=CRIMSON, ha='right', va='center',
                 arrowprops=dict(arrowstyle='->', color=CRIMSON, lw=0.8, connectionstyle='arc3,rad=-0.10'))
    ax1.annotate(f'ResNet-20: {r_vio} rows\n(peak {r_peak:.1f})',
                 xy=(r_peak, r_ccdf[-1]), xytext=(72.0, 0.13),
                 fontsize=5.7, fontweight='bold', color=ORANGE, ha='center', va='center',
                 arrowprops=dict(arrowstyle='->', color=ORANGE, lw=0.8, connectionstyle='arc3,rad=0.10'))
    ax1.annotate('Seg. ≤ 23.74\n(0 violations)',
                 xy=(23.74, 8.5), xytext=(3.9, 2.2),
                 fontsize=5.7, fontweight='bold', color=TEAL, ha='left', va='center',
                 arrowprops=dict(arrowstyle='->', color=TEAL, lw=0.8))

    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_xlim(3.5, 4200)
    ax1.set_ylim(0.02, 145)
    ax1.set_yticks([0.1, 1, 10, 100])
    ax1.set_yticklabels(['0.1%', '1%', '10%', '100%'])
    ax1.set_xlabel('Wordline ANT.1 Sidewall-to-Gate Ratio')
    ax1.set_ylabel('Non-Empty Rows ≥ Ratio')
    ax1.set_title('(a) Empirical Wordline ANT.1 Tail', pad=5, color=NAVY)
    ax1.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#CBD5E1',
               framealpha=0.95, fontsize=5.5, handlelength=1.4, labelspacing=0.20)
    clean_ax(ax1)

    # --- Panel (b): Open-PDK gf180mcuD Area Crossover ---
    xover = data['fullchip_and_baselines']['rom_crossover_gf180']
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
    ax2.text(295, 0.0016, '≥ 256 Kb ABC\nsynthesis wall', fontsize=5.8,
             color=SLATE, fontweight='bold', va='bottom')

    ax2.axhline(12.92, color=NAVY, ls=':', lw=0.8, alpha=0.8, zorder=1)
    ax2.text(5600, 15.5, '12.92 mm² die', fontsize=5.6, color=NAVY, ha='right', va='bottom',
             fontweight='bold')

    ax2.plot(kb_all, sram_a, color=SLATE, ls='-.', marker='s', ms=3.5, lw=1.15, label='Foundry SRAM')
    ax2.plot([x[0] for x in d_log], [x[1] for x in d_log], color=ORANGE, ls='--', marker='^', ms=3.9,
             lw=1.3, label='Logic-ROM (Chess)')
    ax2.plot([x[0] for x in s_log], [x[1] for x in s_log], color=GOLD, ls='--', marker='v', ms=3.9,
             lw=1.3, label='Logic-ROM (Driving)')
    ax2.plot(kb_all, mrom5_a, color=NAVY, ls='-', marker='o', ms=3.7, lw=1.45, label='1T Mask-ROM 5.0 V')
    ax2.plot(kb_all, mrom3_a, color=TEAL, ls='-', marker='D', ms=3.5, lw=1.35, label='1T Mask-ROM 3.3 V')

    ax2.axvline(16, color=ORANGE, ls=':', lw=0.75, alpha=0.65)
    ax2.text(19.5, 0.0015, '16 Kb\n(130 nm\nLogic-ROM)', fontsize=5.5, color=ORANGE,
             ha='left', va='bottom', fontweight='bold', linespacing=1.08)
    ax2.axvline(4096, color=TEAL, ls=':', lw=0.75, alpha=0.75)
    ax2.text(3550, 0.042, '4.1 Mb\n(180 nm\n1T ROM)', fontsize=5.5, color=TEAL,
             ha='right', va='bottom', fontweight='bold', linespacing=1.08)

    ax2.annotate('48–64 Kb\ndense crossover', xy=(56, 0.165), xytext=(1.05, 0.18),
                 fontsize=5.8, fontweight='bold', color=NAVY, ha='left', va='center',
                 arrowprops=dict(arrowstyle='->', color=NAVY, lw=0.8, connectionstyle='arc3,rad=-0.10'))

    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlim(0.75, 6500)
    ax2.set_ylim(0.001, 520)
    ax2.set_xticks([1, 4, 16, 64, 256, 1024, 4096])
    ax2.set_xticklabels(['1K', '4K', '16K', '64K', '256K', '1M', '4M'])
    ax2.set_xlabel('ROM Capacity (bits)')
    ax2.set_ylabel('Physical Area (mm²)')
    ax2.set_title('(b) Open-PDK gf180mcuD Area Crossover', pad=5, color=NAVY)
    ax2.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='#CBD5E1',
               framealpha=0.95, fontsize=5.4, handlelength=1.45, labelspacing=0.20)
    clean_ax(ax2)

    return save_fig(fig, 'fig4_eda_ant1_crossover.pdf')


# ---------------------------------------------------------------------------
# Figure 5: 3 Signed-Off Dies (Top) + Dense vs Transistor-Deleted Crops (Bottom)
# ---------------------------------------------------------------------------
def make_fig5(data: dict) -> Path:
    dies = data['fullchip_and_baselines']['signed_off_dies']
    fig = plt.figure(figsize=(7.16, 4.65))

    # Top row: 3 equal-size die images (aspect ratio 972 / 1354 = 0.7179)
    # Height in figure coords: 0.390 * 4.65 = 1.814 in -> width = 1.302 in -> 0.1818 of 7.16 in
    die_h_f = 0.390
    die_w_f = (die_h_f * 4.65 * (972.0 / 1354.0)) / 7.16  # ~0.1818
    die_y0 = 0.562
    gap_top = 0.118
    total_top_w = 3 * die_w_f + 2 * gap_top
    x_start_top = (1.0 - total_top_w) / 2.0

    top_items = [
        ('chess_icg',       '(a) Chess'),
        ('driving_qat_icg', '(b) Driving QAT'),
        ('stories_icg',     '(c) Language'),
    ]

    ax_top_list = []
    b1_rect_anchor = None
    for idx, (key, title) in enumerate(top_items):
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

        e = d['energy']
        fmax_tt = 1000.0 / (1000.0 / 30.0 - d['setup_ws_ns']['nom_tt'])
        ax.set_title(title, fontsize=8.0, fontweight='bold', color=NAVY, pad=3.0)
        meta_lbl = (
            f'{d["rom_banks"]} ROM + {d["sram_macros"]} SRAM, {fmt_hu(d["gds_mib"], 1)} MiB\n'
            f'{fmt_hu(fmax_tt, 1)} MHz, {fmt_hu(e["total_5v_uj"], 1)} µJ (5 V)'
        )
        ax.set_xlabel(meta_lbl, fontsize=6.2, color=INK, labelpad=2.8, linespacing=1.18)

        # Exact 1.0 mm scale bar on Panel (a) (3.04 mm across 953 px -> 313.5 px / mm)
        if idx == 0:
            bar_px = 313.5
            bx1 = cw - 36
            bx0 = bx1 - bar_px
            by = ch - 42
            ax.add_patch(Rectangle((bx0 - 20, by - 72), bar_px + 40, 92,
                                   facecolor='black', alpha=0.80, edgecolor='white', lw=0.65, zorder=5))
            ax.plot([bx0, bx1], [by, by], color='white', lw=2.0, zorder=6)
            ax.plot([bx0, bx0], [by - 10, by + 10], color='white', lw=1.1, zorder=6)
            ax.plot([bx1, bx1], [by - 10, by + 10], color='white', lw=1.1, zorder=6)
            ax.text((bx0 + bx1) / 2, by - 40, '1.0 mm', color='white', fontsize=6.4,
                    fontweight='bold', ha='center', va='center', zorder=6)

        # Subtle crimson highlight rectangle on Driving QAT rom_mat_b1 (top-right bank)
        if idx == 1:
            rx0 = (1564.0 / 3040.0) * cw
            rw = (1460.0 / 3040.0) * cw
            ry0 = ((4250.0 - 4234.0) / 4250.0) * ch + 4.0
            rh = (970.0 / 4250.0) * ch
            ax.add_patch(Rectangle((rx0, ry0), rw, rh, facecolor='none',
                                   edgecolor=CRIMSON, lw=1.55, zorder=8))
            ax.text(rx0 + rw - 16, ry0 + rh - 24, 'b1', fontsize=6.1, fontweight='bold',
                    color='white', ha='right', va='bottom',
                    bbox=dict(boxstyle='square,pad=0.14', fc=CRIMSON, ec='none', alpha=0.92),
                    zorder=9)
            b1_rect_anchor = (rx0 + rw, ry0 + rh * 0.65)

    # Bottom row: 2 equal-size GDSII bitcell crops (18.08 x 19.40 um -> aspect 0.9320)
    # Height in figure coords: 0.315 * 4.65 = 1.465 in -> width = 1.365 in -> 0.1907 of 7.16 in
    crop_h_f = 0.318
    crop_w_f = (crop_h_f * 4.65 * (18.08 / 19.40)) / 7.16  # ~0.1925
    crop_y0 = 0.106
    ax_d = fig.add_axes([0.165, crop_y0, crop_w_f, crop_h_f])
    ax_e = fig.add_axes([0.640, crop_y0, crop_w_f, crop_h_f])

    meta_d = draw_gds_polygons(ax_d, GDS_CROPS_DIR / 'crop_dense_polys.json', scale_um=2.0)
    meta_e = draw_gds_polygons(ax_e, GDS_CROPS_DIR / 'crop_deleted_polys.json', scale_um=2.0)

    ax_d.set_xlabel('X (µm)', fontsize=6.7, labelpad=1.2, color=INK)
    ax_d.set_ylabel('Y (µm)', fontsize=6.7, labelpad=1.5, color=INK)
    ax_e.set_xlabel('X (µm)', fontsize=6.7, labelpad=1.2, color=INK)
    ax_e.set_ylabel('Y (µm)', fontsize=6.7, labelpad=1.5, color=INK)

    ax_d.set_title(
        f'(d) Dense Bitcell Layout (Chess, 18.1 × 19.4 µm)\n'
        f'{meta_d["nmos_count"]} / {meta_d["total_bitcells"]} NMOS ({fmt_hu(meta_d["p0_pct"], 1)}%)',
        fontsize=6.9, fontweight='bold', color=NAVY, pad=3.5, linespacing=1.18,
    )
    ax_e.set_title(
        f'(e) Transistor-Deleted QAT (Driving b1, 18.1 × 19.4 µm)\n'
        f'{meta_e["nmos_count"]} / {meta_e["total_bitcells"]} NMOS ({meta_e["p0_pct"]:.2f}%, '
        f'-{fmt_hu(meta_e["deleted_pct"], 1)}% deleted)',
        fontsize=6.9, fontweight='bold', color=CRIMSON, pad=3.5, linespacing=1.18,
    )

    # Subtle crimson dashed zoom connector from Driving QAT b1 rectangle down to left edge of Panel (e)
    if b1_rect_anchor is not None:
        con = ConnectionPatch(
            xyA=b1_rect_anchor, coordsA=ax_top_list[1].transData,
            xyB=(0.14, 1.19), coordsB=ax_e.transAxes,
            color=CRIMSON, ls='--', lw=1.05, alpha=0.85,
            arrowstyle='->', mutation_scale=8.5,
            connectionstyle='arc3,rad=-0.06',
        )
        fig.add_artist(con)

    # Single shared clean EDA layer legend centered along the very bottom
    fig.legend(
        handles=gds_legend_handles(),
        loc='lower center',
        bbox_to_anchor=(0.50, 0.006),
        ncol=8,
        frameon=False,
        fontsize=6.3,
        handlelength=1.1,
        handleheight=0.75,
        columnspacing=0.95,
        handletextpad=0.35,
    )

    return save_fig(fig, 'fig5_silicon_dies_and_crops.pdf')


# ---------------------------------------------------------------------------
# Figure 6: Full-Chip 5.0 V Energy Breakdown & Cross-Platform Energy per Step
# ---------------------------------------------------------------------------
def make_fig6(data: dict) -> Path:
    fb = data['fullchip_and_baselines']
    dies = fb['signed_off_dies']
    ung = fb['driving_qat_ungated_baseline']['energy']
    plat = fb['platform_energy_baselines']['models']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.40),
                                   gridspec_kw={'width_ratios': [1.0, 1.24]})
    fig.subplots_adjust(left=0.070, right=0.985, top=0.74, bottom=0.22, wspace=0.25)

    # --- Panel (a): Stacked 5.0 V Energy Breakdown (30 MHz) ---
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
    w = 0.52
    ax1.bar(x, top_v, w, color=NAVY, label='Top Logic + CTS')
    ax1.bar(x, per_v, w, bottom=top_v, color=ORANGE, label='ROM Bank Periph')
    ax1.bar(x, rom_v, w, bottom=top_v + per_v, color=TEAL, label='1T ROM Array')
    ax1.bar(x, srm_v, w, bottom=top_v + per_v + rom_v, color=LIGHT_SLATE, label='Foundry SRAM')

    for i, t in enumerate(tot_v):
        ax1.text(i, t + 7.0, fmt_hu(float(t), 1), ha='center', va='bottom',
                 fontsize=6.6, fontweight='bold', color=NAVY)

    # Non-crossing minimalist callouts
    ax1.annotate('1.95× less periph',
                 xy=(0.74, top_v[1] + per_v[1] * 0.52), xytext=(0.95, 392),
                 fontsize=6.0, fontweight='bold', color=ORANGE, ha='center',
                 arrowprops=dict(arrowstyle='->', color=ORANGE, lw=0.85, connectionstyle='arc3,rad=0.32'))
    rom_pct_dq = 100.0 * rom_v[1] / tot_v[1]
    ax1.annotate(f'ROM: {fmt_hu(float(rom_pct_dq), 1)}%',
                 xy=(1.26, top_v[1] + per_v[1] + rom_v[1] * 0.50), xytext=(2.05, 326),
                 fontsize=6.0, fontweight='bold', color=TEAL, ha='center',
                 arrowprops=dict(arrowstyle='->', color=TEAL, lw=0.85, connectionstyle='arc3,rad=0.15'))

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a, fontsize=6.4)
    ax1.set_ylim(0, 445)
    ax1.set_ylabel('Energy / Step (µJ, 5.0 V)')
    ax1.set_title('(a) Full-Chip 5.0 V Breakdown (30 MHz)', pad=23, color=NAVY)
    ax1.legend(loc='upper center', bbox_to_anchor=(0.48, 1.25), ncol=2, frameon=False,
               fontsize=5.9, columnspacing=0.9, handlelength=1.05, handletextpad=0.35)
    clean_ax(ax1, grid_axis='y')

    # --- Panel (b): Cross-Platform Energy per Step (log scale) ---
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
        (-2, gpu1,  CRIMSON,     None,  '1-stream RTX 3090'),
        (-1, cpu1,  ORANGE,      None,  '1-core i7-12700KF'),
        (0,  asic5, NAVY,        None,  '180 nm 5.0 V ASIC'),
        (1,  asic3, TEAL,        None,  '180 nm 3.3 V ASIC'),
        (2,  gpu1k, LIGHT_SLATE, '///', '1,024-stream RTX 3090'),
    ]
    for off, vals, col, hatch, lbl in series:
        bars = ax2.bar(xb + off * bw, vals, bw * 0.90, color=col,
                       edgecolor=INK if hatch else 'none',
                       linewidth=0.45 if hatch else 0.0, hatch=hatch, label=lbl, zorder=3)
        for bi, (bar, v) in enumerate(zip(bars, vals)):
            txt = f'{fmt_hu(v / 1000.0, 1)}k' if v >= 1000 else fmt_hu(v, 0)
            if off == -1 and bi == 1:
                txt += '*'
            ax2.text(bar.get_x() + bar.get_width() / 2, v * 1.15, txt,
                     ha='center', va='bottom', fontsize=5.5, color=INK,
                     fontweight='bold' if off in (0, 1) else 'normal', rotation=90)

    ax2.set_yscale('log')
    ax2.set_ylim(20, 42000)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(doms_b, fontsize=7.2)
    ax2.set_ylabel('Energy / Step (µJ, log)')
    ax2.set_title('(b) Cross-Platform Energy per Step', pad=23, color=NAVY)
    ax2.legend(loc='upper center', bbox_to_anchor=(0.48, 1.25), ncol=3, frameon=False,
               fontsize=5.8, columnspacing=0.75, handlelength=1.05, handletextpad=0.32)
    ax2.text(0.99, -0.25, '*Matched-topology driving-v4 CPU baseline (420.5 µJ)',
             transform=ax2.transAxes, fontsize=5.7, color=SLATE, ha='right', style='italic')
    clean_ax(ax2, grid_axis='y')

    return save_fig(fig, 'fig6_system_energy.pdf')


def main() -> None:
    apply_style()
    data = json.loads(DATA_PATH.read_text())
    resnet = json.loads(RESNET_PATH.read_text())
    r_ant1 = json.loads(RESNET_ANT1_PATH.read_text())
    outs = [
        make_fig1(),
        make_fig2(data),
        make_fig3(data, resnet),
        make_fig4(data, r_ant1),
        make_fig5(data),
        make_fig6(data),
    ]
    for p in outs:
        print(f'Generated {p.relative_to(ROOT)} ({p.stat().st_size:,} bytes)')


if __name__ == '__main__':
    main()
