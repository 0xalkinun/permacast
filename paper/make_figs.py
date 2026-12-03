"""Generate publication-grade vector PDF figures for Paper 1.

Every single number is traced directly to measured ngspice BSIM3 sweeps,
LibreLane/OpenSTA post-layout reports, Yosys/ABC crossover runs, and
NVML/RAPL benchmarks in BENCH.md and GOLF.md.
"""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker

OUT = Path(__file__).parent / 'figs'
OUT.mkdir(parents=True, exist_ok=True)
SAVE_PREVIEW_PNG = False

# Clean ACM/IEEE publication styling (Okabe-Ito colorblind-safe palette)
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 8.5,
    'axes.titlesize': 9.5,
    'axes.titleweight': 'bold',
    'axes.labelsize': 8.5,
    'xtick.labelsize': 7.8,
    'ytick.labelsize': 7.8,
    'legend.fontsize': 7.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'grid.linewidth': 0.6,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.04,
})

C_BLUE   = '#0072B2'
C_ORANGE = '#D55E00'
C_GREEN  = '#009E73'
C_PURPLE = '#CC79A7'
C_YELLOW = '#E69F00'
C_SKY    = '#56B4E9'
C_DARK   = '#222222'
C_GRAY   = '#777777'


def save(fig, stem: str):
    fig.savefig(OUT / f'{stem}.pdf')
    if SAVE_PREVIEW_PNG:
        fig.savefig(OUT / f'{stem}.png', dpi=220)
    plt.close(fig)


def prepare_clean_chess_die():
    """Crop the dark text frame from boards/chess-gf180-die.png onto a matching white margin without resampling."""
    src = Path(__file__).parent.parent / 'boards' / 'chess-gf180-die.png'
    im = Image.open(src).convert('RGB').crop((20, 28, 840, 1175))
    w, h = im.size  # 820 x 1147 (aspect 0.7149, matching stories/driving 0.7155)
    pad_x, pad_y = 20, 28
    canvas = Image.new('RGB', (w + 2 * pad_x, h + 2 * pad_y), (255, 255, 255))
    canvas.paste(im, (pad_x, pad_y))
    canvas.quantize(colors=64, method=Image.Quantize.FASTOCTREE).save(OUT / 'chess-gf180-die.png', optimize=True)


def fig1_mechanism():
    """2-panel co-design schematic: (a) 1T NOR asymmetry + segmented Poly2; (b) per-bank ICG + post-FF sym3."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.0), gridspec_kw={'width_ratios': [1.05, 1.0]})
    fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.02, wspace=0.05)

    # --- Panel (a): 1T NOR Mask-ROM Asymmetry & Segmented Poly2 ---
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 5.7)
    ax1.axis('off')
    ax1.set_title('(a) 1T NOR Cell Asymmetry & Segmented-Poly2 ANT.1 Fix', fontsize=8.8, pad=4)

    # Top Metal3 Wordline Strap
    ax1.plot([0.25, 5.45], [4.95, 4.95], color=C_BLUE, lw=3.0, solid_capstyle='butt')
    ax1.plot([5.45, 9.75], [4.95, 4.95], color='#BBBBBB', lw=1.5, ls=':')
    ax1.text(0.25, 5.26, 'Metal3 WL strap (trimmed after last populated block)', fontsize=6.7, color=C_BLUE, fontweight='bold')

    # Well-tap block 0 (populated)
    b0 = mpatches.FancyBboxPatch((0.25, 1.55), 5.35, 2.95, boxstyle='round,pad=0.06,rounding_size=0.14',
                                 fc='#F7FAFC', ec='#8AA8C0', lw=1.0)
    ax1.add_patch(b0)
    ax1.text(2.92, 4.26, 'Tap Block b (T=16 cols, populated)', ha='center', va='center', fontsize=6.5, color=C_DARK, fontweight='bold')

    # Segmented Poly2 inside block 0 + stitch via
    ax1.plot([0.55, 5.25], [3.62, 3.62], color=C_ORANGE, lw=2.3)
    ax1.plot([5.25, 5.25], [3.62, 4.95], color=C_DARK, lw=1.1)
    ax1.plot(5.25, 4.95, 'o', color=C_BLUE, ms=4.2)
    ax1.plot(5.25, 3.62, 's', color=C_ORANGE, ms=3.8)
    ax1.text(2.85, 3.86, 'Poly2 seg (12.2 µm → ANT.1 ≤ 33.9)', ha='center', fontsize=6.1, color=C_ORANGE, fontweight='bold')

    # Bit = 0 cell (NMOS present)
    c0 = mpatches.FancyBboxPatch((0.48, 1.76), 2.32, 1.58, boxstyle='round,pad=0.04,rounding_size=0.10',
                                 fc='#FFF1E6', ec=C_ORANGE, lw=1.1)
    ax1.add_patch(c0)
    ax1.text(1.64, 3.08, 'bit = 0 (NMOS)', ha='center', fontsize=6.5, fontweight='bold', color=C_ORANGE)
    ax1.text(1.64, 2.38, 'Pull-down to VSS\n+Cdrain, +Cgate\nDischarges BL', ha='center', va='center', fontsize=5.8, color='#444444')

    # Bit = 1 cell (NMOS deleted)
    c1 = mpatches.FancyBboxPatch((3.04, 1.76), 2.32, 1.58, boxstyle='round,pad=0.04,rounding_size=0.10',
                                 fc='#E8F8F2', ec=C_GREEN, lw=1.1)
    ax1.add_patch(c1)
    ax1.text(4.20, 3.08, 'bit = 1 (Deleted)', ha='center', fontsize=6.5, fontweight='bold', color=C_GREEN)
    ax1.text(4.20, 2.38, 'No diffusion/contact\n0 Cdrain, 0 Cgate\n0 BL discharge', ha='center', va='center', fontsize=5.8, color='#225544')

    # Well-tap block 1 (all-1 empty block)
    b1 = mpatches.FancyBboxPatch((5.95, 1.55), 3.80, 2.95, boxstyle='round,pad=0.06,rounding_size=0.14',
                                 fc='#F4FBF8', ec=C_GREEN, lw=1.0, ls='--')
    ax1.add_patch(b1)
    ax1.text(7.85, 4.26, 'Tap Block b+1 (all-1)', ha='center', va='center', fontsize=6.5, color=C_GREEN, fontweight='bold')
    ax1.text(7.85, 2.85, 'Poly2, Contact & Via\ncompletely omitted\n(0 µm² area cost)', ha='center', va='center', fontsize=6.4, color='#1D6F52', fontweight='bold')

    # Bottom sym3 mapping bar
    bar = mpatches.FancyBboxPatch((0.25, 0.16), 9.50, 1.12, boxstyle='round,pad=0.05,rounding_size=0.12',
                                  fc='#F8F6FC', ec=C_PURPLE, lw=1.0)
    ax1.add_patch(bar)
    ax1.text(5.00, 0.96, 'sym3 Bijection + Differentiable Transistor-Deletion QAT (--nmos-reg)', ha='center', fontsize=6.5, fontweight='bold', color='#5A2A6E')
    ax1.text(5.00, 0.45, '0 → 111 (0 NMOS)  |  {−1,+1,−2} → 1 NMOS  |  {+2,−3,+3} → 2 NMOS  |  −4 → 000 (3 NMOS)',
             ha='center', fontsize=5.8, color=C_DARK)

    # --- Panel (b): Per-Bank Foundry ICG + Post-Register sym3 Decode ---
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 5.7)
    ax2.axis('off')
    ax2.set_title('(b) Hardened 768 Kb Bank: Per-Bank ICG & Post-FF Decode', fontsize=8.8, pad=4)

    def box(ax, x, y, w, h, title, sub, fc, ec, title_c=C_DARK, sub_c='#444444', lw=1.1):
        p = mpatches.FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05,rounding_size=0.12', fc=fc, ec=ec, lw=lw)
        ax.add_patch(p)
        ax.text(x + w/2, y + h*0.69, title, ha='center', va='center', fontsize=6.5, fontweight='bold', color=title_c)
        ax.text(x + w/2, y + h*0.29, sub, ha='center', va='center', fontsize=5.7, color=sub_c)

    # Top row: Clock tree & ICGs
    box(ax2, 0.25, 3.82, 2.30, 1.22, 'clkbuf_4 root', 'CTS tree (avoids\nclkbuf_16 bloat)', '#EEF5FB', C_BLUE, C_BLUE)
    box(ax2, 3.25, 3.82, 2.75, 1.22, 'icgtp_4 (addr)', 'E = ~cen\ngates clk_addr', '#FFF4E6', C_ORANGE, C_ORANGE)
    box(ax2, 6.75, 3.82, 2.75, 1.22, 'icgtp_4 (out)', 'E = ~cen_q\ngates clk_q', '#FFF4E6', C_ORANGE, C_ORANGE)

    # Arrows on clock tree (route second branch cleanly above icgtp_4 addr)
    ax2.annotate('', xy=(3.19, 4.43), xytext=(2.61, 4.43), arrowprops=dict(arrowstyle='->', color=C_BLUE, lw=1.3))
    ax2.plot([1.40, 1.40, 8.12], [5.09, 5.42, 5.42], color=C_BLUE, lw=1.2)
    ax2.annotate('', xy=(8.12, 5.09), xytext=(8.12, 5.43), arrowprops=dict(arrowstyle='->', color=C_BLUE, lw=1.2))

    # Bottom datapath row
    box(ax2, 0.25, 1.60, 1.85, 1.42, 'addr_q', 'Reg addr\n& cen_q', '#F5F5F5', '#777777')
    box(ax2, 2.55, 1.60, 2.65, 1.42, '1T NOR Array', 'Precharge-Eval\n(N_PRE=4, col_inv)', '#E8F8F2', C_GREEN, C_GREEN)
    box(ax2, 5.65, 1.60, 1.85, 1.42, 'q_raw FFs', 'No hold-mux\n(−192 muxes)', '#F5F5F5', '#777777')
    box(ax2, 7.90, 1.60, 1.85, 1.42, 'sym3 Dec', 'Post-FF LUT\n(0 timing hit)', '#F8F6FC', C_PURPLE, '#5A2A6E')

    # Datapath arrows
    for x0, x1 in [(2.15, 2.50), (5.25, 5.60), (7.55, 7.85)]:
        ax2.annotate('', xy=(x1, 2.31), xytext=(x0, 2.31), arrowprops=dict(arrowstyle='->', color=C_DARK, lw=1.2))
    # Gated clock drop-downs
    ax2.annotate('', xy=(1.18, 3.08), xytext=(4.20, 3.77),
                 arrowprops=dict(arrowstyle='->', color=C_ORANGE, lw=1.1, ls='--'))
    ax2.annotate('', xy=(6.58, 3.08), xytext=(7.80, 3.77),
                 arrowprops=dict(arrowstyle='->', color=C_ORANGE, lw=1.1, ls='--'))

    # Impact banner at bottom
    imp = mpatches.FancyBboxPatch((0.25, 0.16), 9.50, 1.12, boxstyle='round,pad=0.05,rounding_size=0.12',
                                  fc='#EDF7F2', ec=C_GREEN, lw=1.1)
    ax2.add_patch(imp)
    ax2.text(5.00, 0.96, 'Measured Post-PnR Impact on 768 Kb Bank (rom_mat_b0, 30 MHz 5.0V nom_tt)', ha='center', fontsize=6.4, fontweight='bold', color='#185C43')
    ax2.text(5.00, 0.45, 'Standby: 12.20 → 1.72 mW (7.09×↓)  |  Area: −16.8%  |  9-bank: 104.9 → 32.2 µJ (3.26×↓)',
             ha='center', fontsize=5.9, color=C_DARK)

    save(fig, 'fig1_mechanism')


def fig2_bsim3_asymmetry():
    """Direct ngspice 42 BSIM3 512-row bitline sweeps: 5.0V thick-oxide vs 3.3V thin-oxide."""
    n_nmos = np.array([480, 256, 133, 76, 32])
    p0 = n_nmos / 512.0

    # Measured ngspice BSIM3 (sm141064.ngspice): expected bitline energy E_bl * p0 (fJ/arr-bit)
    e_5v = np.array([7886, 2865, 1083, 511, 180])
    e_3v3 = np.array([2779, 1004, 380, 180, 63])

    # Worst-case slow corner (ss 125C) access & 90% precharge times (ns)
    tacc_5v = np.array([7.08, 4.75, 3.47, 2.88, 2.42])
    tpre_5v = np.array([9.03, 7.08, 5.34, 4.41, 3.68])
    tacc_3v3 = np.array([3.84, 2.60, 1.91, 1.59, 1.35])
    tpre_3v3 = np.array([4.25, 3.07, 2.26, 1.86, 1.56])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.65))

    # Panel (a): Superlinear bitline energy
    ax1.plot(p0 * 100, e_5v, '-o', color=C_ORANGE, lw=2.0, ms=5.5, label='5.0V thick-oxide (BSIM3)')
    ax1.plot(p0 * 100, e_3v3, '-s', color=C_BLUE, lw=2.0, ms=5.5, label='3.3V thin-oxide (BSIM3)')
    ax1.set_yscale('log')
    ax1.set_xlabel('Bitline NMOS density $p_0$ (% of 512 rows)')
    ax1.set_ylabel('Expected BL Energy $E_{\\mathrm{bl}}\\cdot p_0$ (fJ/bit)')
    ax1.set_title('(a) Superlinear 1T NOR Energy Law')
    ax1.set_xlim(0, 100)
    ax1.set_ylim(40, 14000)
    ax1.legend(loc='lower right', frameon=True, framealpha=0.92)

    # Key ratio annotations
    ax1.annotate('43.8×↓ vs.\n5V dense', xy=(p0[3]*100, e_3v3[3]), xytext=(26, 200),
                 fontsize=7.2, fontweight='bold', color=C_BLUE,
                 arrowprops=dict(arrowstyle='->', color=C_BLUE, lw=1.0))
    ax1.annotate('125×↓', xy=(p0[4]*100, e_3v3[4]), xytext=(16, 48),
                 fontsize=7.2, fontweight='bold', color=C_BLUE,
                 arrowprops=dict(arrowstyle='->', color=C_BLUE, lw=1.0))
    ax1.annotate('15.4×↓\n(5V only)', xy=(p0[3]*100, e_5v[3]), xytext=(16, 2200),
                 fontsize=7.2, fontweight='bold', color=C_ORANGE,
                 arrowprops=dict(arrowstyle='->', color=C_ORANGE, lw=1.0))

    # Panel (b): Slow-corner (ss 125C) access & precharge speedup
    ax2.plot(p0 * 100, tpre_5v, '--o', color=C_ORANGE, lw=1.6, ms=4.5, alpha=0.85, label='5.0V $t_{\\mathrm{pre90}}$ (ss)')
    ax2.plot(p0 * 100, tacc_5v, '-o', color=C_ORANGE, lw=2.0, ms=5.0, label='5.0V $t_{\\mathrm{acc}}$ (ss)')
    ax2.plot(p0 * 100, tpre_3v3, '--s', color=C_BLUE, lw=1.6, ms=4.5, alpha=0.85, label='3.3V $t_{\\mathrm{pre90}}$ (ss)')
    ax2.plot(p0 * 100, tacc_3v3, '-s', color=C_BLUE, lw=2.0, ms=5.0, label='3.3V $t_{\\mathrm{acc}}$ (ss)')
    ax2.set_xlabel('Bitline NMOS density $p_0$ (% of 512 rows)')
    ax2.set_ylabel('Slow-Corner (ss 125°C) Delay (ns)')
    ax2.set_title('(b) Bitline RC Speedup from Deleted NMOS')
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 10.2)
    ax2.legend(loc='upper left', frameon=True, framealpha=0.92, ncol=1)
    ax2.annotate('2.93× faster\n(5V $t_{\\mathrm{acc}}$)', xy=(p0[4]*100, tacc_5v[4]), xytext=(56, 3.5),
                 fontsize=7.2, fontweight='bold', color=C_ORANGE,
                 bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='none', alpha=0.85),
                 arrowprops=dict(arrowstyle='->', color=C_ORANGE, lw=1.0))

    fig.tight_layout(w_pad=1.8)
    save(fig, 'fig2_bsim3_asymmetry')


def fig3_qat_pareto():
    """3-Domain Transistor-Deletion QAT Pareto: Co-designed (--encode auto) vs Naive Unencoded Trap."""
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.6))

    # (a) Chess (2.70 Mb, 8k): higher Top-1 is better
    ch_lam = ['λ=0', '0.75', '2.0', '5.0']
    ch_q   = np.array([28.95, 29.62, 28.92, 27.47])
    ch_raw = np.array([2931, 3179, 3804, 4955])
    ch_enc = np.array([1311, 1106,  850,  564])

    ax = axes[0]
    ax.plot(ch_raw / 1000, ch_q, '--^', color=C_ORANGE, lw=1.5, ms=5, label='Unencoded (naive)')
    ax.plot(ch_enc / 1000, ch_q, '-o', color=C_BLUE, lw=2.0, ms=5.5, label='Co-designed (--encode)')
    for i, lbl in enumerate(ch_lam):
        dx = 0.14 if i != 3 else 0.18
        dy = 0.14 if i in (0, 1) else (-0.28 if i == 2 else 0.10)
        ax.annotate(lbl, (ch_enc[i]/1000 + dx, ch_q[i] + dy), fontsize=6.8, color=C_BLUE)
    ax.annotate('+69% worse!', (ch_raw[-1]/1000 - 1.75, ch_q[-1] + 0.30), fontsize=6.8,
                fontweight='bold', color=C_ORANGE)
    ax.set_title('(a) Chess (2.7 Mb, ↑)', fontsize=8.8)
    ax.set_xlabel('5V Array Energy (pJ/arr-bit)')
    ax.set_ylabel('Held-Out Top-1 (%)')
    ax.set_xlim(0.1, 5.6)
    ax.set_ylim(26.6, 30.2)
    ax.legend(loc='lower right', fontsize=6.5, frameon=True)

    # (b) Language (4.13 Mb, 4k): lower bpb is better
    lg_lam = ['λ=0', '0.5', '1.5']
    lg_q   = np.array([1.0556, 1.0550, 1.0887])
    lg_raw = np.array([2683, 3932, 4866])
    lg_enc = np.array([1291,  785,  527])

    ax = axes[1]
    ax.plot(lg_raw / 1000, lg_q, '--^', color=C_ORANGE, lw=1.5, ms=5)
    ax.plot(lg_enc / 1000, lg_q, '-o', color=C_GREEN, lw=2.0, ms=5.5)
    for i, lbl in enumerate(lg_lam):
        ax.annotate(lbl, (lg_enc[i]/1000 + 0.14, lg_q[i] + (-0.004 if i == 1 else 0.002)),
                    fontsize=6.8, color=C_GREEN)
    ax.annotate('+81% worse!', (lg_raw[-1]/1000 - 1.85, lg_q[-1] - 0.008), fontsize=6.8,
                fontweight='bold', color=C_ORANGE)
    ax.set_title('(b) Language (4.1 Mb, ↓)', fontsize=8.8)
    ax.set_xlabel('5V Array Energy (pJ/arr-bit)')
    ax.set_ylabel('Held-Out bpb')
    ax.set_xlim(0.1, 5.5)
    ax.set_ylim(1.045, 1.098)
    ax.invert_yaxis()

    # (c) Driving (4.12 Mb, 5k): lower MAE (cm) is better
    dr_lam = ['λ=0', '25★', '60', '150']
    dr_q   = np.array([51.6, 48.2, 50.3, 52.7])
    dr_raw = np.array([3649, 5267, 5727, 6246])
    dr_enc = np.array([ 836,  406,  318,  235])

    ax = axes[2]
    ax.plot(dr_raw / 1000, dr_q, '--^', color=C_ORANGE, lw=1.5, ms=5)
    ax.plot(dr_enc / 1000, dr_q, '-o', color=C_PURPLE, lw=2.0, ms=5.5)
    ax.axhline(48.9, color=C_GRAY, ls=':', lw=1.0, label='Prev GF180 champ (48.9 cm)')
    for i, lbl in enumerate(dr_lam):
        dx = 0.22 if i == 3 else 0.16
        dy = -0.55 if i == 1 else (-0.15 if i == 3 else 0.35)
        ax.annotate(lbl, (dr_enc[i]/1000 + dx, dr_q[i] + dy), fontsize=6.8,
                    fontweight=('bold' if i == 1 else 'normal'), color=C_PURPLE)
    ax.annotate('8.99×↓ &\n-3.4 cm!', xy=(dr_enc[1]/1000, dr_q[1]), xytext=(2.0, 47.7),
                fontsize=6.8, fontweight='bold', color=C_PURPLE,
                arrowprops=dict(arrowstyle='->', color=C_PURPLE, lw=1.0))
    ax.set_title('(c) Driving (4.1 Mb, ↓)', fontsize=8.8)
    ax.set_xlabel('5V Array Energy (pJ/arr-bit)')
    ax.set_ylabel('Held-Out Path MAE (cm)')
    ax.set_xlim(-0.1, 6.7)
    ax.set_ylim(46.8, 54.4)
    ax.invert_yaxis()
    ax.legend(loc='lower right', fontsize=6.2, frameon=True)

    fig.tight_layout(w_pad=1.3)
    save(fig, 'fig3_qat_pareto')


def fig4_crossover_and_energy():
    """(a) Open-PDK Logic-ROM vs 1T Mask-ROM vs Foundry SRAM crossover; (b) Driving full-chip energy breakdown."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 2.85), gridspec_kw={'width_ratios': [1.08, 1.0]})

    # Panel (a): Area vs Capacity (1 Kb -> 4 Mb) on gf180mcuD
    cap_kb = np.array([1, 4, 16, 64, 256, 1024, 4096])
    sram_mm2 = np.array([0.603, 0.697, 2.787, 5.026, 15.08, 55.28, 216.10])
    rom5_mm2 = np.array([0.015, 0.0271, 0.0875, 0.1690, 0.462, 1.951, 7.153])
    rom3_mm2 = np.array([0.014, 0.0236, 0.0746, 0.1192, 0.268, 1.082, 3.967])

    cap_log = np.array([1, 4, 16, 64])
    log_dense = np.array([0.0086, 0.0208, 0.0681, 0.1854])
    log_sparse = np.array([0.0017, 0.0040, 0.0115, 0.0348])

    ax1.loglog(cap_kb, sram_mm2, '-D', color=C_GRAY, lw=1.8, ms=4.5, label='Foundry SRAM (512×8)')
    ax1.loglog(cap_kb, rom5_mm2, '-o', color=C_ORANGE, lw=2.0, ms=5.0, label='1T Mask-ROM 5.0V (w/ periph)')
    ax1.loglog(cap_kb, rom3_mm2, '-s', color=C_BLUE, lw=2.0, ms=5.0, label='1T Mask-ROM 3.3V (w/ periph)')
    ax1.loglog(cap_log, log_dense, '--^', color=C_DARK, lw=1.7, ms=5.0, label='Logic-ROM (chess dense)')
    ax1.loglog(cap_log, log_sparse, '--v', color=C_GREEN, lw=1.7, ms=5.0, label='Logic-ROM (driving sparse)')
    ax1.axhline(12.92, color='#AA2222', ls=':', lw=1.1)
    ax1.text(1.1, 16.5, 'wafer.space 1×1 (12.92 mm²)', fontsize=6.7, color='#AA2222', fontweight='bold')
    ax1.annotate('Dense crossover\n~48–64 Kb', xy=(56, 0.175), xytext=(1.5, 1.05),
                 fontsize=6.7, fontweight='bold', color=C_DARK,
                 bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.8),
                 arrowprops=dict(arrowstyle='->', color=C_DARK, lw=0.9))
    ax1.annotate('30.2× / 54.5×\nsmaller vs. SRAM', xy=(4096, 7.15), xytext=(80, 95),
                 fontsize=6.7, fontweight='bold', color=C_BLUE,
                 bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.8),
                 arrowprops=dict(arrowstyle='->', color=C_BLUE, lw=0.9))
    ax1.set_xlabel('Stored Weight Capacity (Kb)')
    ax1.set_ylabel('Silicon Area (mm², log)')
    ax1.set_title('(a) Open-PDK Memory Crossover (GF180)')
    ax1.set_xticks([1, 4, 16, 64, 256, 1024, 4096])
    ax1.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    ax1.set_ylim(0.001, 450)
    ax1.legend(loc='lower right', fontsize=6.2, frameon=True, framealpha=0.94)

    # Panel (b): Driving full-chip energy breakdown & substrate comparison (uJ/frame)
    labels = ['RTX 3090\n1-str', 'i7-12700\n1-core', 'GF180\n5V QAT', 'GF180\n5V+ICG', 'GF180\n3.3V+ICG', 'RTX 3090\n1024-str']
    x = np.arange(len(labels))

    # Directly measured on hardened full-chip Driving QAT (ungated vs --icg):
    # Ungated 5V: 147.8 + 104.9 + 16.8 + 53.6 = 323.1 uJ (3.3V: 139.4 uJ)
    # ICG     5V: 140.6 +  32.2 + 16.8 + 53.6 = 243.2 uJ (3.3V: 104.5 uJ)
    top_vals   = np.array([0,     0,     147.8, 140.6, 140.6*0.4356, 0])
    per_vals   = np.array([0,     0,     104.9,  32.2,  32.2*0.4356, 0])
    sram_vals  = np.array([0,     0,      53.6,  53.6,  53.6*0.4356, 0])
    rom_vals   = np.array([0,     0,      16.8,  16.8,  16.8/2.84,   0])
    base_vals  = np.array([4250,  420.5,   0,     0,     0,          54.3])

    w = 0.56
    ax2.bar(x, base_vals, w, color=[C_GRAY, C_YELLOW, C_GRAY, C_GRAY, C_GRAY, C_SKY], edgecolor='#333', lw=0.6)
    ax2.bar(x, rom_vals,  w, color=C_GREEN, edgecolor='#333', lw=0.6, label='1T ROM array (5.2%!)')
    ax2.bar(x, sram_vals, w, bottom=rom_vals, color=C_PURPLE, edgecolor='#333', lw=0.6, label='Foundry SRAMs')
    ax2.bar(x, per_vals,  w, bottom=rom_vals+sram_vals, color=C_ORANGE, edgecolor='#333', lw=0.6, label='Bank periph/CTS')
    ax2.bar(x, top_vals,  w, bottom=rom_vals+sram_vals+per_vals, color=C_BLUE, edgecolor='#333', lw=0.6, label='Top logic + CTS')

    ax2.set_yscale('log')
    ax2.set_ylim(2.5, 16000)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=6.5)
    ax2.set_ylabel('Energy per Frame (µJ, log)')
    ax2.set_title('(b) Driving (4.12 Mb) Energy Roofline')
    totals = [4250, 420.5, 323.1, 243.2, 104.5, 54.3]
    for xi, tv in zip(x, totals):
        txt = f'{tv/1000:.2f} mJ' if tv >= 1000 else f'{tv:.1f} µJ'
        ax2.text(xi, tv * 1.22, txt, ha='center', va='bottom', fontsize=6.5, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=6.0, frameon=True, framealpha=0.94)

    fig.tight_layout(w_pad=1.5)
    save(fig, 'fig4_crossover_energy')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--preview', action='store_true', help='Also emit preview PNGs beside PDFs')
    args = ap.parse_args()
    SAVE_PREVIEW_PNG = args.preview
    prepare_clean_chess_die()
    fig1_mechanism()
    fig2_bsim3_asymmetry()
    fig3_qat_pareto()
    fig4_crossover_and_energy()
    print('Generated vector PDFs in', OUT)
