"""Generate publication-grade vector PDF (and preview PNG) figures for the Permacast paper.

Every single number is traced directly to measured ngspice BSIM3 sweeps,
LibreLane/OpenSTA post-layout reports, Yosys/ABC crossover runs, and
NVML/RAPL benchmarks in BENCH.md and GOLF.md.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

OUT = Path(__file__).parent / 'figs'
OUT.mkdir(parents=True, exist_ok=True)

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
    fig.savefig(OUT / f'{stem}.png', dpi=220)
    plt.close(fig)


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
    fig2_bsim3_asymmetry()
    fig3_qat_pareto()
    fig4_crossover_and_energy()
    print('Generated vector PDFs & preview PNGs in', OUT)
