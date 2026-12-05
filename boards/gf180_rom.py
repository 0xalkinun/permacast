#!/usr/bin/env python3
"""Open GF180MCU 1T NOR Mask-ROM macro generator for Permacast .hex weights.

Zero external dependencies (Python stdlib only). Given a Permacast Verilog
$readmemh .hex weight file, emits a complete, DRC/LVS-ready GF180MCU macro:

  <name>_array.gds    Custom 1T diffusion-programmed NOR array + 4-finger PMOS precharge
  <name>_array.spice  Exact transistor-level SPICE netlist for KLayout LVS
  <name>_array.lef    LEF 5.7 abstract block view for OpenROAD / LibreLane
  <name>_array__{tt,ss,ff}.lib  BSIM3-calibrated multi-corner Liberty timing/power views
  <name>.v            2-stage clocked precharge-evaluate Permacast ROM wrapper + sim model
  <name>_metrics.json Area, density, wafer.space capacity, SPICE-calibrated timing & energy

Bit programming:
  bit == 0 -> NMOS present under WL[r] (pulls precharged BL[c] to VSS)
  bit == 1 -> no active diffusion under WL[r] (BL[c] stays precharged at VDD)

Supports both GF180MCU voltage domains:
  3p3: 3.3V thin-oxide (nfet_03v3 / pfet_03v3, L=0.28 um, 0.64 x 0.84 um cell)
  5p0: 5.0V thick-oxide (dualgate + V5_Xtor + nfet_05v0 / pfet_05v0,
       L=0.60/0.50 um, 0.72 x 1.56 um cell; native 5V wafer.space compatibility)
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

# Official GF180MCU GDSII (layer, datatype) table (gf180mcuD generic_layers.rb)
L_PR_BNDRY = (0, 0)
L_NWELL    = (21, 0)
L_COMP     = (22, 0)
L_POLY2    = (30, 0)
L_PPLUS    = (31, 0)
L_NPLUS    = (32, 0)
L_CONTACT  = (33, 0)
L_METAL1   = (34, 0)
L_M1_LBL   = (34, 10)
L_VIA1     = (35, 0)
L_METAL2   = (36, 0)
L_M2_LBL   = (36, 10)
L_VIA2     = (38, 0)
L_METAL3   = (42, 0)
L_M3_LBL   = (42, 10)
L_DUALGATE = (55, 0)
L_V5_XTOR  = (112, 1)

# Process rules (all geometry in integer nanometers on the 5 nm GF180MCU grid)
# BSIM3 timing/capacitance parameters fitted directly to ngspice transient runs
# on official gf180mcuD design.ngspice + sm141064.ngspice (N_PRE = 4 PMOS fingers).
N_PRE = 4  # Stacked parallel PMOS precharge fingers per bitline (4x precharge drive, <1% area)

RULES = {
    '3p3': dict(
        vdd=3.3, corner='tt_025C_3v30',
        nmos='nfet_03v3', pmos='pfet_03v3', dualgate=False,
        l_n=280, w_n=360, l_p=280, w_p=360,
        l_keep=700, w_keep=360,
        keeper_ss_dt_ns=0.304, keeper_tt_e_bl_fj=156.7,
        x_pitch=640, y_pitch=840,       # 0.5376 um^2/bit (1.860 Mbit/mm^2 raw)
        tap_every=24,                   # 15.36 um span -> max 7.68 um < 20 um DF.14_LV
        nwell_enc_p=460, nwell_enc_n=160, nwell_sp_n=460,
        dg_enc_comp=0, dg_enc_poly=0,
        corners={
            'tt': dict(name='tt_025C_3v30', vdd=3.30, temp=25.0,
                       c_drain_ff=0.3511, c_pre_drain_ff=3.001, c_gate_n_ff=0.4919, c_gate_p_ff=0.5026,
                       rn_acc=7.7956, ks_acc=0.1661, t0_acc=0.0104, rn_fall=16.2094, ks_fall=0.0000, t0_fall=0.0000,
                       rp_pre=5.3702, ks_pre=0.0620, t0_pre=0.0245, rp_rise=9.7280, ks_rise=0.0285, t0_rise=0.0033),
            'ss': dict(name='ss_125C_3v00', vdd=3.00, temp=125.0,
                       c_drain_ff=0.3754, c_pre_drain_ff=3.060, c_gate_n_ff=0.4964, c_gate_p_ff=0.4907,
                       rn_acc=11.4622, ks_acc=0.2216, t0_acc=0.0173, rn_fall=24.4977, ks_fall=0.0000, t0_fall=0.0000,
                       rp_pre=7.9094, ks_pre=0.0520, t0_pre=0.0288, rp_rise=14.5823, ks_rise=0.0329, t0_rise=0.0000),
            'ff': dict(name='ff_n40C_3v60', vdd=3.60, temp=-40.0,
                       c_drain_ff=0.3288, c_pre_drain_ff=3.283, c_gate_n_ff=0.4869, c_gate_p_ff=0.5162,
                       rn_acc=5.9210, ks_acc=0.1246, t0_acc=0.0042, rn_fall=12.0739, ks_fall=0.0092, t0_fall=0.0000,
                       rp_pre=3.9266, ks_pre=0.0632, t0_pre=0.0177, rp_rise=6.9931, ks_rise=0.0387, t0_rise=0.0077),
        },
    ),
    '5p0': dict(
        vdd=5.0, corner='tt_025C_5v00',
        nmos='nfet_05v0', pmos='pfet_05v0', dualgate=True,
        l_n=600, w_n=360, l_p=500, w_p=360,
        l_keep=500, w_keep=360,
        keeper_ss_dt_ns=1.36, keeper_tt_e_bl_fj=1318.9,
        x_pitch=720, y_pitch=1560,      # 1.1232 um^2/bit (0.890 Mbit/mm^2 raw)
        tap_every=16,                   # 11.52 um span -> max 5.76 um < 15 um DF.14_MV
        nwell_enc_p=640, nwell_enc_n=200, nwell_sp_n=640,
        dg_enc_comp=260, dg_enc_poly=420,
        corners={
            'tt': dict(name='tt_025C_5v00', vdd=5.00, temp=25.0,
                       c_drain_ff=0.3907, c_pre_drain_ff=2.646, c_gate_n_ff=0.5736, c_gate_p_ff=0.4857,
                       rn_acc=11.6898, ks_acc=0.1215, t0_acc=0.0010, rn_fall=22.2805, ks_fall=0.0000, t0_fall=0.0000,
                       rp_pre=8.6333, ks_pre=0.0259, t0_pre=0.0000, rp_rise=15.5493, ks_rise=0.0219, t0_rise=0.0000),
            'ss': dict(name='ss_125C_4v50', vdd=4.50, temp=125.0,
                       c_drain_ff=0.4139, c_pre_drain_ff=2.722, c_gate_n_ff=0.5268, c_gate_p_ff=0.4496,
                       rn_acc=19.8097, ks_acc=0.1814, t0_acc=0.0090, rn_fall=39.7923, ks_fall=0.0000, t0_fall=0.0000,
                       rp_pre=14.6564, ks_pre=0.0002, t0_pre=0.0000, rp_rise=27.9160, ks_rise=0.0479, t0_rise=0.0000),
            'ff': dict(name='ff_n40C_5v50', vdd=5.50, temp=-40.0,
                       c_drain_ff=0.3726, c_pre_drain_ff=3.045, c_gate_n_ff=0.6298, c_gate_p_ff=0.5347,
                       rn_acc=7.8304, ks_acc=0.0771, t0_acc=0.0000, rn_fall=14.2265, ks_fall=0.0081, t0_fall=0.0000,
                       rp_pre=5.7669, ks_pre=0.0261, t0_pre=0.0000, rp_rise=9.6714, ks_rise=0.0141, t0_rise=0.0000),
        },
    ),
}

# Shared FEOL/BEOL minimums (nm)
CO_SZ   = 220   # CO.1 exact 0.22 um
V1_SZ   = 260   # V1.1 exact 0.26 um
V2_SZ   = 260   # V2.1 exact 0.26 um
CO_OV_C = 70    # CO.4 COMP overlap of contact
CO_OV_P = 70    # CO.3 Poly2 overlap of contact
PL_CAP  = 240   # PL.4 Poly2 endcap beyond COMP (>= 0.22 um)
M1_VSS  = 240   # Horizontal M1 VSS rail width (>= 0.23 um)
M1_PADW = 380   # Drain/stitch M1 pad width (>= 0.34 um avoids CO.6a/V1.3c EOL)
M1_PADH = 400   # 0.38 x 0.40 = 0.152 um^2 > 0.1444 um^2 (M1.3)
M2_W    = 280   # Vertical M2 bitline width (V1.4a >= 0.01 um sides)
M2_PADW = 380   # Stitch M2 pad width
M2_PADH = 400   # 0.152 um^2 > 0.1444 um^2 (M2.3)
M3_W    = 280   # Horizontal M3 wordline strap width (V2.4a >= 0.01 um sides)
PWR_W   = 1200  # Top VDD / bottom VSS Metal3 power bus width

# Official gf180mcuD tech-LEF metal parasitics (gf180mcu_fd_sc_mcu7t5v0__nom.tlef)
R_METAL_SQ = 0.090      # Ohm/sq (M1..M3 typical; 0.104 max)
R_POLY_SQ  = 8.0        # Ohm/sq (salicided Poly2 typical)
R_VIA      = 4.5        # Ohm per via/contact
C_METAL_A  = 0.0394e-15 # F/um^2 area cap (M1..M3)
C_METAL_F  = 0.045e-15  # F/um per edge fringe + coupling estimate (2 sides = 0.09 fF/um)
C_DIFF_J   = 0.90e-15   # F/um^2 N+/P-sub junction cap
EPS_OX     = 3.9 * 8.854e-12
WAFER_SPACE_CORE_MM2 = 12.92  # wafer.space 1x1 slot core area (mm^2)


# ---------------------------------------------------------------------------
# Minimal pure-Python binary GDSII stream writer (DBU = 1 nm = 1e-9 m)
# ---------------------------------------------------------------------------
def _gds_real8(val: float) -> bytes:
    if val == 0.0:
        return b'\x00' * 8
    sign = 0x80 if val < 0 else 0
    val = abs(val)
    exp = 64
    while val >= 1.0:
        val /= 16.0
        exp += 1
    while val < 1.0 / 16.0:
        val *= 16.0
        exp -= 1
    mant = int(round(val * (1 << 56)))
    if mant == (1 << 56):
        mant >>= 4
        exp += 1
    b0 = sign | (exp & 0x7F)
    return bytes([b0]) + mant.to_bytes(7, 'big')


def _rec(rtype: int, dtype: int, payload: bytes = b'') -> bytes:
    return struct.pack('>HBB', len(payload) + 4, rtype, dtype) + payload


def _str_rec(rtype: int, text: str) -> bytes:
    b = text.encode('ascii')
    if len(b) & 1:
        b += b'\x00'
    return _rec(rtype, 0x06, b)


class GdsWriter:
    """Fast flat GDSII builder using integer nanometer coordinates (1 DBU = 1 nm)."""

    def __init__(self, cell_name: str):
        self.cell_name = cell_name
        self.chunks: list[bytes] = []

    def box(self, layer: tuple[int, int], x0: int, y0: int, x1: int, y1: int) -> None:
        if x1 <= x0 or y1 <= y0:
            return
        ly, dt = layer
        # BOUNDARY + LAYER + DATATYPE + XY (5 pts) + ENDEL
        self.chunks.append(struct.pack(
            '>HBB HBBH HBBH HBB10i HBB',
            4, 0x08, 0x00,
            6, 0x0D, 0x02, ly,
            6, 0x0E, 0x02, dt,
            44, 0x10, 0x03, x0, y0, x1, y0, x1, y1, x0, y1, x0, y0,
            4, 0x11, 0x00,
        ))

    def cbox(self, layer: tuple[int, int], cx: int, cy: int, w: int, h: int) -> None:
        hw, hh = w // 2, h // 2
        self.box(layer, cx - hw, cy - hh, cx + hw, cy + hh)

    def label(self, layer: tuple[int, int], cx: int, cy: int, text: str) -> None:
        ly, dt = layer
        self.chunks.append(
            _rec(0x0C, 0x00)                          # TEXT
            + _rec(0x0D, 0x02, struct.pack('>H', ly)) # LAYER
            + _rec(0x16, 0x02, struct.pack('>H', dt)) # TEXTTYPE
            + _rec(0x17, 0x01, struct.pack('>H', 5))  # PRESENTATION (middle-center)
            + _rec(0x10, 0x03, struct.pack('>2i', cx, cy))
            + _str_rec(0x19, text)                    # STRING
            + _rec(0x11, 0x00)                        # ENDEL
        )

    def write(self, path: Path) -> None:
        ts = struct.pack('>12H', 2026, 1, 1, 0, 0, 0, 2026, 1, 1, 0, 0, 0)
        head = (
            _rec(0x00, 0x02, struct.pack('>H', 600))        # HEADER v6
            + _rec(0x01, 0x02, ts)                          # BGNLIB
            + _str_rec(0x02, self.cell_name)                # LIBNAME
            + _rec(0x03, 0x05, _gds_real8(1e-3) + _gds_real8(1e-9))  # UNITS: 1nm
            + _rec(0x05, 0x02, ts)                          # BGNSTR
            + _str_rec(0x06, self.cell_name)                # STRNAME
        )
        tail = _rec(0x07, 0x00) + _rec(0x04, 0x00)          # ENDSTR + ENDLIB
        with path.open('wb') as f:
            f.write(head)
            for c in self.chunks:
                f.write(c)
            f.write(tail)


# ---------------------------------------------------------------------------
# Permacast .hex loader and array geometry planner
# ---------------------------------------------------------------------------
def load_hex(path: Path, width: int | None = None, max_words: int | None = None
             ) -> tuple[list[int], int]:
    words: list[int] = []
    max_nibbles = 1
    max_val = 0
    for raw in path.read_text().splitlines():
        line = raw.split('//')[0].split('#')[0].strip()
        if not line or line.startswith('@'):
            continue
        for tok in line.split():
            val = int(tok, 16)
            words.append(val)
            if len(tok) > max_nibbles:
                max_nibbles = len(tok)
            if val > max_val:
                max_val = val
            if max_words is not None and len(words) >= max_words:
                break
        if max_words is not None and len(words) >= max_words:
            break
    if not words:
        raise ValueError(f'{path}: no hex words found')
    inferred = max(max_nibbles * 4, max_val.bit_length(), 1)
    bits = width if width is not None else inferred
    if max_val.bit_length() > bits:
        raise ValueError(f'{path}: value needs {max_val.bit_length()} bits > --width {bits}')
    return words, bits


def plan_array(n_words: int, word_bits: int, rule: dict,
               col_mux: int | None = None) -> tuple[int, int, int]:
    """Choose (rows, cols, col_mux) with even rows >= 2 and near-square physical aspect."""
    if col_mux is not None:
        m = col_mux
    else:
        best = None
        for cand in (1, 2, 4, 8, 16, 32, 64):
            rows = max(2, math.ceil(n_words / cand))
            if rows & 1:
                rows += 1
            cols = word_bits * cand
            w_phys = cols * rule['x_pitch']
            h_phys = rows * rule['y_pitch']
            ratio = max(w_phys / h_phys, h_phys / w_phys)
            waste = (rows * cand - n_words) / max(n_words, 1)
            score = ratio * (1.0 + 0.35 * waste)
            if best is None or score < best[0]:
                best = (score, cand)
        m = best[1]
    rows = max(2, math.ceil(n_words / m))
    if rows & 1:
        rows += 1
    cols = word_bits * m
    return rows, cols, m


def build_bit_matrix(words: list[int], word_bits: int, rows: int, cols: int,
                     col_mux: int) -> list[list[int]]:
    """Map word[addr] bit b -> array row=(addr // col_mux), col=(b * col_mux + addr % col_mux)."""
    grid = [[1] * cols for _ in range(rows)]
    for addr, val in enumerate(words):
        r = addr // col_mux
        cm = addr % col_mux
        for b in range(word_bits):
            grid[r][b * col_mux + cm] = (val >> b) & 1
    return grid


def _balanced_codes(k: int) -> list[int]:
    """Return all 2^k codes in ascending NMOS (zero-bit) count with balanced bit positions."""
    if k == 2:
        return [0b11, 0b10, 0b01, 0b00]
    if k == 3:
        # Pair complementary 1-zero and 2-zero codes so bit positions stay balanced.
        return [0b111, 0b110, 0b101, 0b011, 0b001, 0b010, 0b100, 0b000]
    return sorted(range(1 << k), key=lambda c: (k - bin(c).count('1'), c))


def _apply_col_inv(
    grid: list[list[int]], n_words: int, rows: int, cols: int, col_mux: int
) -> tuple[list[list[int]], list[int]]:
    """Invert any bitline whose valid cells are >50% zeros, keeping unused tail cells at 1 (no NMOS)."""
    out = [row[:] for row in grid]
    col_inv = [0] * cols
    for c in range(cols):
        cm = c % col_mux
        valid_rows = [r for r in range(rows) if r * col_mux + cm < n_words]
        zeros = sum(1 for r in valid_rows if out[r][c] == 0)
        if zeros > len(valid_rows) // 2:
            col_inv[c] = 1
            for r in valid_rows:
                out[r][c] ^= 1
    return out, col_inv


def encode_rom(
    words: list[int],
    word_bits: int,
    rows: int,
    cols: int,
    col_mux: int,
    encode: str = 'auto',
    sym_bits: int | None = None,
) -> tuple[list[list[int]], dict]:
    """Transistor-minimal physical encoding for 1T diffusion NOR Mask-ROMs.

    Because bit==1 omits the NMOS transistor (0 drain/gate cap, 0 BL discharge),
    combines frequency-optimal k-bit bijective weight coding with per-bitline
    polarity inversion (guaranteeing max_col_zeros <= rows // 2).
    """
    if encode not in ('auto', 'none', 'col', 'sym'):
        raise ValueError(f'unsupported encode mode {encode!r}')
    raw_grid = build_bit_matrix(words, word_bits, rows, cols, col_mux)
    raw_zeros = sum(1 for r in range(rows) for c in range(cols) if raw_grid[r][c] == 0)
    if encode == 'none':
        return raw_grid, dict(mode='none', raw_zero_bits=raw_zeros, col_inv=[0] * cols, sym_bits=None, dec_lut=None)

    col_grid, col_inv = _apply_col_inv(raw_grid, len(words), rows, cols, col_mux)
    col_zeros = sum(1 for r in range(rows) for c in range(cols) if col_grid[r][c] == 0)

    k = sym_bits
    if k is None and encode == 'sym' and word_bits % 3 == 0:
        k = 3
    if encode in ('auto', 'sym') and k in (2, 3, 4) and word_bits % k == 0:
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
        sym_raw = build_bit_matrix(sym_words, word_bits, rows, cols, col_mux)
        sym_grid, sym_ci = _apply_col_inv(sym_raw, len(words), rows, cols, col_mux)
        sym_zeros = sum(1 for r in range(rows) for c in range(cols) if sym_grid[r][c] == 0)
        if encode == 'sym' or (sym_zeros < col_zeros and sym_zeros <= col_zeros * 0.98):
            mode = f'sym{k}+col' if any(sym_ci) else f'sym{k}'
            return sym_grid, dict(mode=mode, raw_zero_bits=raw_zeros, col_inv=sym_ci, sym_bits=k, dec_lut=dec_lut)

    mode = 'col' if any(col_inv) else 'none'
    return col_grid, dict(mode=mode, raw_zero_bits=raw_zeros, col_inv=col_inv, sym_bits=None, dec_lut=None)


# ---------------------------------------------------------------------------
# Physical layout generator (GDSII + SPICE + LEF + Liberty + Verilog)
# ---------------------------------------------------------------------------
def generate(
    hex_path: Path,
    out_dir: Path,
    name: str | None = None,
    voltage: str = '3p3',
    width: int | None = None,
    col_mux: int | None = None,
    max_words: int | None = None,
    encode: str = 'auto',
    sym_bits: int | None = None,
    icg: bool = False,
    keeper: bool | str | None = 'auto',
    dummy_comp: bool | str | None = 'auto',
) -> dict:
    if voltage not in RULES:
        raise ValueError(f'unsupported voltage {voltage!r}, expected 3p3 or 5p0')
    rule = RULES[voltage]
    out_dir.mkdir(parents=True, exist_ok=True)
    words, word_bits = load_hex(hex_path, width=width, max_words=max_words)
    rows, cols, col_mux = plan_array(len(words), word_bits, rule, col_mux=col_mux)
    grid, enc_info = encode_rom(words, word_bits, rows, cols, col_mux, encode=encode, sym_bits=sym_bits)

    p0_array = sum(1 for r in range(rows) for c in range(cols) if grid[r][c] == 0) / max(rows * cols, 1)

    def _resolve_opt(val: bool | str | None, thresh: float) -> bool:
        if val is None or val == 'auto':
            return p0_array < thresh
        if isinstance(val, bool):
            return val
        if val in ('on', 'true', '1', 'yes'):
            return True
        if val in ('off', 'false', '0', 'no'):
            return False
        raise ValueError(f'unsupported flag value {val!r}')

    use_keeper = _resolve_opt(keeper, 0.35)
    use_dummy_comp = _resolve_opt(dummy_comp, 0.45)

    macro = name or f'gf180_rom_{rows}x{cols}_{voltage}'
    array_name = f'{macro}_array'

    xp = rule['x_pitch']
    yp = rule['y_pitch']
    ln = rule['l_n']
    wn = rule['w_n']
    lp = rule['l_p']
    wp = rule['w_p']
    tap_every = rule['tap_every']

    # Horizontal column layout:
    #   [Left Margin] [Tap_0] [Block_0 (<=tap_every cols)] [Stitch_0 | Tap_1] ... [Stitch_{B-1} | Tap_B] [Right Margin]
    # Every block's horizontal M1 VSS rail ties to its left Tap_b and stops cleanly
    # before Stitch_b, so WL stitch M1 pads never conflict with horizontal M1 VSS!
    # Spacing inside each separator:
    #   last col center -> Stitch center:  (xp/2 + 760)
    #   Stitch center   -> Tap center:     1000 nm (M1 pad 380 + 300 sp + tap M1 320; M2 pad 380 + 300 sp + M2 VSS 320)
    #   Tap center      -> next col center: 1000 nm (PPLUS/NPLUS separated cleanly by >= 400 nm)
    margin_l = 3200  # Room for left M3 WL pins + built-in sparse-WL N+ antenna diodes
    margin_r = 1600
    dx_tap_to_col = 1140   # Tap center (PCOMP 640 wide) -> first NCOMP col center (NPLUS/PPLUS clear >= 400 nm)
    dx_col_to_st  = 820    # Last NCOMP col center -> WL stitch center (Poly2 contact to COMP >= 350 nm > CO.8=170)
    dx_st_to_tap  = 1060   # WL stitch center -> Tap center (M1/M2 clear >= 300 nm; Poly2 contact to PCOMP >= 450 nm)

    n_blocks = math.ceil(cols / tap_every)
    col_x: list[int] = []
    tap_x: list[int] = []     # len = n_blocks + 1 (Tap_0 .. Tap_B)
    stitch_x: list[int] = []  # len = n_blocks     (Stitch_0 .. Stitch_{B-1})
    block_ranges: list[tuple[int, int]] = []  # (c_start, c_end)

    cur_x = margin_l
    tap_x.append(cur_x)
    c_idx = 0
    for b in range(n_blocks):
        c_start = c_idx
        c_end = min(cols, c_idx + tap_every)
        block_ranges.append((c_start, c_end))
        cur_x += dx_tap_to_col
        for c in range(c_start, c_end):
            col_x.append(cur_x)
            if c + 1 < c_end:
                cur_x += xp
        cur_x += dx_col_to_st
        stitch_x.append(cur_x)
        cur_x += dx_st_to_tap
        tap_x.append(cur_x)
        c_idx = c_end

    total_w = cur_x + margin_r
    # Snap total width to 10 nm grid
    total_w = ((total_w + 9) // 10) * 10

    # Vertical layout (nm):
    #   y = 0 .. 1400          : Bottom VSS Metal3 rail (y=200..1400) & BL[c] M2 pin ports (y=0..1000)
    #   y = y_slot0            : Slot 0 (bottom Drain slot)
    #   y_wl(r) = y_slot0 + r*yp + yp//2
    #   y_slot(s) = y_slot0 + s*yp  (s = 0..rows; even=Drain, odd=VSS)
    #   Above top slot (s=rows): gap >= nwell_sp_n + nwell_enc_p -> PMOS Precharge strip -> Top VDD Metal3 rail
    y_vss_rail_0 = 200
    y_vss_rail_1 = y_vss_rail_0 + PWR_W  # 1400
    y_slot0 = y_vss_rail_1 + 1000        # 2400 (ample clearance above bottom rail & BL pins)

    def y_slot(s: int) -> int:
        return y_slot0 + s * yp

    def y_wl(r: int) -> int:
        return y_slot0 + r * yp + yp // 2

    top_ncomp_y = y_slot(rows) + CO_SZ // 2 + CO_OV_C
    # NWELL bottom edge must clear top NCOMP by >= nwell_sp_n (DF.16) and top Poly2/NPLUS cleanly
    y_nwell_0 = top_ncomp_y + rule['nwell_sp_n'] + 200
    # Snap to 10 nm
    y_nwell_0 = ((y_nwell_0 + 9) // 10) * 10

    # 4-finger stacked PMOS precharge geometry inside NWELL (N_PRE = 4 parallel fingers):
    #   Slots s = 0..N_PRE: even slots (0, 2, 4) = BL[c] drains -> M1/Via1 -> M2 BL[c]
    #                       odd  slots (1, 3)    = VDD sources -> M1 VDD rail -> N-well tap
    #   Gates f = 0..N_PRE-1: Poly2 + M3 PRE_B straps tied together at left pin bar
    pl_comp_sp = 300 if rule['dualgate'] else 100  # PL.5a_MV=300 nm, PL.5a_LV=100 nm
    pmos_half = max(lp // 2 + CO_OV_C + pl_comp_sp + CO_SZ // 2, 460)
    pmos_half = ((pmos_half + 9) // 10) * 10
    pmos_pitch = 2 * pmos_half
    y_pcomp_0 = y_nwell_0 + rule['nwell_enc_p']
    y_pslot0 = y_pcomp_0 + CO_OV_C + CO_SZ // 2

    def y_pslot(s: int) -> int:
        return y_pslot0 + s * pmos_pitch

    def y_pgate(f: int) -> int:
        return y_pslot0 + f * pmos_pitch + pmos_half

    co_half = CO_SZ // 2
    comp_end = co_half + CO_OV_C
    l_keep = rule['l_keep']
    w_keep = rule['w_keep']

    y_pmos_d = y_pslot(N_PRE)
    y_pcomp_1 = y_pmos_d + comp_end
    y_pre_lo = y_pgate(0) - M3_W // 2
    y_pre_hi = y_pgate(N_PRE - 1) + M3_W // 2

    if use_keeper:
        # Mirrored even/odd staggered 3T crosstalk keeper (0% width growth, <1.5% height growth):
        #   NWELL_1 (shared w/ PRE_B): Band E (even cols) MP_KEEP (shares Slot 4 BL[c]) + VDD_E + MP_KINV
        #   Middle P-sub             : Band E MN_KINV + SHARED VSS M1/M3 rail + Band O MN_KINV
        #   NWELL_2                  : Band O (odd  cols) MP_KINV + VDD_O + MP_KEEP (mirrored)
        k_co_sp = 190  # >= CO.7 (150 nm); DF.6_MV overhang = 190+220+70 = 480 >= 400 nm
        half_keep = ((l_keep // 2 + k_co_sp + co_half + 9) // 10) * 10
        # Bottom half of Band E MP_KEEP must also clear odd-col PRE_B COMP top (y_pmos_d+180) by >= pl_comp_sp (PL.5a)
        half_keep_bot = max(half_keep, ((comp_end + pl_comp_sp + l_keep // 2 + 10 + 9) // 10) * 10)
        half_kinvp = ((lp // 2 + k_co_sp + co_half + 9) // 10) * 10
        half_kinvn_d = ((ln // 2 + k_co_sp + co_half + 9) // 10) * 10
        # MN_KINV gate clears tap_x P-sub tap COMP & opposite-parity COMP at y_mid_vss by >= pl_comp_sp (PL.5a)
        half_kinvn_s = max(half_kinvn_d, ((ln // 2 + pl_comp_sp + comp_end + 10 + 9) // 10) * 10)
        dy_vdd_to_kpg_co = 550  # VDD M1 (+120) + M1.2a (240) + KPG M1 pad half-h (190)
        dy_kpg_co_to_kinvp_g = ((180 + 260 + lp // 2 + 9) // 10) * 10  # Poly2 pad (180) + PL.3a (260) + lp/2
        dy_vdd_to_kinvp_g = dy_vdd_to_kpg_co + dy_kpg_co_to_kinvp_g

        # Band E PMOS inside NWELL_1 (even columns)
        y_e_keep_d = y_pmos_d
        y_e_keep_g = y_e_keep_d + half_keep_bot
        y_e_vdd = y_e_keep_g + half_keep
        y_e_kpg_co = y_e_vdd + dy_vdd_to_kpg_co
        y_e_kinvp_g = y_e_vdd + dy_vdd_to_kinvp_g
        y_e_kinvp_d = y_e_kinvp_g + half_kinvp
        y_e_pcomp_1 = y_e_kinvp_d + comp_end
        y_nwell_1 = y_e_pcomp_1 + rule['nwell_enc_p']

        # Middle P-sub (Band E + shared VSS + Band O)
        y_e_ncomp_0 = y_nwell_1 + rule['nwell_sp_n']
        y_e_kinvn_d = y_e_ncomp_0 + comp_end
        y_e_bl_co = (((y_e_kinvp_d + y_e_kinvn_d) // 2) // 10) * 10
        y_e_kinvn_g = y_e_kinvn_d + half_kinvn_d
        y_mid_vss = y_e_kinvn_g + half_kinvn_s
        y_o_kinvn_g = y_mid_vss + half_kinvn_s
        y_o_kinvn_d = y_o_kinvn_g + half_kinvn_d
        y_o_ncomp_1 = y_o_kinvn_d + comp_end

        # Band O PMOS inside NWELL_2 (odd columns, mirrored)
        y_nwell2_0 = y_o_ncomp_1 + rule['nwell_sp_n']
        y_o_pcomp_0 = y_nwell2_0 + rule['nwell_enc_p']
        y_o_kinvp_d = y_o_pcomp_0 + comp_end
        y_o_bl_co = (((y_o_kinvn_d + y_o_kinvp_d) // 2) // 10) * 10
        y_o_kinvp_g = y_o_kinvp_d + half_kinvp
        y_o_kpg_co = y_o_kinvp_g + dy_kpg_co_to_kinvp_g
        y_o_vdd = y_o_kpg_co + dy_vdd_to_kpg_co
        y_o_keep_g = y_o_vdd + half_keep
        y_o_keep_d = y_o_keep_g + half_keep
        y_o_pcomp_1 = y_o_keep_d + comp_end
        y_nwell2_1 = y_o_pcomp_1 + rule['nwell_enc_p']

        y_top_nwell = y_nwell2_1
        y_vss_mid_0 = y_mid_vss - PWR_W // 2
        y_vss_mid_1 = y_mid_vss + PWR_W // 2
        x_vss_l = 2400
        x_vss_r = tap_x[-1] + 900
    else:
        y_nwell_1 = y_pcomp_1 + rule['nwell_enc_p']
        y_top_nwell = y_nwell_1

    y_vdd_rail_0 = y_top_nwell + 300
    y_vdd_rail_0 = ((y_vdd_rail_0 + 9) // 10) * 10
    y_vdd_rail_1 = y_vdd_rail_0 + PWR_W
    total_h = y_vdd_rail_1 + 1400
    total_h = ((total_h + 9) // 10) * 10

    # -----------------------------------------------------------------------
    # Build GDSII + SPICE simultaneously
    # -----------------------------------------------------------------------
    gds = GdsWriter(array_name)
    gds.box(L_PR_BNDRY, 0, 0, total_w, total_h)

    # Dualgate (55,0) + V5_Xtor (112,1) mark 5V thick-oxide devices (DV.6 >= 240, DV.8 >= 400, PL.11/12)
    if rule['dualgate']:
        dg_x0 = 900
        dg_x1 = tap_x[-1] + 600
        dg_y0 = y_slot0 - CO_SZ // 2 - CO_OV_C - 500
        dg_y1 = y_top_nwell + 500
        gds.box(L_DUALGATE, dg_x0, dg_y0, dg_x1, dg_y1)
        gds.box(L_V5_XTOR, dg_x0, dg_y0, dg_x1, dg_y1)

    # NWELL for PMOS precharge strip (+ Band E keeper PMOS, and NWELL_2 for Band O keeper PMOS)
    nw_x0 = tap_x[0] - 640
    nw_x1 = tap_x[-1] + 640
    gds.box(L_NWELL, nw_x0, y_nwell_0, nw_x1, y_nwell_1)
    if use_keeper:
        gds.box(L_NWELL, nw_x0, y_nwell2_0, nw_x1, y_nwell2_1)

    # Top VDD, bottom VSS, and (if keeper) keeper-zone VSS Metal3 power rails
    gds.box(L_METAL3, 0, y_vss_rail_0, total_w, y_vss_rail_1)
    gds.label(L_M3_LBL, total_w // 2, (y_vss_rail_0 + y_vss_rail_1) // 2, 'VSS')
    gds.box(L_METAL3, 0, y_vdd_rail_0, total_w, y_vdd_rail_1)
    gds.label(L_M3_LBL, total_w // 2, (y_vdd_rail_0 + y_vdd_rail_1) // 2, 'VDD')
    if use_keeper:
        gds.box(L_METAL3, 0, y_vss_mid_0, total_w, y_vss_mid_1)
        gds.label(L_M3_LBL, total_w // 2, y_mid_vss, 'VSS')

    # Horizontal Metal3 wordline straps + WL[r] pins + per-block segmented Poly2 & stitches.
    # Segmenting Poly2 per tap_every-column block keeps Poly2 area/gate ratio << 200 (ANT.1)
    # even on ultra-sparse Transistor-Deletion QAT rows with 1 NMOS in 1,536 columns, while
    # omitting Poly2 & stitch contacts completely on all-1 (0-NMOS) blocks.
    poly_x0 = col_x[0] - wn // 2 - PL_CAP
    poly_x1 = stitch_x[-1] + 220
    row_zeros: list[int] = []
    row_m3_x1: list[int] = []
    for r in range(rows):
        yw = y_wl(r)
        rz = 0
        last_sx = None
        for b, (c_start, c_end) in enumerate(block_ranges):
            blk_z = sum(1 for c in range(c_start, c_end) if grid[r][c] == 0)
            if blk_z:
                rz += blk_z
                sx = stitch_x[b]
                last_sx = sx
                px0 = col_x[c_start] - wn // 2 - PL_CAP
                px1 = sx + 180
                gds.box(L_POLY2, px0, yw - ln // 2, px1, yw + ln // 2)
                gds.cbox(L_POLY2, sx, yw, 360, max(ln, 360))
                gds.cbox(L_CONTACT, sx, yw, CO_SZ, CO_SZ)
                gds.cbox(L_METAL1, sx, yw, M1_PADW, M1_PADH)
                gds.cbox(L_VIA1, sx, yw, V1_SZ, V1_SZ)
                gds.cbox(L_METAL2, sx, yw, M2_PADW, M2_PADH)
                gds.cbox(L_VIA2, sx, yw, V2_SZ, V2_SZ)
        m3_x1 = (last_sx + 240) if last_sx is not None else 1000
        row_zeros.append(rz)
        row_m3_x1.append(m3_x1)
        gds.box(L_METAL3, 0, yw - M3_W // 2, m3_x1, yw + M3_W // 2)
        gds.label(L_M3_LBL, 500, yw, f'WL[{r}]')
        # Integrated N+/P-sub reverse-biased antenna diode on sparse WL rows (eliminates Metal3 ANT.16 forever)
        _wl_gate = rz * (wn * 1e-3) * (ln * 1e-3)
        _m3_side = 2.0 * (m3_x1 * 1e-3 + 150.0) * 0.54
        if rz > 0 and _m3_side / _wl_gate > 250.0:
            xd = 1500
            gds.cbox(L_COMP, xd, yw, 460, 460)
            gds.cbox(L_NPLUS, xd, yw, 820, 820)
            gds.cbox(L_CONTACT, xd, yw, CO_SZ, CO_SZ)
            gds.cbox(L_METAL1, xd, yw, M1_PADW, M1_PADH)
            gds.cbox(L_VIA1, xd, yw, V1_SZ, V1_SZ)
            gds.cbox(L_METAL2, xd, yw, M2_PADW, M2_PADH)
            gds.cbox(L_VIA2, xd, yw, V2_SZ, V2_SZ)

    # Split PRE_B into balanced segments across block boundaries (<= 64 cols/seg, <= 0.16 pF/pin)
    n_blocks = len(block_ranges)
    blocks_per_seg = max(1, min(n_blocks, 64 // tap_every))
    pre_segs: list[tuple[int, int, int, int, int]] = []  # (b0, b1, c0, c1, pin_sx)
    for b0 in range(0, n_blocks, blocks_per_seg):
        b1 = min(n_blocks, b0 + blocks_per_seg)
        c0 = block_ranges[b0][0]
        c1 = block_ranges[b1 - 1][1]
        pin_b = b0 + (b1 - b0) // 2
        pre_segs.append((b0, b1, c0, c1, stitch_x[pin_b]))
    n_pre_seg = len(pre_segs)
    col_to_pre_seg = [0] * cols
    for s_idx, (b0, b1, c0, c1, pin_sx) in enumerate(pre_segs):
        for c_i in range(c0, c1):
            col_to_pre_seg[c_i] = s_idx
        s_px0 = col_x[c0] - wp // 2 - PL_CAP
        s_px1 = stitch_x[b1 - 1] + 180
        s_mx0 = stitch_x[b0] - 240
        s_mx1 = stitch_x[b1 - 1] + 240
        for f in range(N_PRE):
            ypg = y_pgate(f)
            gds.box(L_POLY2, s_px0, ypg - lp // 2, s_px1, ypg + lp // 2)
            gds.box(L_METAL3, s_mx0, ypg - M3_W // 2, s_mx1, ypg + M3_W // 2)
        # Vertical Metal2 bus at pin_sx joining all N_PRE fingers and extending under top VDD M3 rail to top pin edge
        gds.box(L_METAL2, pin_sx - M2_PADW // 2, y_pgate(0) - M2_PADH // 2, pin_sx + M2_PADW // 2, total_h)
        gds.label(L_M2_LBL, pin_sx, total_h - 500, f'PRE_B[{s_idx}]')

    # PRE_B stitch columns (Poly2 -> Contact -> M1 -> Via1 -> M2 -> Via2 -> M3)
    for sx in stitch_x:
        for f in range(N_PRE):
            ypg = y_pgate(f)
            gds.cbox(L_POLY2, sx, ypg, 360, max(lp, 360))
            gds.cbox(L_CONTACT, sx, ypg, CO_SZ, CO_SZ)
            gds.cbox(L_METAL1, sx, ypg, M1_PADW, M1_PADH)
            gds.cbox(L_VIA1, sx, ypg, V1_SZ, V1_SZ)
            gds.cbox(L_METAL2, sx, ypg, M2_PADW, M2_PADH)
            gds.cbox(L_VIA2, sx, ypg, V2_SZ, V2_SZ)

    # Substrate tap columns (PCOMP + PPLUS + M2 vertical VSS trunk) & N-well tap columns (NCOMP + NPLUS + VDD trunk)
    pcomp_tap_w = 640   # 0.64 x 0.36 = 0.2304 um^2 > 0.2025 (DF.9)
    pcomp_tap_h = 360
    vss_m2_w = 380      # >= 0.34 um (avoids V1.4b/V2.3c EOL)
    pplus_y0 = y_slot(1) - pcomp_tap_h // 2 - 200
    pplus_y1 = y_slot(rows - 1 if (rows - 1) & 1 else rows) + pcomp_tap_h // 2 + 200
    ntap_slots = list(range(1, N_PRE, 2))
    ntap_y0 = y_pslot(ntap_slots[0]) - pcomp_tap_h // 2 - 180
    ntap_y1 = (y_e_vdd if use_keeper else y_pslot(ntap_slots[-1])) + pcomp_tap_h // 2 + 180

    for ti, tx in enumerate(tap_x):
        # Continuous vertical M2 VSS trunk from bottom VSS Metal3 rail to top odd VSS slot
        top_vss_slot = rows if (rows & 1) else rows - 1
        gds.box(L_METAL2, tx - vss_m2_w // 2, y_vss_rail_0 + 100, tx + vss_m2_w // 2, y_slot(top_vss_slot) + 220)
        # 2x Via2 into bottom VSS Metal3 rail (600 nm c-c -> 340 nm gap >= 260 nm V2.2a)
        gds.cbox(L_VIA2, tx, y_vss_rail_0 + 300, V2_SZ, V2_SZ)
        gds.cbox(L_VIA2, tx, y_vss_rail_0 + 900, V2_SZ, V2_SZ)
        # Continuous vertical PPLUS strip over all PCOMP substrate taps in this column
        gds.box(L_PPLUS, tx - pcomp_tap_w // 2 - 180, pplus_y0, tx + pcomp_tap_w // 2 + 180, pplus_y1)
        if use_dummy_comp:
            # Continuous PCOMP substrate tap bar lifts local COMP density (+4.5%) & lowers substrate R
            gds.box(
                L_COMP,
                tx - pcomp_tap_w // 2, y_slot(1) - pcomp_tap_h // 2,
                tx + pcomp_tap_w // 2, y_slot(top_vss_slot) + pcomp_tap_h // 2,
            )
        for s in range(1, rows + 1, 2):
            ys = y_slot(s)
            if not use_dummy_comp:
                gds.cbox(L_COMP, tx, ys, pcomp_tap_w, pcomp_tap_h)
            gds.cbox(L_CONTACT, tx, ys, CO_SZ, CO_SZ)
            gds.cbox(L_METAL1, tx, ys, M1_PADW, M1_PADH)
            gds.cbox(L_VIA1, tx, ys, V1_SZ, V1_SZ)

        # N-well taps at odd PMOS source slots (+ Band E VDD if keeper) inside NWELL_1
        gds.box(L_NPLUS, tx - pcomp_tap_w // 2 - 180, ntap_y0, tx + pcomp_tap_w // 2 + 180, ntap_y1)
        ntap_ys_nw1 = [y_pslot(s) for s in ntap_slots] + ([y_e_vdd] if use_keeper else [])
        for ys in ntap_ys_nw1:
            gds.cbox(L_COMP, tx, ys, pcomp_tap_w, pcomp_tap_h)
            gds.cbox(L_CONTACT, tx, ys, CO_SZ, CO_SZ)
            gds.cbox(L_METAL1, tx, ys, M1_PADW, M1_PADH)
            gds.cbox(L_VIA1, tx, ys, V1_SZ, V1_SZ)
        if use_keeper:
            # Keeper Middle P-sub tap at (tx, y_mid_vss) -> ties into horizontal VSS M1 rail (NO Via1: M2 is VDD!)
            gds.cbox(L_PPLUS, tx, y_mid_vss, pcomp_tap_w + 360, pcomp_tap_h + 400)
            gds.cbox(L_COMP, tx, y_mid_vss, pcomp_tap_w, pcomp_tap_h)
            gds.cbox(L_CONTACT, tx, y_mid_vss, CO_SZ, CO_SZ)
            gds.cbox(L_METAL1, tx, y_mid_vss, M1_PADW, M1_PADH)
            # Keeper NWELL_2 N-well tap at (tx, y_o_vdd) -> ties into Band O VDD M1 rail & vertical M2 VDD trunk
            gds.cbox(L_NPLUS, tx, y_o_vdd, pcomp_tap_w + 360, pcomp_tap_h + 400)
            gds.cbox(L_COMP, tx, y_o_vdd, pcomp_tap_w, pcomp_tap_h)
            gds.cbox(L_CONTACT, tx, y_o_vdd, CO_SZ, CO_SZ)
            gds.cbox(L_METAL1, tx, y_o_vdd, M1_PADW, M1_PADH)
            gds.cbox(L_VIA1, tx, y_o_vdd, V1_SZ, V1_SZ)
        gds.box(L_METAL2, tx - vss_m2_w // 2, y_pslot(ntap_slots[0]) - 220, tx + vss_m2_w // 2, y_vdd_rail_1 - 100)
        gds.cbox(L_VIA2, tx, y_vdd_rail_0 + 300, V2_SZ, V2_SZ)
        gds.cbox(L_VIA2, tx, y_vdd_rail_0 + 900, V2_SZ, V2_SZ)

    if use_keeper:
        # Left & right vertical M2 VSS side trunks connecting bottom VSS M3 rail to keeper VSS M3 & M1 rails
        for xv in (x_vss_l, x_vss_r):
            gds.box(L_METAL2, xv - vss_m2_w // 2, y_vss_rail_0 + 100, xv + vss_m2_w // 2, y_vss_mid_1 - 100)
            gds.cbox(L_VIA2, xv, y_vss_rail_0 + 300, V2_SZ, V2_SZ)
            gds.cbox(L_VIA2, xv, y_vss_rail_0 + 900, V2_SZ, V2_SZ)
            gds.cbox(L_VIA2, xv, y_mid_vss - 300, V2_SZ, V2_SZ)
            gds.cbox(L_VIA2, xv, y_mid_vss + 300, V2_SZ, V2_SZ)
            gds.cbox(L_METAL1, xv, y_mid_vss, M1_PADW, M1_PADH)
            gds.cbox(L_VIA1, xv, y_mid_vss, V1_SZ, V1_SZ)
        # Continuous horizontal keeper VSS M1 rail spanning left trunk to right trunk
        gds.box(L_METAL1, x_vss_l - M1_PADW // 2, y_mid_vss - M1_VSS // 2, x_vss_r + M1_PADW // 2, y_mid_vss + M1_VSS // 2)
        # Interior VSS M3->M2->M1 strap ties at every non-PRE_B-pin stitch column
        pin_sx_set = {pin_sx for (_, _, _, _, pin_sx) in pre_segs}
        for sx in stitch_x:
            if sx not in pin_sx_set:
                gds.cbox(L_METAL1, sx, y_mid_vss, M1_PADW, M1_PADH)
                gds.cbox(L_VIA1, sx, y_mid_vss, V1_SZ, V1_SZ)
                gds.cbox(L_METAL2, sx, y_mid_vss, M2_PADW, M2_PADH)
                gds.cbox(L_VIA2, sx, y_mid_vss, V2_SZ, V2_SZ)

    # Per-block NPLUS / PPLUS implant boxes + horizontal M1 VSS & VDD rails
    nplus_y0 = y_slot0 - CO_SZ // 2 - CO_OV_C - 240
    nplus_y1 = top_ncomp_y + 240
    for b, (c_start, c_end) in enumerate(block_ranges):
        bx0 = col_x[c_start] - wn // 2 - 240
        bx1 = col_x[c_end - 1] + wn // 2 + 240
        # NPLUS over NMOS bitcell array block (NP.5a >= 230 gate overlap, NP.5b >= 160 COMP overlap)
        gds.box(L_NPLUS, bx0, nplus_y0, bx1, nplus_y1)
        # PPLUS over PMOS precharge (+ Band E keeper PMOS if enabled) inside NWELL_1
        pplus_nw1_y1 = (y_e_pcomp_1 + 240) if use_keeper else (y_pcomp_1 + 200)
        gds.box(L_PPLUS, bx0, y_pcomp_0 - 200, bx1, pplus_nw1_y1)
        if use_keeper:
            # NPLUS over Middle P-sub keeper NMOS (Band E + Band O)
            gds.box(L_NPLUS, bx0, y_e_ncomp_0 - 240, bx1, y_o_ncomp_1 + 240)
            # PPLUS over NWELL_2 Band O keeper PMOS (if this block has any odd column)
            if any((c & 1) == 1 for c in range(c_start, c_end)):
                gds.box(L_PPLUS, bx0, y_o_pcomp_0 - 240, bx1, y_o_pcomp_1 + 240)
        # Horizontal M1 VSS rails (from Tap_b to last column of Block_b; stops >= 360 nm before Stitch_b)
        vss_x0 = tap_x[b]
        vss_x1 = col_x[c_end - 1] + CO_SZ // 2 + 80
        for s in range(1, rows + 1, 2):
            ys = y_slot(s)
            gds.box(L_METAL1, vss_x0, ys - M1_VSS // 2, vss_x1, ys + M1_VSS // 2)
        # Horizontal M1 VDD rails at odd PMOS source slots (+ keeper VDD_E and VDD_O rails)
        vdd_m1_ys = [y_pslot(s) for s in ntap_slots] + ([y_e_vdd, y_o_vdd] if use_keeper else [])
        for ys in vdd_m1_ys:
            gds.box(L_METAL1, vss_x0, ys - M1_VSS // 2, vss_x1, ys + M1_VSS // 2)

    # Bitline columns (vertical M2 BL[c], NMOS bitcells for bit==0, PMOS precharge transistor)
    n_zero_bits = 0
    spice_lines: list[str] = [
        f'* GF180MCU {voltage} 1T NOR Mask-ROM Array generated by Permacast gf180_rom.py',
        f'* Source: {hex_path.name} ({len(words)} words x {word_bits}b, array {rows}x{cols}, col_mux={col_mux})',
    ]
    ports = ['VDD', 'VSS'] + [f'PRE_B[{s}]' for s in range(n_pre_seg)] + [f'WL[{r}]' for r in range(rows)] + [f'BL[{c}]' for c in range(cols)]
    spice_lines.append('.subckt ' + array_name + ' ' + ' '.join(ports))

    w_n_um = f'{wn / 1000:.3f}u'
    l_n_um = f'{ln / 1000:.3f}u'
    w_p_um = f'{wp / 1000:.3f}u'
    l_p_um = f'{lp / 1000:.3f}u'
    w_kp_um = f'{w_keep / 1000:.3f}u'
    l_kp_um = f'{l_keep / 1000:.3f}u'

    # Gate-free, contact-free floating dummy COMP islands inside omitted logic-1 bitcells
    # (zero BL/WL cap, zero LVS devices, zero COMP holes, lifts sparse-bank COMP >= 25% DCF.1b)
    n_dummy_comp = 0
    if use_dummy_comp:
        df3a = 360 if rule['dualgate'] else 280
        min_comp_w = 300 if rule['dualgate'] else 220
        wl_bar_h = yp - 2 * comp_end - 2 * df3a  # 480 nm in 5p0; < 0 in 3p3
        for c_start, c_end in block_ranges:
            # 1) Slot-band horizontal floating COMP bars (h = 360 nm) across contiguous free runs (>= 2 cols)
            for s in range(rows + 1):
                ys = y_slot(s)
                run_start = None
                for c_i in range(c_start, c_end + 1):
                    is_free = (
                        c_i < c_end
                        and (s == 0 or grid[s - 1][c_i] == 1)
                        and (s == rows or grid[s][c_i] == 1)
                    )
                    if is_free and run_start is None:
                        run_start = c_i
                    elif not is_free and run_start is not None:
                        if c_i - run_start >= 2:
                            dx0 = col_x[run_start] - wn // 2
                            dx1 = col_x[c_i - 1] + wn // 2
                            if (dx1 - dx0) * (2 * comp_end) >= 210_000:
                                gds.box(L_COMP, dx0, ys - comp_end, dx1, ys + comp_end)
                                n_dummy_comp += 1
                        run_start = None
            # 2) Poly2-free row-band floating COMP bars (5p0: h = 480 nm) on all-1 blocks (blk_z == 0)
            if wl_bar_h >= min_comp_w:
                dx0 = col_x[c_start] - wn // 2
                dx1 = col_x[c_end - 1] + wn // 2
                if (dx1 - dx0) >= min_comp_w and (dx1 - dx0) * wl_bar_h >= 210_000:
                    for r in range(rows):
                        if all(grid[r][c_i] == 1 for c_i in range(c_start, c_end)):
                            yw = y_wl(r)
                            gds.box(L_COMP, dx0, yw - wl_bar_h // 2, dx1, yw + wl_bar_h // 2)
                            n_dummy_comp += 1

    # Keeper horizontal track offsets (all clear DF.3a, PL.3a, PL.4, PL.5a, CO.8, M1.2a in 3p3 & 5p0)
    k_dx_kpg = 670 if rule['dualgate'] else 480
    k_dx_kpg_poly = 600 if rule['dualgate'] else 480
    k_dx_kpg_m1 = 670 if rule['dualgate'] else 560
    k_dx_bl_poly = 600 if rule['dualgate'] else 400
    k_poly_jog = 220
    k_endcap = 230 if rule['dualgate'] else 220

    for c in range(cols):
        cx = col_x[c]
        # Continuous vertical Metal2 bitline from bottom pin (y=0) up to top drain/gate contact
        if use_keeper:
            bl_m2_top = (y_e_bl_co if (c & 1) == 0 else y_o_keep_d) + 200
        else:
            bl_m2_top = y_pmos_d + 200
        gds.box(L_METAL2, cx - M2_W // 2, 0, cx + M2_W // 2, bl_m2_top)
        gds.label(L_M2_LBL, cx, 500, f'BL[{c}]')

        # 4-finger stacked PMOS precharge transistor at top of bitline (N_PRE parallel fingers)
        # For even cols with keeper, extend PCOMP continuously up through MP_KEEP_E & MP_KINV_E!
        pcomp_top_c = y_e_pcomp_1 if (use_keeper and (c & 1) == 0) else y_pcomp_1
        gds.box(L_COMP, cx - wp // 2, y_pcomp_0, cx + wp // 2, pcomp_top_c)
        for s in range(N_PRE + 1):
            ys = y_pslot(s)
            gds.cbox(L_CONTACT, cx, ys, CO_SZ, CO_SZ)
            if (s & 1) == 0:  # Even slot = BL[c] drain -> M1 pad + Via1 to vertical M2 BL[c]
                gds.cbox(L_METAL1, cx, ys, M1_PADW, M1_PADH)
                gds.cbox(L_VIA1, cx, ys, V1_SZ, V1_SZ)
        for f in range(N_PRE):
            spice_lines.append(
                f'MP_{c}_{f} BL[{c}] PRE_B[{col_to_pre_seg[c]}] VDD VDD {rule["pmos"]} w={w_p_um} l={l_p_um}'
            )

        if use_keeper:
            is_even = (c & 1) == 0
            x_kpg = cx + k_dx_kpg
            x_kpg_poly = cx + k_dx_kpg_poly
            x_kpg_m1 = cx + k_dx_kpg_m1
            x_bl_poly = cx - k_dx_bl_poly

            if is_even:
                yk_keep_g = y_e_keep_g
                yk_vdd = y_e_vdd
                yk_kpg_co = y_e_kpg_co
                yk_kinvp_g = y_e_kinvp_g
                yk_kinvp_d = y_e_kinvp_d
                yk_bl_co = y_e_bl_co
                yk_kinvn_d = y_e_kinvn_d
                yk_kinvn_g = y_e_kinvn_g
                # MN_KINV_E NCOMP in Middle P-sub
                gds.box(L_COMP, cx - wn // 2, y_e_ncomp_0, cx + wn // 2, y_mid_vss + comp_end)
            else:
                yk_keep_g = y_o_keep_g
                yk_vdd = y_o_vdd
                yk_kpg_co = y_o_kpg_co
                yk_kinvp_g = y_o_kinvp_g
                yk_kinvp_d = y_o_kinvp_d
                yk_bl_co = y_o_bl_co
                yk_kinvn_d = y_o_kinvn_d
                yk_kinvn_g = y_o_kinvn_g
                # MN_KINV_O NCOMP in Middle P-sub & Band O PCOMP in NWELL_2
                gds.box(L_COMP, cx - wn // 2, y_mid_vss - comp_end, cx + wn // 2, y_o_ncomp_1)
                gds.box(L_COMP, cx - wp // 2, y_o_pcomp_0, cx + wp // 2, y_o_pcomp_1)
                # MP_KEEP_O drain (BL[c]) at y_o_keep_d -> Contact + M1 pad + Via1 to M2 BL[c]
                gds.cbox(L_CONTACT, cx, y_o_keep_d, CO_SZ, CO_SZ)
                gds.cbox(L_METAL1, cx, y_o_keep_d, M1_PADW, M1_PADH)
                gds.cbox(L_VIA1, cx, y_o_keep_d, V1_SZ, V1_SZ)

            # Shared VDD source contact (MP_KEEP / MP_KINV) & shared VSS source contact (MN_KINV)
            gds.cbox(L_CONTACT, cx, yk_vdd, CO_SZ, CO_SZ)
            gds.cbox(L_CONTACT, cx, y_mid_vss, CO_SZ, CO_SZ)
            # MP_KINV drain & MN_KINV drain contacts (KP_G[c])
            gds.cbox(L_CONTACT, cx, yk_kinvp_d, CO_SZ, CO_SZ)
            gds.cbox(L_CONTACT, cx, yk_kinvn_d, CO_SZ, CO_SZ)

            # KP_G[c] Poly2: MP_KEEP gate + vertical jog to Poly2 contact at (x_kpg, yk_kpg_co)
            gds.box(L_POLY2, cx - wp // 2 - k_endcap, yk_keep_g - l_keep // 2,
                    x_kpg_poly + k_poly_jog // 2, yk_keep_g + l_keep // 2)
            gds.box(L_POLY2, x_kpg_poly - k_poly_jog // 2, min(yk_keep_g, yk_kpg_co),
                    x_kpg_poly + k_poly_jog // 2, max(yk_keep_g, yk_kpg_co))
            gds.cbox(L_POLY2, x_kpg, yk_kpg_co, 360, 360)
            gds.cbox(L_CONTACT, x_kpg, yk_kpg_co, CO_SZ, CO_SZ)

            # KP_G[c] Metal1: connects Poly2 contact (x_kpg, yk_kpg_co) to MP_KINV drain & MN_KINV drain
            gds.cbox(L_METAL1, x_kpg, yk_kpg_co, 400, 380)
            if x_kpg_m1 != x_kpg:
                gds.box(L_METAL1, min(x_kpg, x_kpg_m1) - 120, yk_kpg_co - 120,
                        max(x_kpg, x_kpg_m1) + 120, yk_kpg_co + 120)
            gds.box(L_METAL1, x_kpg_m1 - 120, min(yk_kpg_co, yk_kinvn_d) - 120,
                    x_kpg_m1 + 120, max(yk_kpg_co, yk_kinvn_d) + 120)
            gds.cbox(L_METAL1, cx, yk_kinvp_d, 380, 380)
            gds.box(L_METAL1, cx, yk_kinvp_d - 120, x_kpg_m1 + 120, yk_kinvp_d + 120)
            gds.cbox(L_METAL1, cx, yk_kinvn_d, 380, 380)
            gds.box(L_METAL1, cx, yk_kinvn_d - 120, x_kpg_m1 + 120, yk_kinvn_d + 120)

            # BL[c] Poly2: MP_KINV gate + MN_KINV gate + left vertical spine + center contact to M2 BL[c]
            gds.box(L_POLY2, x_bl_poly - k_poly_jog // 2, yk_kinvp_g - lp // 2,
                    cx + wp // 2 + k_endcap, yk_kinvp_g + lp // 2)
            gds.box(L_POLY2, x_bl_poly - k_poly_jog // 2, yk_kinvn_g - ln // 2,
                    cx + wn // 2 + k_endcap, yk_kinvn_g + ln // 2)
            gds.box(L_POLY2, x_bl_poly - k_poly_jog // 2, min(yk_kinvp_g, yk_kinvn_g),
                    x_bl_poly + k_poly_jog // 2, max(yk_kinvp_g, yk_kinvn_g))
            k_bl_stub_half = (k_poly_jog // 2) if rule['dualgate'] else 180
            gds.box(L_POLY2, x_bl_poly - k_poly_jog // 2, yk_bl_co - k_bl_stub_half,
                    cx + 180, yk_bl_co + k_bl_stub_half)
            gds.cbox(L_POLY2, cx, yk_bl_co, 360, 360)
            gds.cbox(L_CONTACT, cx, yk_bl_co, CO_SZ, CO_SZ)
            gds.cbox(L_METAL1, cx, yk_bl_co, 380, 380)
            gds.cbox(L_VIA1, cx, yk_bl_co, V1_SZ, V1_SZ)

            # Emit exact keeper MOSFETs in SPICE netlist for 100% flat Level 1 LVS match
            spice_lines.append(f'MP_KEEP_{c} BL[{c}] KP_G[{c}] VDD VDD {rule["pmos"]} w={w_kp_um} l={l_kp_um}')
            spice_lines.append(f'MP_KINV_{c} KP_G[{c}] BL[{c}] VDD VDD {rule["pmos"]} w={w_p_um} l={l_p_um}')
            spice_lines.append(f'MN_KINV_{c} KP_G[{c}] BL[{c}] VSS VSS {rule["nmos"]} w={w_n_um} l={l_n_um}')

        # Contiguous runs of bit==0 rows -> merged NCOMP strips + shared source/drain contacts
        r = 0
        active_slots: set[int] = set()
        while r < rows:
            if grid[r][c] == 0:
                r0 = r
                while r < rows and grid[r][c] == 0:
                    active_slots.add(r)
                    active_slots.add(r + 1)
                    spice_lines.append(
                        f'MN_{r}_{c} BL[{c}] WL[{r}] VSS VSS {rule["nmos"]} w={w_n_um} l={l_n_um}'
                    )
                    n_zero_bits += 1
                    r += 1
                r1 = r - 1
                cy0 = y_slot(r0) - CO_SZ // 2 - CO_OV_C
                cy1 = y_slot(r1 + 1) + CO_SZ // 2 + CO_OV_C
                gds.box(L_COMP, cx - wn // 2, cy0, cx + wn // 2, cy1)
            else:
                r += 1

        for s in sorted(active_slots):
            ys = y_slot(s)
            gds.cbox(L_CONTACT, cx, ys, CO_SZ, CO_SZ)
            if (s & 1) == 0:  # Even slot = Drain -> M1 pad + Via1 to vertical M2 BL[c]
                gds.cbox(L_METAL1, cx, ys, M1_PADW, M1_PADH)
                gds.cbox(L_VIA1, cx, ys, V1_SZ, V1_SZ)

    spice_lines.append('.ends ' + array_name)
    spice_lines.append('.end')

    gds_path = out_dir / f'{array_name}.gds'
    spice_path = out_dir / f'{array_name}.spice'
    gds.write(gds_path)
    spice_path.write_text('\n'.join(spice_lines) + '\n')

    # -----------------------------------------------------------------------
    # BSIM3-calibrated timing & energy model (fitted to ngspice gf180mcuD runs)
    # -----------------------------------------------------------------------
    vdd = rule['vdd']
    wl_len_um = total_w * 1e-3
    r_wl_m3 = R_METAL_SQ * (wl_len_um / (M3_W * 1e-3))
    c_wl_m3_ff = wl_len_um * (C_METAL_A * (M3_W * 1e-3) + 2.0 * C_METAL_F) * 1e15
    poly_seg_um = 0.5 * tap_every * (xp * 1e-3)
    r_poly_seg = R_POLY_SQ * (poly_seg_um / (ln * 1e-3)) + 3.0 * R_VIA
    bl_len_um = (y_o_keep_d if use_keeper else y_pmos_d) * 1e-3
    c_bl_m2_ff = bl_len_um * (C_METAL_A * (M2_W * 1e-3) + 2.0 * C_METAL_F) * 1e15

    col_zeros = [sum(1 for r in range(rows) if grid[r][c] == 0) for c in range(cols)]
    max_row_zeros = max(row_zeros)
    avg_row_zeros = n_zero_bits / rows
    max_col_zeros = max(col_zeros)
    avg_col_zeros = n_zero_bits / cols
    c_m3_ff_per_um = (C_METAL_A * (M3_W * 1e-3) + 2.0 * C_METAL_F) * 1e15
    slew_idx = (0.05, 0.25, 0.75, 1.50, 3.00)
    load_idx_ff = (5.0, 25.0, 50.0)

    def eval_corner(ck: str) -> dict:
        p = rule['corners'][ck]
        c_wl_rows_ff = [
            max(0.5, (row_m3_x1[r] * 1e-3) * c_m3_ff_per_um + row_zeros[r] * p['c_gate_n_ff'])
            for r in range(rows)
        ]
        c_wl_worst_ff = max(c_wl_rows_ff)
        c_wl_avg_ff = sum(c_wl_rows_ff) / rows
        c_pre_segs_ff = []
        for b0, b1, c0, c1, pin_sx in pre_segs:
            seg_len_um = (stitch_x[b1 - 1] - stitch_x[b0] + 480) * 1e-3
            seg_cols = c1 - c0
            c_pre_segs_ff.append(N_PRE * seg_len_um * c_m3_ff_per_um + N_PRE * seg_cols * p['c_gate_p_ff'])
        c_pre_ff = sum(c_pre_segs_ff)
        c_pre_seg_max_ff = max(c_pre_segs_ff)
        c_keep_bl_ff = (p['c_drain_ff'] + p['c_gate_p_ff'] + p['c_gate_n_ff']) if use_keeper else 0.0
        c_bl_cols_ff = [c_bl_m2_ff + col_zeros[c] * p['c_drain_ff'] + p['c_pre_drain_ff'] + c_keep_bl_ff for c in range(cols)]
        c_bl_worst_ff = max(c_bl_cols_ff)
        c_bl_avg_ff = sum(c_bl_cols_ff) / cols
        t_wl_ns = 0.69 * (0.5 * r_wl_m3 * c_wl_worst_ff * 1e-6)
        r_pre_seg = R_METAL_SQ * ((total_w * 1e-3 / n_pre_seg) / (M3_W * 1e-3))
        t_pre_rc_ns = 0.69 * ((0.5 * r_pre_seg + r_poly_seg) / N_PRE) * c_pre_seg_max_ff * 1e-6
        # BSIM3-measured keeper discharge delay increment (exact +1.36 ns @ 5V ss, +0.304 ns @ 3.3V ss)
        t_keep_acc_ns = (
            rule['keeper_ss_dt_ns'] * (p['rn_acc'] / rule['corners']['ss']['rn_acc'])
            if use_keeper else 0.0
        )

        def delay_lut_for_cbl(c_bl_ff: float, r_kohm: float, k_slew: float, t0: float, t_rc: float) -> list[list[float]]:
            rows_lut = []
            for slew in slew_idx:
                vals = []
                for cl_ff in load_idx_ff:
                    ct = c_bl_ff + cl_ff
                    vals.append(max(0.05, r_kohm * ct * 1e-3 + k_slew * slew + t0 + t_rc))
                rows_lut.append(vals)
            return rows_lut

        acc_lut = delay_lut_for_cbl(c_bl_worst_ff, p['rn_acc'], p['ks_acc'], p['t0_acc'], t_wl_ns + t_keep_acc_ns)
        fall_lut = delay_lut_for_cbl(c_bl_worst_ff, p['rn_fall'], p['ks_fall'], p['t0_fall'], 0.0)
        pre_lut = delay_lut_for_cbl(c_bl_worst_ff, p['rp_pre'], p['ks_pre'], p['t0_pre'], t_pre_rc_ns)
        rise_lut = delay_lut_for_cbl(c_bl_worst_ff, p['rp_rise'], p['ks_rise'], p['t0_rise'], 0.0)

        # Reference operating point: 0.25 ns input slew, 15 fF BL output load
        c_ref = c_bl_worst_ff + 15.0
        t_acc_ns = max(0.05, p['rn_acc'] * c_ref * 1e-3 + p['ks_acc'] * 0.25 + p['t0_acc'] + t_wl_ns + t_keep_acc_ns)
        t_fall_ns = max(0.05, p['rn_fall'] * c_ref * 1e-3 + p['ks_fall'] * 0.25 + p['t0_fall'])
        t_pre50_ns = max(0.05, p['rp_pre'] * c_ref * 1e-3 + p['ks_pre'] * 0.25 + p['t0_pre'] + t_pre_rc_ns)
        t_rise_ns = max(0.05, p['rp_rise'] * c_ref * 1e-3 + p['ks_rise'] * 0.25 + p['t0_rise'])
        t_pre90_ns = t_pre50_ns + 0.65 * t_rise_ns
        # Two-phase 50% duty-cycle Fmax: each half-cycle must cover evaluate+mux or full precharge
        half_cycle_ns = max(t_acc_ns + 1.5, t_pre90_ns + 0.5)
        fmax_mhz = 1000.0 / max(2.0 * half_cycle_ns, 1.0)
        # Dynamic energy per row read (fJ): switching 0-bitlines (+ keeper contention) + 1 WL + PRE_B
        v2 = p['vdd'] ** 2
        e_keep_bl_fj = (
            rule['keeper_tt_e_bl_fj'] * (v2 / (rule['vdd'] ** 2))
            if use_keeper else 0.0
        )
        e_bl_fj = (c_bl_avg_ff + 15.0) * v2 + e_keep_bl_fj
        e_wl_fj = c_wl_avg_ff * v2
        e_pre_fj = c_pre_ff * v2
        e_row_fj = avg_row_zeros * e_bl_fj + e_wl_fj + e_pre_fj
        return dict(
            corner=p['name'], vdd=p['vdd'], temp=p['temp'],
            c_wl_ff=c_wl_worst_ff, c_pre_ff=c_pre_ff, c_bl_ff=c_bl_worst_ff,
            t_wl_ns=t_wl_ns, t_keep_acc_ns=t_keep_acc_ns, t_access_ns=t_acc_ns, t_fall_ns=t_fall_ns,
            t_precharge_ns=t_pre50_ns, t_pre90_ns=t_pre90_ns, t_rise_ns=t_rise_ns,
            est_fmax_mhz=fmax_mhz,
            e_bl_fj=e_bl_fj, e_keep_bl_fj=e_keep_bl_fj, e_row_fj=e_row_fj,
            energy_per_array_bit_fj=e_row_fj / cols,
            energy_per_word_bit_fj=e_row_fj / word_bits,
            c_wl_rows_ff=c_wl_rows_ff, c_pre_segs_ff=c_pre_segs_ff, c_bl_cols_ff=c_bl_cols_ff,
            t_pre_rc_ns=t_pre_rc_ns, params=p,
            acc_lut=acc_lut, fall_lut=fall_lut, pre_lut=pre_lut, rise_lut=rise_lut,
        )

    corners_eval = {ck: eval_corner(ck) for ck in ('tt', 'ss', 'ff')}
    tt = corners_eval['tt']
    ss = corners_eval['ss']

    # -----------------------------------------------------------------------
    # Write LEF 5.7 abstract view
    # -----------------------------------------------------------------------
    def um(nm: int) -> str:
        return f'{nm / 1000:.3f}'

    lef = [
        'VERSION 5.7 ;',
        '  DIVIDERCHAR "/" ;',
        '  BUSBITCHARS "[]" ;',
        f'MACRO {array_name}',
        '  CLASS BLOCK ;',
        f'  FOREIGN {array_name} ;',
        '  ORIGIN 0.000 0.000 ;',
        f'  SIZE {um(total_w)} BY {um(total_h)} ;',
        '  SYMMETRY X Y ;',
    ]
    # Power pins
    lef += [
        '  PIN VDD',
        '    DIRECTION INOUT ;',
        '    USE POWER ;',
        '    SHAPE ABUTMENT ;',
        '    PORT',
        '      LAYER Metal3 ;',
        f'        RECT 0.000 {um(y_vdd_rail_0)} {um(total_w)} {um(y_vdd_rail_1)} ;',
        '    END',
        '  END VDD',
        '  PIN VSS',
        '    DIRECTION INOUT ;',
        '    USE GROUND ;',
        '    SHAPE ABUTMENT ;',
        '    PORT',
        '      LAYER Metal3 ;',
        f'        RECT 0.000 {um(y_vss_rail_0)} {um(total_w)} {um(y_vss_rail_1)} ;',
        *(
            [f'        RECT 0.000 {um(y_vss_mid_0)} {um(total_w)} {um(y_vss_mid_1)} ;']
            if use_keeper else []
        ),
        '    END',
        '  END VSS',
    ]
    # Segmented PRE_B[0..n_pre_seg-1] pins on top edge Metal2 (<= 64 cols/seg)
    nmos_gate_um2 = (wn * 1e-3) * (ln * 1e-3)
    pmos_gate_um2 = (wp * 1e-3) * (lp * 1e-3)
    for s_idx, (b0, b1, c0, c1, pin_sx) in enumerate(pre_segs):
        seg_gate_area = N_PRE * (c1 - c0) * pmos_gate_um2
        lef += [
            f'  PIN PRE_B[{s_idx}]',
            '    DIRECTION INPUT ;',
            '    USE SIGNAL ;',
            f'    ANTENNAGATEAREA {seg_gate_area:.4f} LAYER Metal2 ;',
            '    PORT',
            '      LAYER Metal2 ;',
            f'        RECT {um(pin_sx - M2_PADW // 2)} {um(total_h - 1000)} {um(pin_sx + M2_PADW // 2)} {um(total_h)} ;',
            '    END',
            f'  END PRE_B[{s_idx}]',
        ]
    # WL[r] pins (exact per-row gate area so ultra-sparse QAT rows get accurate antenna checks)
    sparse_wl_rows: list[int] = []
    for r in range(rows):
        yw = y_wl(r)
        rz = row_zeros[r]
        wl_gate_r = rz * nmos_gate_um2
        m3_side_r = 2.0 * (row_m3_x1[r] * 1e-3 + M3_W * 1e-3) * 0.54
        has_int_diode = bool(rz > 0 and (2.0 * (row_m3_x1[r] * 1e-3 + 150.0) * 0.54) / wl_gate_r > 250.0)
        if has_int_diode:
            sparse_wl_rows.append(r)
        ant_lines = (
            [
                f'    ANTENNAGATEAREA {wl_gate_r:.4f} LAYER Metal3 ;',
                f'    ANTENNAPARTIALMETALSIDEAREA {m3_side_r:.4f} LAYER Metal3 ;',
                *(["    ANTENNADIFFAREA 0.2116 LAYER Metal3 ;"] if has_int_diode else []),
            ]
            if rz > 0 else []
        )
        lef += [
            f'  PIN WL[{r}]',
            '    DIRECTION INPUT ;',
            '    USE SIGNAL ;',
            *ant_lines,
            '    PORT',
            '      LAYER Metal3 ;',
            f'        RECT 0.000 {um(yw - M3_W // 2)} 1.000 {um(yw + M3_W // 2)} ;',
            '    END',
            f'  END WL[{r}]',
        ]
    # BL[c] pins
    for c in range(cols):
        cx = col_x[c]
        lef += [
            f'  PIN BL[{c}]',
            '    DIRECTION OUTPUT ;',
            '    USE SIGNAL ;',
            '    PORT',
            '      LAYER Metal2 ;',
            f'        RECT {um(cx - M2_W // 2)} 0.000 {um(cx + M2_W // 2)} 1.000 ;',
            '    END',
            f'  END BL[{c}]',
        ]
    # Obstructions (M1 full, M2 above pins + vertical VSS tap trunks down to bottom rail, M3 right of pins)
    m2_bot_trunks = list(tap_x) + ([x_vss_l, x_vss_r] if use_keeper else [])
    m3_obs_top = (y_vss_mid_0 - 200) if use_keeper else (y_vdd_rail_0 - 200)
    lef += [
        '  OBS',
        '    LAYER Metal1 ;',
        f'      RECT 0.000 0.000 {um(total_w)} {um(total_h)} ;',
        '    LAYER Metal2 ;',
        f'      RECT 0.000 1.200 {um(total_w)} {um(total_h - 1300)} ;',
        *[
            f'      RECT {um(tx - vss_m2_w // 2)} {um(y_vss_rail_0 + 100)} {um(tx + vss_m2_w // 2)} 1.200 ;'
            for tx in m2_bot_trunks
        ],
        '    LAYER Metal3 ;',
        f'      RECT 1.200 {um(y_vss_rail_1 + 200)} {um(total_w)} {um(m3_obs_top)} ;',
        '  END',
        f'END {array_name}',
        'END LIBRARY',
    ]
    lef_path = out_dir / f'{array_name}.lef'
    lef_path.write_text('\n'.join(lef) + '\n')

    # -----------------------------------------------------------------------
    # Write multi-corner BSIM3-calibrated Liberty (.lib) timing & power views
    # Uses O(max(rows, cols)) cyclic WL->BL pin mapping so every WL[r] and BL[c]
    # is fully constrained without O(rows*cols) STA arc explosion.
    # -----------------------------------------------------------------------
    area_um2 = (total_w * 1e-3) * (total_h * 1e-3)
    bl_wl_map: list[list[int]] = [[] for _ in range(cols)]
    for idx_m in range(max(rows, cols)):
        bl_wl_map[idx_m % cols].append(idx_m % rows)

    def fmt_lut(lut: list[list[float]]) -> str:
        return ', '.join('"' + ', '.join(f'{v:.3f}' for v in row) + '"' for row in lut)

    lib_paths: dict[str, str] = {}
    for ck in ('tt', 'ss', 'ff'):
        ce = corners_eval[ck]
        p = ce['params']
        lib_name = f'{array_name}__{ce["corner"]}'
        zero_frac = avg_row_zeros / max(cols, 1)
        e_bl_pj = ce['e_bl_fj'] * zero_frac * 1e-3

        def col_lut(c_bl_ff: float, r_kohm: float, k_slew: float, t0: float, t_rc: float) -> str:
            rows_lut = [
                [max(0.05, r_kohm * (c_bl_ff + cl_ff) * 1e-3 + k_slew * slew + t0 + t_rc) for cl_ff in load_idx_ff]
                for slew in slew_idx
            ]
            return fmt_lut(rows_lut)

        pre_pin_lines: list[str] = []
        for s_idx in range(n_pre_seg):
            c_seg_pf = ce['c_pre_segs_ff'][s_idx] * 1e-3
            pre_pin_lines += [
                f'      pin (PRE_B[{s_idx}]) {{',
                '        direction : input;',
                f'        capacitance : {c_seg_pf:.4f};',
                '      }',
            ]
        wl_pin_lines: list[str] = []
        for r in range(rows):
            c_wl_r_pf = ce['c_wl_rows_ff'][r] * 1e-3
            wl_pin_lines += [
                f'      pin (WL[{r}]) {{',
                '        direction : input;',
                f'        capacitance : {c_wl_r_pf:.4f};',
                '      }',
            ]
        bl_pin_lines: list[str] = []
        for c in range(cols):
            wls = ' '.join(f'WL[{r}]' for r in bl_wl_map[c])
            pseg = f'PRE_B[{col_to_pre_seg[c]}]'
            c_bl_c = ce['c_bl_cols_ff'][c]
            pre_lut_s = col_lut(c_bl_c, p['rp_pre'], p['ks_pre'], p['t0_pre'], ce['t_pre_rc_ns'])
            rise_lut_s = col_lut(c_bl_c, p['rp_rise'], p['ks_rise'], p['t0_rise'], 0.0)
            acc_lut_s = col_lut(c_bl_c, p['rn_acc'], p['ks_acc'], p['t0_acc'], ce['t_wl_ns'] + ce['t_keep_acc_ns'])
            fall_lut_s = col_lut(c_bl_c, p['rn_fall'], p['ks_fall'], p['t0_fall'], 0.0)
            bl_pin_lines += [
                f'      pin (BL[{c}]) {{',
                '        direction : output;',
                '        max_capacitance : 0.150;',
                '        max_transition : 7.0;',
                '        timing () {',
                f'          related_pin : "{pseg}";',
                '          timing_sense : negative_unate;',
                f'          cell_rise(rom_delay_5x3) {{ values({pre_lut_s}); }}',
                f'          rise_transition(rom_delay_5x3) {{ values({rise_lut_s}); }}',
                '        }',
                '        timing () {',
                f'          related_pin : "{wls}";',
                '          timing_sense : negative_unate;',
                f'          cell_fall(rom_delay_5x3) {{ values({acc_lut_s}); }}',
                f'          fall_transition(rom_delay_5x3) {{ values({fall_lut_s}); }}',
                '        }',
                '        internal_power () {',
                f'          related_pin : "{pseg}";',
                f'          rise_power(rom_power_1x1) {{ values("{e_bl_pj:.4f}"); }}',
                '          fall_power(rom_power_1x1) { values("0.0000"); }',
                '        }',
                '      }',
            ]
        lib = [
            '/*',
            f' * {array_name} Liberty view ({ce["corner"]}, Vdd={ce["vdd"]:.2f}V, T={ce["temp"]:.1f}C)',
            ' * Generated by Permacast boards/gf180_rom.py (segmented PRE_B, per-row WL cap, 5x3 BSIM3 LUT)',
            ' */',
            f'library({lib_name}) {{',
            '  delay_model : table_lookup;',
            '  voltage_unit : "1V";',
            '  time_unit : "1ns";',
            '  current_unit : "1mA";',
            '  leakage_power_unit : "1nW";',
            '  capacitive_load_unit (1, pf);',
            '  pulling_resistance_unit : "1kohm";',
            '  nom_process : 1.0;',
            f'  nom_temperature : {ce["temp"]:.1f};',
            f'  nom_voltage : {ce["vdd"]:.2f};',
            '  slew_derate_from_library : 1.0;',
            '  slew_lower_threshold_pct_fall : 10.0;',
            '  slew_upper_threshold_pct_fall : 90.0;',
            '  slew_lower_threshold_pct_rise : 10.0;',
            '  slew_upper_threshold_pct_rise : 90.0;',
            '  input_threshold_pct_fall : 50.0;',
            '  input_threshold_pct_rise : 50.0;',
            '  output_threshold_pct_fall : 50.0;',
            '  output_threshold_pct_rise : 50.0;',
            '  lu_table_template(rom_delay_5x3) {',
            '    variable_1 : input_net_transition;',
            '    variable_2 : total_output_net_capacitance;',
            '    index_1 ("0.05, 0.25, 0.75, 1.50, 3.00");',
            '    index_2 ("0.005, 0.025, 0.050");',
            '  }',
            '  power_lut_template(rom_power_1x1) {',
            '    variable_1 : input_transition_time;',
            '    index_1 ("0.25");',
            '  }',
            f'  type (PRE_B_bus) {{ base_type : array; data_type : bit; bit_width : {n_pre_seg}; bit_from : {n_pre_seg - 1}; bit_to : 0; }}',
            f'  type (WL_bus) {{ base_type : array; data_type : bit; bit_width : {rows}; bit_from : {rows - 1}; bit_to : 0; }}',
            f'  type (BL_bus) {{ base_type : array; data_type : bit; bit_width : {cols}; bit_from : {cols - 1}; bit_to : 0; }}',
            f'  cell ({array_name}) {{',
            f'    area : {area_um2:.2f};',
            '    dont_touch : true;',
            '    dont_use : true;',
            '    pg_pin (VDD) { pg_type : primary_power; voltage_name : VDD; }',
            '    pg_pin (VSS) { pg_type : primary_ground; voltage_name : VSS; }',
            '    bus (PRE_B) {',
            '      bus_type : PRE_B_bus;',
            '      direction : input;',
            *pre_pin_lines,
            '    }',
            '    bus (WL) {',
            '      bus_type : WL_bus;',
            '      direction : input;',
            *wl_pin_lines,
            '    }',
            '    bus (BL) {',
            '      bus_type : BL_bus;',
            '      direction : output;',
            *bl_pin_lines,
            '    }',
            '  }',
            '}',
        ]
        lp_out = out_dir / f'{lib_name}.lib'
        lp_out.write_text('\n'.join(lib) + '\n')
        lib_paths[ck] = str(lp_out)
    lib_path = Path(lib_paths['tt'])

    # -----------------------------------------------------------------------
    # Write Verilog: 2-stage clocked precharge-evaluate Permacast ROM wrapper
    #   Stage 1 (posedge clk): register cen_q, row_q, col_q
    #   High phase (clk == 1): PRE_B=0, WL=0 (precharge all BLs while decoder settles)
    #   Low  phase (clk == 0): PRE_B=1, WL[row_q]=!cen_q (glitch-free evaluate)
    #   Stage 2 (posedge clk): capture q <= mux(BL, col_q)  [total latency RD = 2]
    # -----------------------------------------------------------------------
    addr_w = max(1, (len(words) - 1).bit_length())
    row_w = max(1, (rows - 1).bit_length())
    mux_w = max(0, (col_mux - 1).bit_length())
    row_hex_digits = math.ceil(cols / 4)
    row_lits = []
    for r in range(rows):
        v = 0
        for c in range(cols):
            if grid[r][c]:
                v |= (1 << c)
        row_lits.append(f"    mem[{r}] = {cols}'h{v:0{row_hex_digits}x};")

    lo_w = min(4, row_w)
    n_lo = 1 << lo_w
    hi_w = row_w - lo_w
    n_hi = max(1, math.ceil(rows / n_lo))

    v_lines = [
        f'// GF180MCU {voltage} 1T NOR Mask-ROM macro ({len(words)} x {word_bits}b, {rows}x{cols} array, mux {col_mux}, RD=2)',
        '// Generated by Permacast boards/gf180_rom.py',
        '',
        '(* blackbox *)',
        f'module {array_name} (',
        f'  input  wire [{n_pre_seg - 1}:0] PRE_B,',
        f'  input  wire [{rows - 1}:0] WL,',
        f'  output wire [{cols - 1}:0] BL',
        ');',
        '`ifndef SYNTHESIS',
        f'  reg [{cols - 1}:0] mem [0:{rows - 1}];',
        f'  reg [{cols - 1}:0] bl_r, bl_next;',
        '  integer _i;',
        '  initial begin',
        *row_lits,
        f"    bl_r = {{{cols}{{1'b1}}}};",
        '  end',
        '  // Dynamic NOR bitline physics (zero-delay race-free across RTL & GL sim):',
        '  //   negedge _pre_b (posedge clk): NBA restores BL=1s after output FF captures BL',
        '  //   posedge _eval (negedge clk): selected WL[r] discharges 0-bits to 0',
        '  wire _pre_b = &PRE_B;',
        '  wire _eval = _pre_b && (|WL);',
        '  always @(posedge _eval or negedge _pre_b) begin',
        '    if (!_pre_b) begin',
        f"      bl_r <= {{{cols}{{1'b1}}}};",
        '    end else begin',
        f"      bl_next = {{{cols}{{1'b1}}}};",
        f'      for (_i = 0; _i < {rows}; _i = _i + 1)',
        '        if (WL[_i]) bl_next = bl_next & mem[_i];',
        '      bl_r <= bl_next;',
        '    end',
        '  end',
        '  assign BL = bl_r;',
        '`endif',
        'endmodule',
        '',
        f'module {macro} (',
        '  input  wire clk,',
        '  input  wire cen,',
        f'  input  wire [{addr_w - 1}:0] addr,',
        f'  output wire [{word_bits - 1}:0] q',
        ');',
        '  reg cen_q;',
        f'  reg [{row_w - 1}:0] row_q;',
        *([] if mux_w == 0 else [f'  reg [{mux_w - 1}:0] col_q;']),
        *(
            [
                '`ifdef SYNTHESIS',
                '  // Per-bank foundry ICG clock gating: freeze addr & output FF clock trees on idle cycles.',
                '  wire clk_addr, clk_q;',
                '  wire cen_n = !cen;',
                '  wire cen_q_n = !cen_q;',
                '  gf180mcu_fd_sc_mcu7t5v0__icgtp_4 u_icg_addr (.CLK(clk), .E(cen_n),   .TE(1\'b0), .Q(clk_addr));',
                '  gf180mcu_fd_sc_mcu7t5v0__icgtp_4 u_icg_q    (.CLK(clk), .E(cen_q_n), .TE(1\'b0), .Q(clk_q));',
                '  always @(posedge clk) cen_q <= cen;',
                '  always @(posedge clk_addr) begin',
                f'    row_q <= addr[{addr_w - 1}:{mux_w}];',
                *([] if mux_w == 0 else [f'    col_q <= addr[{mux_w - 1}:0];']),
                '  end',
                '`else',
                '  always @(posedge clk) begin',
                '    cen_q <= cen;',
                '    if (!cen) begin',
                f'      row_q <= addr[{addr_w - 1}:{mux_w}];',
                *([] if mux_w == 0 else [f'      col_q <= addr[{mux_w - 1}:0];']),
                '    end',
                '  end',
                '`endif',
            ]
            if icg else
            [
                '  always @(posedge clk) begin',
                '    cen_q <= cen;',
                '    if (!cen) begin',
                f'      row_q <= addr[{addr_w - 1}:{mux_w}];',
                *([] if mux_w == 0 else [f'      col_q <= addr[{mux_w - 1}:0];']),
                '    end',
                '  end',
            ]
        ),
        f'  wire [{n_pre_seg - 1}:0] pre_b;',
        '  wire eval_en;',
        f'  wire [{rows - 1}:0] wl;',
        f'  wire [{cols - 1}:0] bl;',
        '`ifdef SYNTHESIS',
        '  // Active-only precharge/evaluate gating with balanced segmented PRE_B tree (<=0.16pF/seg, <0.5ns slew)',
        '  // plus fanout<=8 WL predecoder and nand2_2 + inv_8 WL drivers (max_cap=1.915pF, slew<1.6ns).',
        '  wire pre_b_raw, cen_q_pre;',
        '  gf180mcu_fd_sc_mcu7t5v0__buf_4     u_cen_pre  (.I(cen_q), .Z(cen_q_pre));',
        '  gf180mcu_fd_sc_mcu7t5v0__nor2_4    u_pre_gate (.A1(clk), .A2(cen_q_pre), .ZN(pre_b_raw));',
        f'  localparam integer N_PRE_MID = {max(1, math.ceil(n_pre_seg / 6))};',
        '  wire [N_PRE_MID-1:0] pre_b_mid;',
        '  genvar gm, gs_p, gl, gh, gbl, gbh, r;',
        '  generate',
        '    for (gm = 0; gm < N_PRE_MID; gm = gm + 1) begin : g_pre_mid',
        '      gf180mcu_fd_sc_mcu7t5v0__clkbuf_8 u_pmid (.I(pre_b_raw), .Z(pre_b_mid[gm]));',
        '    end',
        f'    for (gs_p = 0; gs_p < {n_pre_seg}; gs_p = gs_p + 1) begin : g_pre_seg',
        '      gf180mcu_fd_sc_mcu7t5v0__clkbuf_12 u_pdrv (.I(pre_b_mid[gs_p / 6]), .Z(pre_b[gs_p]));',
        '    end',
        '  endgenerate',
        '  gf180mcu_fd_sc_mcu7t5v0__clkbuf_8  u_ev_drv (.I(pre_b_raw), .Z(eval_en));',
        f'  localparam integer N_EV_GRP = {max(1, math.ceil(n_hi / 8))};',
        '  wire [N_EV_GRP-1:0] eval_en_g;',
        f'  wire [{n_lo - 1}:0] dec_lo;',
        f'  localparam integer LO_FAN_B = {max(1, math.ceil(n_hi / 8))};',
        f'  wire [{n_lo} * LO_FAN_B - 1:0] dec_lo_b;',
        f'  wire [{n_hi - 1}:0] en_hi;',
        f'  localparam integer HI_FAN_B = {max(1, math.ceil(n_lo / 8))};',
        f'  wire [{n_hi} * HI_FAN_B - 1:0] en_hi_b;',
        '  generate',
        '    for (gm = 0; gm < N_EV_GRP; gm = gm + 1) begin : g_ev',
        '      gf180mcu_fd_sc_mcu7t5v0__buf_4 u_evg (.I(eval_en), .Z(eval_en_g[gm]));',
        '    end',
        f'    for (gl = 0; gl < {n_lo}; gl = gl + 1) begin : g_lo',
        f'      wire dec_lo_raw = (row_q[{lo_w - 1}:0] == gl[{lo_w - 1}:0]);',
        '      gf180mcu_fd_sc_mcu7t5v0__buf_4 u_lo_root (.I(dec_lo_raw), .Z(dec_lo[gl]));',
        '      for (gbl = 0; gbl < LO_FAN_B; gbl = gbl + 1) begin : g_lob',
        '        gf180mcu_fd_sc_mcu7t5v0__buf_4 u_lob (.I(dec_lo[gl]), .Z(dec_lo_b[gl * LO_FAN_B + gbl]));',
        '      end',
        '    end',
        f'    for (gh = 0; gh < {n_hi}; gh = gh + 1) begin : g_hi',
        *(
            ['      wire hi_dec = 1\'b1;'] if hi_w == 0
            else [f'      wire hi_dec = (row_q[{row_w - 1}:{lo_w}] == gh[{hi_w - 1}:0]);']
        ),
        '      gf180mcu_fd_sc_mcu7t5v0__and2_4 u_hi_and (.A1(eval_en_g[gh / 8]), .A2(hi_dec), .Z(en_hi[gh]));',
        '      for (gbh = 0; gbh < HI_FAN_B; gbh = gbh + 1) begin : g_hib',
        '        gf180mcu_fd_sc_mcu7t5v0__buf_4 u_hib (.I(en_hi[gh]), .Z(en_hi_b[gh * HI_FAN_B + gbh]));',
        '      end',
        '    end',
        f'    for (r = 0; r < {rows}; r = r + 1) begin : g_dec',
        '      wire wl_n;',
        f'      gf180mcu_fd_sc_mcu7t5v0__nand2_2 u_wl_nand (.A1(en_hi_b[(r >> {lo_w}) * HI_FAN_B + ((r & {n_lo - 1}) / 8)]), .A2(dec_lo_b[(r & {n_lo - 1}) * LO_FAN_B + ((r >> {lo_w}) / 8)]), .ZN(wl_n));',
        '      gf180mcu_fd_sc_mcu7t5v0__inv_8   u_wl_drv  (.I(wl_n), .ZN(wl[r]));',
        '    end',
        '  endgenerate',
        *[
            f'  gf180mcu_fd_sc_mcu7t5v0__antenna u_wl_ant_{r} (.I(wl[{r}]));'
            for r in sparse_wl_rows
        ],
        '`else',
        f'  assign pre_b = {{{n_pre_seg}{{(!clk) && (!cen_q)}}}};',
        '  assign eval_en = (!clk) && (!cen_q);',
        '  genvar r;',
        '  generate',
        f'    for (r = 0; r < {rows}; r = r + 1) begin : g_dec',
        '      assign wl[r] = eval_en && (row_q == r);',
        '    end',
        '  endgenerate',
        '`endif',
        f'  {array_name} u_array (',
        '    .PRE_B(pre_b),',
        '    .WL(wl),',
        '    .BL(bl)',
        '  );',
    ]
    col_inv = enc_info['col_inv']
    if any(col_inv):
        ci_val = sum((1 << c) for c, bit in enumerate(col_inv) if bit)
        v_lines.append(f"  wire [{cols - 1}:0] bl_dec = bl ^ {cols}'h{ci_val:0{row_hex_digits}x};")
    else:
        v_lines.append(f'  wire [{cols - 1}:0] bl_dec = bl;')
    v_lines += [
        f'  reg [{word_bits - 1}:0] q_raw;',
        '  integer b;',
        *(
            [
                '`ifdef SYNTHESIS',
                *(
                    [] if mux_w == 0 else [
                        f'  localparam integer N_COL_GRP = {max(1, math.ceil(word_bits / 8))};',
                        f'  localparam integer N_COL_MID = {max(1, math.ceil(max(1, math.ceil(word_bits / 8)) / 6))};',
                        f'  wire [{mux_w - 1}:0] col_q_mid [0:N_COL_MID-1];',
                        f'  wire [{mux_w - 1}:0] col_q_loc [0:N_COL_GRP-1];',
                        '  genvar gcb, gcm, gcg;',
                        '  generate',
                        f'    for (gcb = 0; gcb < {mux_w}; gcb = gcb + 1) begin : g_cq_bit',
                        '      wire cq_root;',
                        '      gf180mcu_fd_sc_mcu7t5v0__buf_4 u_cqr (.I(col_q[gcb]), .Z(cq_root));',
                        '      for (gcm = 0; gcm < N_COL_MID; gcm = gcm + 1) begin : g_cqm',
                        '        gf180mcu_fd_sc_mcu7t5v0__buf_4 u_cqm (.I(cq_root), .Z(col_q_mid[gcm][gcb]));',
                        '      end',
                        '      for (gcg = 0; gcg < N_COL_GRP; gcg = gcg + 1) begin : g_cqg',
                        '        gf180mcu_fd_sc_mcu7t5v0__buf_4 u_cqg (.I(col_q_mid[gcg / 6][gcb]), .Z(col_q_loc[gcg][gcb]));',
                        '      end',
                        '    end',
                        '  endgenerate',
                    ]
                ),
                '  always @(posedge clk_q) begin',
                f'    for (b = 0; b < {word_bits}; b = b + 1)',
                *(
                    ['      q_raw[b] <= bl_dec[b];'] if mux_w == 0
                    else [f'      q_raw[b] <= bl_dec[b * {col_mux} + col_q_loc[b / 8]];']
                ),
                '  end',
                '`else',
                '  always @(posedge clk) begin',
                '    if (!cen_q) begin',
                f'      for (b = 0; b < {word_bits}; b = b + 1)',
                *(
                    ['        q_raw[b] <= bl_dec[b];'] if mux_w == 0
                    else [f'        q_raw[b] <= bl_dec[b * {col_mux} + col_q];']
                ),
                '    end',
                '  end',
                '`endif',
            ]
            if icg else
            [
                '  always @(posedge clk) begin',
                '    if (!cen_q) begin',
                f'      for (b = 0; b < {word_bits}; b = b + 1)',
                *(
                    ['        q_raw[b] <= bl_dec[b];'] if mux_w == 0
                    else [f'        q_raw[b] <= bl_dec[b * {col_mux} + col_q];']
                ),
                '    end',
                '  end',
            ]
        ),
    ]
    if enc_info['dec_lut'] is not None:
        sk = enc_info['sym_bits']
        dlut = enc_info['dec_lut']
        n_sym = word_bits // sk
        v_lines += [
            f'  function [{sk - 1}:0] dec_sym;',
            f'    input [{sk - 1}:0] c;',
            '    begin',
            '      case (c)',
            *[f"        {sk}'d{ci}: dec_sym = {sk}'d{sv};" for ci, sv in enumerate(dlut)],
            f"        default: dec_sym = {sk}'d0;",
            '      endcase',
            '    end',
            '  endfunction',
            '  genvar gs;',
            '  generate',
            f'    for (gs = 0; gs < {n_sym}; gs = gs + 1) begin : g_sym',
            f'      assign q[gs * {sk} +: {sk}] = dec_sym(q_raw[gs * {sk} +: {sk}]);',
            '    end',
            '  endgenerate',
        ]
    else:
        v_lines.append('  assign q = q_raw;')
    v_lines.append('endmodule')
    v_path = out_dir / f'{macro}.v'
    v_path.write_text('\n'.join(v_lines) + '\n')

    # -----------------------------------------------------------------------
    # Metrics summary
    # -----------------------------------------------------------------------
    total_bits = rows * cols
    used_bits = len(words) * word_bits
    raw_zero_bits = enc_info['raw_zero_bits']
    nmos_saved_pct = round(100.0 * (raw_zero_bits - n_zero_bits) / max(raw_zero_bits, 1), 2)
    raw_cell_um2 = (xp * 1e-3) * (yp * 1e-3)
    raw_density_mbit_mm2 = 1.0 / raw_cell_um2
    macro_area_mm2 = area_um2 * 1e-6
    macro_density_mbit_mm2 = (total_bits / 1e6) / macro_area_mm2
    effective_density_mbit_mm2 = (used_bits / 1e6) / macro_area_mm2
    wafer_space_mbit = macro_density_mbit_mm2 * WAFER_SPACE_CORE_MM2

    metrics = dict(
        macro=macro,
        array=array_name,
        source=str(hex_path),
        voltage=voltage,
        vdd_v=vdd,
        n_pre_fingers=N_PRE,
        n_pre_segments=n_pre_seg,
        keeper=use_keeper,
        keeper_mosfets=(3 * cols) if use_keeper else 0,
        dummy_comp=use_dummy_comp,
        dummy_comp_islands=n_dummy_comp,
        latency_cycles=2,
        encoding=enc_info['mode'],
        sym_bits=enc_info['sym_bits'],
        col_inv_count=sum(col_inv),
        words=len(words),
        word_bits=word_bits,
        used_bits=used_bits,
        rows=rows,
        cols=cols,
        col_mux=col_mux,
        total_bits=total_bits,
        raw_zero_bits=raw_zero_bits,
        zero_bits=n_zero_bits,
        nmos_saved_pct=nmos_saved_pct,
        max_col_zeros=max_col_zeros,
        max_row_zeros=max_row_zeros,
        one_bits=total_bits - n_zero_bits,
        bitcell_um=(xp / 1000.0, yp / 1000.0),
        bitcell_um2=round(raw_cell_um2, 4),
        raw_density_mbit_mm2=round(raw_density_mbit_mm2, 3),
        macro_um=(round(total_w / 1000.0, 3), round(total_h / 1000.0, 3)),
        macro_area_um2=round(area_um2, 2),
        macro_area_mm2=round(macro_area_mm2, 6),
        macro_density_mbit_mm2=round(macro_density_mbit_mm2, 3),
        effective_density_mbit_mm2=round(effective_density_mbit_mm2, 3),
        area_efficiency_pct=round(100.0 * (total_bits * raw_cell_um2) / area_um2, 1),
        wafer_space_1x1_mbit_array_only=round(wafer_space_mbit, 2),
        spice_bsim3=dict(
            tt=dict(
                t_wl_ns=round(tt['t_wl_ns'], 3),
                t_access_ns=round(tt['t_access_ns'], 3),
                t_fall_ns=round(tt['t_fall_ns'], 3),
                t_precharge_ns=round(tt['t_precharge_ns'], 3),
                t_pre90_ns=round(tt['t_pre90_ns'], 3),
                est_fmax_mhz=round(tt['est_fmax_mhz'], 1),
                c_wl_ff=round(tt['c_wl_ff'], 2),
                c_pre_ff=round(tt['c_pre_ff'], 2),
                c_bl_ff=round(tt['c_bl_ff'], 2),
                energy_per_array_bit_fj=round(tt['energy_per_array_bit_fj'], 1),
                energy_per_word_bit_fj=round(tt['energy_per_word_bit_fj'], 1),
            ),
            ss=dict(
                t_access_ns=round(ss['t_access_ns'], 3),
                t_precharge_ns=round(ss['t_precharge_ns'], 3),
                t_pre90_ns=round(ss['t_pre90_ns'], 3),
                est_fmax_mhz=round(ss['est_fmax_mhz'], 1),
                energy_per_array_bit_fj=round(ss['energy_per_array_bit_fj'], 1),
            ),
        ),
        files=dict(
            gds=str(gds_path),
            spice=str(spice_path),
            lef=str(lef_path),
            lib=str(lib_path),
            libs=lib_paths,
            verilog=str(v_path),
        ),
    )
    (out_dir / f'{macro}_metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description='Generate GF180MCU 1T NOR Mask-ROM macro from Permacast .hex')
    ap.add_argument('hex_file', type=Path, help='Input Permacast $readmemh .hex weight file')
    ap.add_argument('-o', '--out', type=Path, required=True, help='Output directory')
    ap.add_argument('--name', help='Macro base name')
    ap.add_argument('--voltage', choices=('3p3', '5p0'), default='3p3', help='GF180MCU device voltage (default: 3p3)')
    ap.add_argument('--width', type=int, help='Word width in bits (default: inferred from .hex)')
    ap.add_argument('--col-mux', type=int, help='Column mux factor (default: auto near-square)')
    ap.add_argument('--max-words', type=int, help='Truncate to first N words (for bank slicing / testing)')
    ap.add_argument('--encode', choices=('auto', 'none', 'col', 'sym'), default='auto',
                    help='Transistor-minimal ROM encoding (default: auto)')
    ap.add_argument('--sym-bits', type=int, default=None,
                    help='Element bitwidth for bijective symbol encoding (e.g. 2, 3, 4)')
    ap.add_argument('--icg', action='store_true',
                    help='Insert per-bank foundry ICG clock gating (icgtp_4) on addr & output FFs')
    ap.add_argument('--keeper', action=argparse.BooleanOptionalAction, default=None,
                    help='Integrated weak PMOS crosstalk keeper (default: auto when p0 < 0.35; --keeper / --no-keeper)')
    ap.add_argument('--dummy-comp', action=argparse.BooleanOptionalAction, default=None,
                    help='Integrated gate-free floating dummy COMP islands (default: auto when p0 < 0.45; --dummy-comp / --no-dummy-comp)')
    args = ap.parse_args()
    m = generate(args.hex_file, args.out, name=args.name, voltage=args.voltage,
                 width=args.width, col_mux=args.col_mux, max_words=args.max_words,
                 encode=args.encode, sym_bits=args.sym_bits, icg=args.icg,
                 keeper=args.keeper, dummy_comp=args.dummy_comp)
    tt = m['spice_bsim3']['tt']
    ss = m['spice_bsim3']['ss']
    print(f"{m['macro']} ({m['voltage']}V, N_PRE={m['n_pre_fingers']}, RD={m['latency_cycles']}, enc={m['encoding']}): "
          f"{m['rows']}x{m['cols']} = {m['total_bits']:,} bits (mux {m['col_mux']}, {m['words']}x{m['word_bits']}b)")
    print(f"  NMOS    : {m['zero_bits']:,} / {m['total_bits']:,} ({100*m['zero_bits']/m['total_bits']:.1f}%, "
          f"-{m['nmos_saved_pct']:.1f}% vs raw {m['raw_zero_bits']:,}; maxCZ={m['max_col_zeros']}/{m['rows']})")
    print(f"  Bitcell : {m['bitcell_um'][0]:.2f} x {m['bitcell_um'][1]:.2f} um "
          f"= {m['bitcell_um2']:.4f} um^2 ({m['raw_density_mbit_mm2']:.3f} Mbit/mm^2 raw)")
    print(f"  Macro   : {m['macro_um'][0]:.1f} x {m['macro_um'][1]:.1f} um "
          f"= {m['macro_area_mm2']:.5f} mm^2 ({m['macro_density_mbit_mm2']:.3f} Mbit/mm^2, "
          f"{m['area_efficiency_pct']:.1f}% eff -> {m['wafer_space_1x1_mbit_array_only']:.1f} Mbit / wafer.space 1x1)")
    print(f"  BSIM3 tt: t_acc={tt['t_access_ns']:.2f} ns, t_pre90={tt['t_pre90_ns']:.2f} ns (~{tt['est_fmax_mhz']:.0f} MHz), "
          f"{tt['energy_per_array_bit_fj']:.0f} fJ/arr-bit ({tt['energy_per_word_bit_fj']:.0f} fJ/word-bit)")
    print(f"  BSIM3 ss: t_acc={ss['t_access_ns']:.2f} ns, t_pre90={ss['t_pre90_ns']:.2f} ns (~{ss['est_fmax_mhz']:.0f} MHz)")


if __name__ == '__main__':
    main()
