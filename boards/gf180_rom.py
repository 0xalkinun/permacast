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
) -> dict:
    if voltage not in RULES:
        raise ValueError(f'unsupported voltage {voltage!r}, expected 3p3 or 5p0')
    rule = RULES[voltage]
    out_dir.mkdir(parents=True, exist_ok=True)
    words, word_bits = load_hex(hex_path, width=width, max_words=max_words)
    rows, cols, col_mux = plan_array(len(words), word_bits, rule, col_mux=col_mux)
    grid, enc_info = encode_rom(words, word_bits, rows, cols, col_mux, encode=encode, sym_bits=sym_bits)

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
    margin_l = 1800  # Room for left M3 WL pins + Dualgate/NPLUS/PPLUS enclosure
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

    y_pmos_d = y_pslot(N_PRE)
    y_pcomp_1 = y_pmos_d + CO_SZ // 2 + CO_OV_C
    y_nwell_1 = y_pcomp_1 + rule['nwell_enc_p']
    y_pre_lo = y_pgate(0) - M3_W // 2
    y_pre_hi = y_pgate(N_PRE - 1) + M3_W // 2

    y_vdd_rail_0 = y_nwell_1 + 300
    y_vdd_rail_0 = ((y_vdd_rail_0 + 9) // 10) * 10
    y_vdd_rail_1 = y_vdd_rail_0 + PWR_W
    total_h = y_vdd_rail_1 + 400
    total_h = ((total_h + 9) // 10) * 10

    # -----------------------------------------------------------------------
    # Build GDSII + SPICE simultaneously
    # -----------------------------------------------------------------------
    gds = GdsWriter(array_name)
    gds.box(L_PR_BNDRY, 0, 0, total_w, total_h)

    # Dualgate (55,0) + V5_Xtor (112,1) mark 5V thick-oxide devices (DV.6 >= 240, DV.8 >= 400, PL.11/12)
    if rule['dualgate']:
        dg_x0 = tap_x[0] - 600
        dg_x1 = tap_x[-1] + 600
        dg_y0 = y_slot0 - CO_SZ // 2 - CO_OV_C - 500
        dg_y1 = y_nwell_1 + 500
        gds.box(L_DUALGATE, dg_x0, dg_y0, dg_x1, dg_y1)
        gds.box(L_V5_XTOR, dg_x0, dg_y0, dg_x1, dg_y1)

    # NWELL for PMOS precharge strip
    nw_x0 = tap_x[0] - 640
    nw_x1 = tap_x[-1] + 640
    gds.box(L_NWELL, nw_x0, y_nwell_0, nw_x1, y_nwell_1)

    # Top VDD and bottom VSS Metal3 power rails
    gds.box(L_METAL3, 0, y_vss_rail_0, total_w, y_vss_rail_1)
    gds.label(L_M3_LBL, total_w // 2, (y_vss_rail_0 + y_vss_rail_1) // 2, 'VSS')
    gds.box(L_METAL3, 0, y_vdd_rail_0, total_w, y_vdd_rail_1)
    gds.label(L_M3_LBL, total_w // 2, (y_vdd_rail_0 + y_vdd_rail_1) // 2, 'VDD')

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

    # Horizontal PRE_B Poly2 gates + Metal3 straps (N_PRE parallel fingers joined by left M3 pin bar)
    for f in range(N_PRE):
        ypg = y_pgate(f)
        gds.box(L_POLY2, poly_x0, ypg - lp // 2, poly_x1, ypg + lp // 2)
        gds.box(L_METAL3, 0, ypg - M3_W // 2, stitch_x[-1] + 240, ypg + M3_W // 2)
    gds.box(L_METAL3, 0, y_pre_lo, 1000, y_pre_hi)
    gds.label(L_M3_LBL, 500, (y_pre_lo + y_pre_hi) // 2, 'PRE_B')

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
    ntap_y1 = y_pslot(ntap_slots[-1]) + pcomp_tap_h // 2 + 180

    for ti, tx in enumerate(tap_x):
        # Continuous vertical M2 VSS trunk from bottom VSS Metal3 rail to top odd VSS slot
        top_vss_slot = rows if (rows & 1) else rows - 1
        gds.box(L_METAL2, tx - vss_m2_w // 2, y_vss_rail_0 + 100, tx + vss_m2_w // 2, y_slot(top_vss_slot) + 220)
        # 2x Via2 into bottom VSS Metal3 rail (600 nm c-c -> 340 nm gap >= 260 nm V2.2a)
        gds.cbox(L_VIA2, tx, y_vss_rail_0 + 300, V2_SZ, V2_SZ)
        gds.cbox(L_VIA2, tx, y_vss_rail_0 + 900, V2_SZ, V2_SZ)
        # Continuous vertical PPLUS strip over all PCOMP substrate taps in this column
        gds.box(L_PPLUS, tx - pcomp_tap_w // 2 - 180, pplus_y0, tx + pcomp_tap_w // 2 + 180, pplus_y1)
        for s in range(1, rows + 1, 2):
            ys = y_slot(s)
            gds.cbox(L_COMP, tx, ys, pcomp_tap_w, pcomp_tap_h)
            gds.cbox(L_CONTACT, tx, ys, CO_SZ, CO_SZ)
            gds.cbox(L_METAL1, tx, ys, M1_PADW, M1_PADH)
            gds.cbox(L_VIA1, tx, ys, V1_SZ, V1_SZ)

        # N-well taps at odd PMOS source slots inside NWELL (connects N-well & VDD M1 rails to top M3 VDD rail)
        gds.box(L_NPLUS, tx - pcomp_tap_w // 2 - 180, ntap_y0, tx + pcomp_tap_w // 2 + 180, ntap_y1)
        for s in ntap_slots:
            ys = y_pslot(s)
            gds.cbox(L_COMP, tx, ys, pcomp_tap_w, pcomp_tap_h)
            gds.cbox(L_CONTACT, tx, ys, CO_SZ, CO_SZ)
            gds.cbox(L_METAL1, tx, ys, M1_PADW, M1_PADH)
            gds.cbox(L_VIA1, tx, ys, V1_SZ, V1_SZ)
        gds.box(L_METAL2, tx - vss_m2_w // 2, y_pslot(ntap_slots[0]) - 220, tx + vss_m2_w // 2, y_vdd_rail_1 - 100)
        gds.cbox(L_VIA2, tx, y_vdd_rail_0 + 300, V2_SZ, V2_SZ)
        gds.cbox(L_VIA2, tx, y_vdd_rail_0 + 900, V2_SZ, V2_SZ)

    # Per-block NPLUS / PPLUS implant boxes + horizontal M1 VSS & VDD rails
    nplus_y0 = y_slot0 - CO_SZ // 2 - CO_OV_C - 240
    nplus_y1 = top_ncomp_y + 240
    for b, (c_start, c_end) in enumerate(block_ranges):
        bx0 = col_x[c_start] - wn // 2 - 240
        bx1 = col_x[c_end - 1] + wn // 2 + 240
        # NPLUS over NMOS bitcell array block (NP.5a >= 230 gate overlap, NP.5b >= 160 COMP overlap)
        gds.box(L_NPLUS, bx0, nplus_y0, bx1, nplus_y1)
        # PPLUS over PMOS precharge block inside NWELL (PP.5a >= 230 gate overlap)
        gds.box(L_PPLUS, bx0, y_pcomp_0 - 200, bx1, y_pcomp_1 + 200)
        # Horizontal M1 VSS rails (from Tap_b to last column of Block_b; stops >= 360 nm before Stitch_b)
        vss_x0 = tap_x[b]
        vss_x1 = col_x[c_end - 1] + CO_SZ // 2 + 80
        for s in range(1, rows + 1, 2):
            ys = y_slot(s)
            gds.box(L_METAL1, vss_x0, ys - M1_VSS // 2, vss_x1, ys + M1_VSS // 2)
        # Horizontal M1 VDD rails at odd PMOS source slots (from Tap_b to last column of Block_b)
        for s in ntap_slots:
            ys = y_pslot(s)
            gds.box(L_METAL1, vss_x0, ys - M1_VSS // 2, vss_x1, ys + M1_VSS // 2)

    # Bitline columns (vertical M2 BL[c], NMOS bitcells for bit==0, PMOS precharge transistor)
    n_zero_bits = 0
    spice_lines: list[str] = [
        f'* GF180MCU {voltage} 1T NOR Mask-ROM Array generated by Permacast gf180_rom.py',
        f'* Source: {hex_path.name} ({len(words)} words x {word_bits}b, array {rows}x{cols}, col_mux={col_mux})',
    ]
    ports = ['VDD', 'VSS', 'PRE_B'] + [f'WL[{r}]' for r in range(rows)] + [f'BL[{c}]' for c in range(cols)]
    spice_lines.append('.subckt ' + array_name + ' ' + ' '.join(ports))

    w_n_um = f'{wn / 1000:.3f}u'
    l_n_um = f'{ln / 1000:.3f}u'
    w_p_um = f'{wp / 1000:.3f}u'
    l_p_um = f'{lp / 1000:.3f}u'

    for c in range(cols):
        cx = col_x[c]
        # Continuous vertical Metal2 bitline from bottom pin (y=0) up to PMOS drain (y_pmos_d + 200)
        gds.box(L_METAL2, cx - M2_W // 2, 0, cx + M2_W // 2, y_pmos_d + 200)
        gds.label(L_M2_LBL, cx, 500, f'BL[{c}]')

        # 4-finger stacked PMOS precharge transistor at top of bitline (N_PRE parallel fingers)
        gds.box(L_COMP, cx - wp // 2, y_pcomp_0, cx + wp // 2, y_pcomp_1)
        for s in range(N_PRE + 1):
            ys = y_pslot(s)
            gds.cbox(L_CONTACT, cx, ys, CO_SZ, CO_SZ)
            if (s & 1) == 0:  # Even slot = BL[c] drain -> M1 pad + Via1 to vertical M2 BL[c]
                gds.cbox(L_METAL1, cx, ys, M1_PADW, M1_PADH)
                gds.cbox(L_VIA1, cx, ys, V1_SZ, V1_SZ)
        for f in range(N_PRE):
            spice_lines.append(
                f'MP_{c}_{f} BL[{c}] PRE_B VDD VDD {rule["pmos"]} w={w_p_um} l={l_p_um}'
            )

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
    bl_len_um = y_pmos_d * 1e-3
    c_bl_m2_ff = bl_len_um * (C_METAL_A * (M2_W * 1e-3) + 2.0 * C_METAL_F) * 1e15

    max_row_zeros = max(sum(1 for c in range(cols) if grid[r][c] == 0) for r in range(rows))
    avg_row_zeros = n_zero_bits / rows
    max_col_zeros = max(sum(1 for r in range(rows) if grid[r][c] == 0) for c in range(cols))
    avg_col_zeros = n_zero_bits / cols

    def eval_corner(ck: str) -> dict:
        p = rule['corners'][ck]
        c_wl_worst_ff = c_wl_m3_ff + max_row_zeros * p['c_gate_n_ff']
        c_wl_avg_ff = c_wl_m3_ff + avg_row_zeros * p['c_gate_n_ff']
        c_pre_ff = N_PRE * c_wl_m3_ff + N_PRE * cols * p['c_gate_p_ff']
        c_bl_worst_ff = c_bl_m2_ff + max_col_zeros * p['c_drain_ff'] + p['c_pre_drain_ff']
        c_bl_avg_ff = c_bl_m2_ff + avg_col_zeros * p['c_drain_ff'] + p['c_pre_drain_ff']
        t_wl_ns = 0.69 * (0.5 * r_wl_m3 * c_wl_worst_ff * 1e-6)
        t_pre_rc_ns = 0.69 * ((0.5 * r_wl_m3 + r_poly_seg) / N_PRE) * c_pre_ff * 1e-6

        def delay_lut(r_kohm: float, k_slew: float, t0: float, t_rc: float) -> list[list[float]]:
            rows_lut = []
            for slew in (0.05, 0.50):
                vals = []
                for cl_ff in (5.0, 50.0):
                    ct = c_bl_worst_ff + cl_ff
                    vals.append(max(0.05, r_kohm * ct * 1e-3 + k_slew * slew + t0 + t_rc))
                rows_lut.append(vals)
            return rows_lut

        acc_lut = delay_lut(p['rn_acc'], p['ks_acc'], p['t0_acc'], t_wl_ns)
        fall_lut = delay_lut(p['rn_fall'], p['ks_fall'], p['t0_fall'], 0.0)
        pre_lut = delay_lut(p['rp_pre'], p['ks_pre'], p['t0_pre'], t_pre_rc_ns)
        rise_lut = delay_lut(p['rp_rise'], p['ks_rise'], p['t0_rise'], 0.0)

        # Reference operating point: 0.25 ns input slew, 15 fF BL output load
        c_ref = c_bl_worst_ff + 15.0
        t_acc_ns = max(0.05, p['rn_acc'] * c_ref * 1e-3 + p['ks_acc'] * 0.25 + p['t0_acc'] + t_wl_ns)
        t_fall_ns = max(0.05, p['rn_fall'] * c_ref * 1e-3 + p['ks_fall'] * 0.25 + p['t0_fall'])
        t_pre50_ns = max(0.05, p['rp_pre'] * c_ref * 1e-3 + p['ks_pre'] * 0.25 + p['t0_pre'] + t_pre_rc_ns)
        t_rise_ns = max(0.05, p['rp_rise'] * c_ref * 1e-3 + p['ks_rise'] * 0.25 + p['t0_rise'])
        t_pre90_ns = t_pre50_ns + 0.65 * t_rise_ns
        # Two-phase 50% duty-cycle Fmax: each half-cycle must cover evaluate+mux or full precharge
        half_cycle_ns = max(t_acc_ns + 1.5, t_pre90_ns + 0.5)
        fmax_mhz = 1000.0 / max(2.0 * half_cycle_ns, 1.0)
        # Dynamic energy per row read (fJ): switching 0-bitlines + 1 WL + PRE_B
        v2 = p['vdd'] ** 2
        e_bl_fj = (c_bl_avg_ff + 15.0) * v2
        e_wl_fj = c_wl_avg_ff * v2
        e_pre_fj = c_pre_ff * v2
        e_row_fj = avg_row_zeros * e_bl_fj + e_wl_fj + e_pre_fj
        return dict(
            corner=p['name'], vdd=p['vdd'], temp=p['temp'],
            c_wl_ff=c_wl_worst_ff, c_pre_ff=c_pre_ff, c_bl_ff=c_bl_worst_ff,
            t_wl_ns=t_wl_ns, t_access_ns=t_acc_ns, t_fall_ns=t_fall_ns,
            t_precharge_ns=t_pre50_ns, t_pre90_ns=t_pre90_ns, t_rise_ns=t_rise_ns,
            est_fmax_mhz=fmax_mhz,
            e_bl_fj=e_bl_fj, e_row_fj=e_row_fj,
            energy_per_array_bit_fj=e_row_fj / cols,
            energy_per_word_bit_fj=e_row_fj / word_bits,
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
        '    END',
        '  END VSS',
    ]
    # PRE_B pin (vertical M3 bar joining all N_PRE precharge straps on left edge)
    pre_gate_area = (N_PRE * cols * (wp * 1e-3) * (lp * 1e-3))
    nmos_gate_um2 = (wn * 1e-3) * (ln * 1e-3)
    lef += [
        '  PIN PRE_B',
        '    DIRECTION INPUT ;',
        '    USE SIGNAL ;',
        f'    ANTENNAGATEAREA {pre_gate_area:.4f} LAYER Metal3 ;',
        '    PORT',
        '      LAYER Metal3 ;',
        f'        RECT 0.000 {um(y_pre_lo)} 1.000 {um(y_pre_hi)} ;',
        '    END',
        '  END PRE_B',
    ]
    # WL[r] pins (exact per-row gate area so ultra-sparse QAT rows get accurate antenna checks)
    sparse_wl_rows: list[int] = []
    for r in range(rows):
        yw = y_wl(r)
        rz = row_zeros[r]
        wl_gate_r = rz * nmos_gate_um2
        m3_side_r = 2.0 * (row_m3_x1[r] * 1e-3 + M3_W * 1e-3) * 0.54
        if rz > 0 and (2.0 * (row_m3_x1[r] * 1e-3 + 150.0) * 0.54) / wl_gate_r > 280.0:
            sparse_wl_rows.append(r)
        ant_lines = (
            [
                f'    ANTENNAGATEAREA {wl_gate_r:.4f} LAYER Metal3 ;',
                f'    ANTENNAPARTIALMETALSIDEAREA {m3_side_r:.4f} LAYER Metal3 ;',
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
    lef += [
        '  OBS',
        '    LAYER Metal1 ;',
        f'      RECT 0.000 0.000 {um(total_w)} {um(total_h)} ;',
        '    LAYER Metal2 ;',
        f'      RECT 0.000 1.200 {um(total_w)} {um(total_h)} ;',
        *[
            f'      RECT {um(tx - vss_m2_w // 2)} {um(y_vss_rail_0 + 100)} {um(tx + vss_m2_w // 2)} 1.200 ;'
            for tx in tap_x
        ],
        '    LAYER Metal3 ;',
        f'      RECT 1.200 {um(y_vss_rail_1 + 200)} {um(total_w)} {um(y_vdd_rail_0 - 200)} ;',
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
        return ', '.join(f'"{row[0]:.3f}, {row[1]:.3f}"' for row in lut)

    lib_paths: dict[str, str] = {}
    for ck in ('tt', 'ss', 'ff'):
        ce = corners_eval[ck]
        lib_name = f'{array_name}__{ce["corner"]}'
        c_wl_pf = ce['c_wl_ff'] * 1e-3
        c_pre_pf = ce['c_pre_ff'] * 1e-3
        # Scale per-bitline dynamic energy by actual ROM zero-bit density (only '0' bits discharge)
        zero_frac = avg_row_zeros / max(cols, 1)
        e_bl_pj = ce['e_bl_fj'] * zero_frac * 1e-3
        pre_lut_s = fmt_lut(ce['pre_lut'])
        rise_lut_s = fmt_lut(ce['rise_lut'])
        acc_lut_s = fmt_lut(ce['acc_lut'])
        fall_lut_s = fmt_lut(ce['fall_lut'])
        bl_pin_lines: list[str] = []
        for c in range(cols):
            wls = ' '.join(f'WL[{r}]' for r in bl_wl_map[c])
            bl_pin_lines += [
                f'      pin (BL[{c}]) {{',
                '        direction : output;',
                '        max_capacitance : 0.100;',
                '        timing () {',
                '          related_pin : "PRE_B";',
                '          timing_sense : negative_unate;',
                f'          cell_rise(rom_delay_2x2) {{ values({pre_lut_s}); }}',
                f'          rise_transition(rom_delay_2x2) {{ values({rise_lut_s}); }}',
                '        }',
                '        timing () {',
                f'          related_pin : "{wls}";',
                '          timing_sense : negative_unate;',
                f'          cell_fall(rom_delay_2x2) {{ values({acc_lut_s}); }}',
                f'          fall_transition(rom_delay_2x2) {{ values({fall_lut_s}); }}',
                '        }',
                '        internal_power () {',
                '          related_pin : "PRE_B";',
                f'          rise_power(rom_power_1x1) {{ values("{e_bl_pj:.4f}"); }}',
                '          fall_power(rom_power_1x1) { values("0.0000"); }',
                '        }',
                '      }',
            ]
        lib = [
            '/*',
            f' * {array_name} Liberty view ({ce["corner"]}, Vdd={ce["vdd"]:.2f}V, T={ce["temp"]:.1f}C)',
            ' * Generated by Permacast boards/gf180_rom.py',
            ' * Timing & energy: BSIM3-calibrated to ngspice transient simulations on official',
            ' * gf180mcuD sm141064.ngspice + gf180mcu_fd_sc_mcu7t5v0__nom.tlef (N_PRE=4).',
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
            '  lu_table_template(rom_delay_2x2) {',
            '    variable_1 : input_net_transition;',
            '    variable_2 : total_output_net_capacitance;',
            '    index_1 ("0.05, 0.50");',
            '    index_2 ("0.005, 0.050");',
            '  }',
            '  power_lut_template(rom_power_1x1) {',
            '    variable_1 : input_transition_time;',
            '    index_1 ("0.25");',
            '  }',
            f'  type (WL_bus) {{ base_type : array; data_type : bit; bit_width : {rows}; bit_from : {rows - 1}; bit_to : 0; }}',
            f'  type (BL_bus) {{ base_type : array; data_type : bit; bit_width : {cols}; bit_from : {cols - 1}; bit_to : 0; }}',
            f'  cell ({array_name}) {{',
            f'    area : {area_um2:.2f};',
            '    dont_touch : true;',
            '    dont_use : true;',
            '    pg_pin (VDD) { pg_type : primary_power; voltage_name : VDD; }',
            '    pg_pin (VSS) { pg_type : primary_ground; voltage_name : VSS; }',
            '    pin (PRE_B) {',
            '      direction : input;',
            f'      capacitance : {c_pre_pf:.4f};',
            '    }',
            '    bus (WL) {',
            '      bus_type : WL_bus;',
            '      direction : input;',
            f'      capacitance : {c_wl_pf:.4f};',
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
        '  input  wire PRE_B,',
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
        '  //   negedge PRE_B (posedge clk): NBA restores BL=1s after output FF captures BL',
        '  //   posedge _eval (negedge clk): selected WL[r] discharges 0-bits to 0',
        '  wire _eval = PRE_B && (|WL);',
        '  always @(posedge _eval or negedge PRE_B) begin',
        '    if (!PRE_B) begin',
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
        '  wire pre_b;',
        '  wire eval_en;',
        f'  wire [{rows - 1}:0] wl;',
        f'  wire [{cols - 1}:0] bl;',
        '`ifdef SYNTHESIS',
        '  // Active-only precharge/evaluate gating: PRE_B = !(clk || cen_q) = (!clk) && (!cen_q).',
        '  // Glitch-free (clk==1 forces PRE_B=0 while cen_q transitions) and keeps idle banks at 0 dynamic power.',
        '  wire pre_b_raw;',
        '  gf180mcu_fd_sc_mcu7t5v0__nor2_4    u_pre_gate (.A1(clk), .A2(cen_q), .ZN(pre_b_raw));',
        '  gf180mcu_fd_sc_mcu7t5v0__clkbuf_20 u_pre_drv  (.I(pre_b_raw), .Z(pre_b));',
        '  gf180mcu_fd_sc_mcu7t5v0__clkbuf_20 u_ev_drv   (.I(pre_b_raw), .Z(eval_en));',
        f'  wire [{n_lo - 1}:0] dec_lo;',
        f'  wire [{n_hi - 1}:0] en_hi;',
        '  genvar gl, gh, r;',
        '  generate',
        f'    for (gl = 0; gl < {n_lo}; gl = gl + 1) begin : g_lo',
        f'      assign dec_lo[gl] = (row_q[{lo_w - 1}:0] == gl[{lo_w - 1}:0]);',
        '      gf180mcu_fd_sc_mcu7t5v0__antenna u_ant (.I(dec_lo[gl]));',
        '    end',
        f'    for (gh = 0; gh < {n_hi}; gh = gh + 1) begin : g_hi',
        *(
            ['      wire hi_dec = 1\'b1;'] if hi_w == 0
            else [f'      wire hi_dec = (row_q[{row_w - 1}:{lo_w}] == gh[{hi_w - 1}:0]);']
        ),
        '      wire hi_en;',
        '      gf180mcu_fd_sc_mcu7t5v0__and2_4 u_hi_and (.A1(eval_en), .A2(hi_dec), .Z(hi_en));',
        '      gf180mcu_fd_sc_mcu7t5v0__buf_8  u_hi_buf (.I(hi_en), .Z(en_hi[gh]));',
        '    end',
        f'    for (r = 0; r < {rows}; r = r + 1) begin : g_dec',
        f'      gf180mcu_fd_sc_mcu7t5v0__and2_4 u_wl_drv (.A1(en_hi[r >> {lo_w}]), .A2(dec_lo[r & {n_lo - 1}]), .Z(wl[r]));',
        '    end',
        '  endgenerate',
        *[
            f'  gf180mcu_fd_sc_mcu7t5v0__antenna u_wl_ant_{r} (.I(wl[{r}]));'
            for r in sparse_wl_rows
        ],
        '`else',
        '  assign pre_b = (!clk) && (!cen_q);',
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
                '  always @(posedge clk_q) begin',
                f'    for (b = 0; b < {word_bits}; b = b + 1)',
                *(
                    ['      q_raw[b] <= bl_dec[b];'] if mux_w == 0
                    else [f'      q_raw[b] <= bl_dec[b * {col_mux} + col_q];']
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
    args = ap.parse_args()
    m = generate(args.hex_file, args.out, name=args.name, voltage=args.voltage,
                 width=args.width, col_mux=args.col_mux, max_words=args.max_words,
                 encode=args.encode, sym_bits=args.sym_bits, icg=args.icg)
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
