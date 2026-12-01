#!/usr/bin/env python3
"""Open GF180MCU 1T NOR Mask-ROM macro generator for Permacast .hex weights.

Zero external dependencies (Python stdlib only). Given a Permacast Verilog
$readmemh .hex weight file, emits a complete, DRC/LVS-ready GF180MCU macro:

  <name>_array.gds    Custom 1T diffusion-programmed NOR array + PMOS precharge
  <name>_array.spice  Exact transistor-level SPICE netlist for KLayout LVS
  <name>_array.lef    LEF 5.7 abstract block view for OpenROAD / LibreLane
  <name>_array__tt_025C_{3v30,5v00}.lib  Analytic PDK-parameterized Liberty view
  <name>.v            Synchronous Permacast ROM wrapper + bit-exact sim model
  <name>_metrics.json Area, density, wafer.space capacity, access time, energy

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
# Electrical params taken directly from gf180mcuD sm141064.spice & mcu7t5v0__nom.tlef
RULES = {
    '3p3': dict(
        vdd=3.3, corner='tt_025C_3v30',
        nmos='nfet_03v3', pmos='pfet_03v3', dualgate=False,
        l_n=280, w_n=360, l_p=280, w_p=360,
        x_pitch=640, y_pitch=840,       # 0.5376 um^2/bit (1.860 Mbit/mm^2 raw)
        tap_every=24,                   # 15.36 um span -> max 7.68 um < 20 um DF.14_LV
        nwell_enc_p=460, nwell_enc_n=160, nwell_sp_n=460,
        dg_enc_comp=0, dg_enc_poly=0,
        # BSIM3 typical parameters (sm141064.spice)
        toxe_n=8.0e-9, vth_n=0.71, u0_n=0.0237, rdsw_n=530.0, cgdo_n=0.10e-15,
        toxe_p=7.9e-9, vth_p=0.75, u0_p=0.0077, rdsw_p=466.0, cgdo_p=0.124e-15,
    ),
    '5p0': dict(
        vdd=5.0, corner='tt_025C_5v00',
        nmos='nfet_05v0', pmos='pfet_05v0', dualgate=True,
        l_n=600, w_n=360, l_p=500, w_p=360,
        x_pitch=720, y_pitch=1560,      # 1.1232 um^2/bit (0.890 Mbit/mm^2 raw)
        tap_every=16,                   # 11.52 um span -> max 5.76 um < 15 um DF.14_MV
        nwell_enc_p=640, nwell_enc_n=200, nwell_sp_n=640,
        dg_enc_comp=260, dg_enc_poly=420,
        # BSIM3 typical parameters (sm141064.spice)
        toxe_n=15.2e-9, vth_n=0.67, u0_n=0.0525, rdsw_n=2175.0, cgdo_n=0.10e-15,
        toxe_p=15.6e-9, vth_p=0.90, u0_p=0.0151, rdsw_p=1426.0, cgdo_p=0.077e-15,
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
        for cand in (1, 2, 4, 8, 16, 32):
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
) -> dict:
    if voltage not in RULES:
        raise ValueError(f'unsupported voltage {voltage!r}, expected 3p3 or 5p0')
    rule = RULES[voltage]
    out_dir.mkdir(parents=True, exist_ok=True)
    words, word_bits = load_hex(hex_path, width=width, max_words=max_words)
    rows, cols, col_mux = plan_array(len(words), word_bits, rule, col_mux=col_mux)
    grid = build_bit_matrix(words, word_bits, rows, cols, col_mux)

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

    # PMOS precharge geometry inside NWELL:
    #   PCOMP bottom = y_nwell_0 + nwell_enc_p
    #   PMOS drain contact (to BL[c]) at y_pmos_d = y_pcomp_0 + CO_OV_C + CO_SZ//2
    #   PMOS gate (PRE_B) at y_pre = y_pmos_d + pmos_half
    #   PMOS source contact (to VDD) at y_pmos_s = y_pre + pmos_half
    pl_comp_sp = 300 if rule['dualgate'] else 100  # PL.5a_MV=300 nm, PL.5a_LV=100 nm
    pmos_half = max(lp // 2 + CO_OV_C + pl_comp_sp + CO_SZ // 2, 460)
    pmos_half = ((pmos_half + 9) // 10) * 10
    y_pcomp_0 = y_nwell_0 + rule['nwell_enc_p']
    y_pmos_d  = y_pcomp_0 + CO_OV_C + CO_SZ // 2
    y_pre     = y_pmos_d + pmos_half
    y_pmos_s  = y_pre + pmos_half
    y_pcomp_1 = y_pmos_s + CO_SZ // 2 + CO_OV_C
    y_nwell_1 = y_pcomp_1 + rule['nwell_enc_p']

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

    # Horizontal Poly2 wordlines + Metal3 wordline straps + WL[r] pins
    poly_x0 = col_x[0] - wn // 2 - PL_CAP
    poly_x1 = stitch_x[-1] + 220
    for r in range(rows):
        yw = y_wl(r)
        gds.box(L_POLY2, poly_x0, yw - ln // 2, poly_x1, yw + ln // 2)
        gds.box(L_METAL3, 0, yw - M3_W // 2, stitch_x[-1] + 240, yw + M3_W // 2)
        gds.label(L_M3_LBL, 500, yw, f'WL[{r}]')

    # Horizontal PRE_B Poly2 gate + Metal3 strap + pin
    gds.box(L_POLY2, poly_x0, y_pre - lp // 2, poly_x1, y_pre + lp // 2)
    gds.box(L_METAL3, 0, y_pre - M3_W // 2, stitch_x[-1] + 240, y_pre + M3_W // 2)
    gds.label(L_M3_LBL, 500, y_pre, 'PRE_B')

    # Wordline + PRE_B stitch columns (Poly2 -> Contact -> M1 -> Via1 -> M2 -> Via2 -> M3)
    for sx in stitch_x:
        for r in range(rows):
            yw = y_wl(r)
            gds.cbox(L_POLY2, sx, yw, 360, max(ln, 360))
            gds.cbox(L_CONTACT, sx, yw, CO_SZ, CO_SZ)
            gds.cbox(L_METAL1, sx, yw, M1_PADW, M1_PADH)
            gds.cbox(L_VIA1, sx, yw, V1_SZ, V1_SZ)
            gds.cbox(L_METAL2, sx, yw, M2_PADW, M2_PADH)
            gds.cbox(L_VIA2, sx, yw, V2_SZ, V2_SZ)
        # PRE_B stitch
        gds.cbox(L_POLY2, sx, y_pre, 360, max(lp, 360))
        gds.cbox(L_CONTACT, sx, y_pre, CO_SZ, CO_SZ)
        gds.cbox(L_METAL1, sx, y_pre, M1_PADW, M1_PADH)
        gds.cbox(L_VIA1, sx, y_pre, V1_SZ, V1_SZ)
        gds.cbox(L_METAL2, sx, y_pre, M2_PADW, M2_PADH)
        gds.cbox(L_VIA2, sx, y_pre, V2_SZ, V2_SZ)

    # Substrate tap columns (PCOMP + PPLUS + M2 vertical VSS trunk) & N-well tap columns (NCOMP + NPLUS + VDD trunk)
    pcomp_tap_w = 640   # 0.64 x 0.36 = 0.2304 um^2 > 0.2025 (DF.9)
    pcomp_tap_h = 360
    vss_m2_w = 380      # >= 0.34 um (avoids V1.4b/V2.3c EOL)
    pplus_y0 = y_slot(1) - pcomp_tap_h // 2 - 200
    pplus_y1 = y_slot(rows - 1 if (rows - 1) & 1 else rows) + pcomp_tap_h // 2 + 200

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

        # N-well tap at y_pmos_s inside NWELL (connects N-well & VDD M1 rail to top Metal3 VDD rail)
        gds.cbox(L_COMP, tx, y_pmos_s, pcomp_tap_w, pcomp_tap_h)
        gds.box(L_NPLUS, tx - pcomp_tap_w // 2 - 180, y_pmos_s - pcomp_tap_h // 2 - 180,
                tx + pcomp_tap_w // 2 + 180, y_pmos_s + pcomp_tap_h // 2 + 180)
        gds.cbox(L_CONTACT, tx, y_pmos_s, CO_SZ, CO_SZ)
        gds.cbox(L_METAL1, tx, y_pmos_s, M1_PADW, M1_PADH)
        gds.cbox(L_VIA1, tx, y_pmos_s, V1_SZ, V1_SZ)
        gds.box(L_METAL2, tx - vss_m2_w // 2, y_pmos_s - 220, tx + vss_m2_w // 2, y_vdd_rail_1 - 100)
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
        # Horizontal M1 VDD rail at y_pmos_s (from Tap_b to last column of Block_b)
        gds.box(L_METAL1, vss_x0, y_pmos_s - M1_VSS // 2, vss_x1, y_pmos_s + M1_VSS // 2)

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

        # PMOS precharge transistor at top of bitline
        gds.box(L_COMP, cx - wp // 2, y_pcomp_0, cx + wp // 2, y_pcomp_1)
        gds.cbox(L_CONTACT, cx, y_pmos_s, CO_SZ, CO_SZ)
        gds.cbox(L_CONTACT, cx, y_pmos_d, CO_SZ, CO_SZ)
        gds.cbox(L_METAL1, cx, y_pmos_d, M1_PADW, M1_PADH)
        gds.cbox(L_VIA1, cx, y_pmos_d, V1_SZ, V1_SZ)
        spice_lines.append(
            f'MP_{c} BL[{c}] PRE_B VDD VDD {rule["pmos"]} w={w_p_um} l={l_p_um}'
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
    # Analytic PDK-parameterized RC timing & energy model (Elmore delay)
    # -----------------------------------------------------------------------
    vdd = rule['vdd']
    cox_n = EPS_OX / rule['toxe_n']      # F/m^2
    cox_p = EPS_OX / rule['toxe_p']
    w_m = wn * 1e-9
    l_m = ln * 1e-9
    w_pm = wp * 1e-9
    l_pm = lp * 1e-9

    # Effective saturated pulldown/pullup on-resistance (calibrated BSIM3 velocity-sat approx)
    idsat_n = 0.5 * rule['u0_n'] * cox_n * (w_m / l_m) * (vdd - rule['vth_n']) ** 2
    # Velocity saturation derating: E_c * L
    v_ov_n = vdd - rule['vth_n']
    idsat_n = idsat_n / (1.0 + v_ov_n / (2.0 * 1.5))  # short-channel mobility/vsat roll-off
    r_on_n = 0.75 * vdd / max(idsat_n, 1e-9) + rule['rdsw_n'] / (wn * 1e-3)

    idsat_p = 0.5 * rule['u0_p'] * cox_p * (w_pm / l_pm) * (vdd - rule['vth_p']) ** 2
    v_ov_p = vdd - rule['vth_p']
    idsat_p = idsat_p / (1.0 + v_ov_p / (2.0 * 2.0))
    r_on_p = 0.75 * vdd / max(idsat_p, 1e-9) + rule['rdsw_p'] / (wp * 1e-3)

    # Wordline RC (Metal3 strap across total_w + local Poly2 stub across tap_every/2 cols)
    wl_len_um = total_w * 1e-3
    r_wl_m3 = R_METAL_SQ * (wl_len_um / (M3_W * 1e-3))
    c_wl_m3 = wl_len_um * (C_METAL_A * (M3_W * 1e-3) + 2.0 * C_METAL_F)
    c_gate_n = cox_n * (w_m * l_m) + 2.0 * rule['cgdo_n'] * (wn * 1e-3)
    # Worst-case row has up to 100% NMOS; typical has ~50% (use max row zeros for timing!)
    max_row_zeros = max(sum(1 for c in range(cols) if grid[r][c] == 0) for r in range(rows))
    avg_row_zeros = n_zero_bits / rows
    c_wl_total = c_wl_m3 + max_row_zeros * c_gate_n
    # Distributed RC delay along M3 + local stitched Poly2 segment
    poly_seg_um = 0.5 * tap_every * (xp * 1e-3)
    r_poly_seg = R_POLY_SQ * (poly_seg_um / (ln * 1e-3)) + 3.0 * R_VIA
    c_poly_seg = (tap_every / 2.0) * c_gate_n
    t_wl_s = 0.69 * (0.5 * r_wl_m3 * c_wl_total + 0.5 * r_poly_seg * c_poly_seg)

    # Bitline RC (vertical M2 across array height + drain junction cap of connected bits)
    bl_len_um = y_pmos_d * 1e-3
    r_bl_m2 = R_METAL_SQ * (bl_len_um / (M2_W * 1e-3))
    c_bl_m2 = bl_len_um * (C_METAL_A * (M2_W * 1e-3) + 2.0 * C_METAL_F)
    max_col_zeros = max(sum(1 for r in range(rows) if grid[r][c] == 0) for c in range(cols))
    avg_col_zeros = n_zero_bits / cols
    # Drain diffusion area per active drain contact (shared between 2 rows -> ~0.5x per zero bit)
    c_drain_j = C_DIFF_J * (wn * 1e-3) * (0.5 * yp * 1e-3) + rule['cgdo_n'] * (wn * 1e-3)
    c_bl_worst = c_bl_m2 + 0.6 * max_col_zeros * c_drain_j + 2.0e-15
    c_bl_avg   = c_bl_m2 + 0.6 * avg_col_zeros * c_drain_j + 2.0e-15
    t_bl_eval_s = 0.69 * (r_on_n + 0.5 * r_bl_m2) * c_bl_worst
    t_bl_pre_s  = 0.69 * (r_on_p + 0.5 * r_bl_m2) * c_bl_worst
    t_access_ns = (t_wl_s + t_bl_eval_s) * 1e9
    t_pre_ns    = t_bl_pre_s * 1e9
    f_max_mhz   = 1000.0 / max(t_access_ns + t_pre_ns + 1.0, 1.0)

    # Dynamic read energy: 1 WL switches + avg_row_zeros bitlines discharge & precharge per row read
    # Divided by cols (or word_bits if only 1 word is read per row activation!)
    e_row_j = (c_wl_m3 + avg_row_zeros * c_gate_n) * (vdd ** 2) + avg_row_zeros * c_bl_avg * (vdd ** 2)
    e_per_array_bit_fj = (e_row_j / cols) * 1e15
    e_per_word_bit_fj  = (e_row_j / word_bits) * 1e15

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
    # PRE_B pin
    lef += [
        '  PIN PRE_B',
        '    DIRECTION INPUT ;',
        '    USE SIGNAL ;',
        '    PORT',
        '      LAYER Metal3 ;',
        f'        RECT 0.000 {um(y_pre - M3_W // 2)} 1.000 {um(y_pre + M3_W // 2)} ;',
        '    END',
        '  END PRE_B',
    ]
    # WL[r] pins
    for r in range(rows):
        yw = y_wl(r)
        lef += [
            f'  PIN WL[{r}]',
            '    DIRECTION INPUT ;',
            '    USE SIGNAL ;',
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
    # Obstructions (M1 full, M2 above pins, M3 right of pins & between power rails)
    lef += [
        '  OBS',
        '    LAYER Metal1 ;',
        f'      RECT 0.000 0.000 {um(total_w)} {um(total_h)} ;',
        '    LAYER Metal2 ;',
        f'      RECT 0.000 1.200 {um(total_w)} {um(total_h)} ;',
        '    LAYER Metal3 ;',
        f'      RECT 1.200 {um(y_vss_rail_1 + 200)} {um(total_w)} {um(y_vdd_rail_0 - 200)} ;',
        '  END',
        f'END {array_name}',
        'END LIBRARY',
    ]
    lef_path = out_dir / f'{array_name}.lef'
    lef_path.write_text('\n'.join(lef) + '\n')

    # -----------------------------------------------------------------------
    # Write Liberty (.lib) timing & power view
    # -----------------------------------------------------------------------
    c_wl_pf = c_wl_total * 1e12
    c_pre_pf = (c_wl_m3 + cols * (cox_p * w_pm * l_pm + 2.0 * rule['cgdo_p'] * (wp * 1e-3))) * 1e12
    area_um2 = (total_w * 1e-3) * (total_h * 1e-3)
    lib_name = f'{array_name}__{rule["corner"]}'
    d_fall = f'{t_access_ns:.3f}'
    d_rise = f'{t_pre_ns:.3f}'
    slew_f = f'{max(t_bl_eval_s * 1e9 * 0.8, 0.05):.3f}'
    slew_r = f'{max(t_bl_pre_s * 1e9 * 0.8, 0.05):.3f}'
    lib = [
        '/*',
        f' * {array_name} Liberty view ({rule["corner"]}, Vdd={vdd:.2f}V)',
        ' * Generated by Permacast boards/gf180_rom.py',
        ' * Timing & energy: analytic distributed Elmore RC from official gf180mcuD',
        ' * sm141064.spice BSIM3 parameters and gf180mcu_fd_sc_mcu7t5v0__nom.tlef.',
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
        '  nom_temperature : 25.0;',
        f'  nom_voltage : {vdd:.2f};',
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
        '      max_capacitance : 0.100;',
        '      timing () {',
        '        related_pin : "PRE_B";',
        '        timing_sense : negative_unate;',
        f'        cell_rise(rom_delay_2x2) {{ values("{d_rise}, {d_rise}", "{d_rise}, {d_rise}"); }}',
        f'        rise_transition(rom_delay_2x2) {{ values("{slew_r}, {slew_r}", "{slew_r}, {slew_r}"); }}',
        '      }',
        '      timing () {',
        f'        related_pin : "WL[0]";',
        '        timing_sense : negative_unate;',
        f'        cell_fall(rom_delay_2x2) {{ values("{d_fall}, {d_fall}", "{d_fall}, {d_fall}"); }}',
        f'        fall_transition(rom_delay_2x2) {{ values("{slew_f}, {slew_f}", "{slew_f}, {slew_f}"); }}',
        '      }',
        '    }',
        '  }',
        '}',
    ]
    lib_path = out_dir / f'{lib_name}.lib'
    lib_path.write_text('\n'.join(lib) + '\n')

    # -----------------------------------------------------------------------
    # Write Verilog: synchronous Permacast wrapper + behavioral array sim model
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

    v_lines = [
        f'// GF180MCU {voltage} 1T NOR Mask-ROM macro ({len(words)} x {word_bits}b, {rows}x{cols} array, mux {col_mux})',
        '// Generated by Permacast boards/gf180_rom.py',
        '`timescale 1ns/1ps',
        '',
        f'(* blackbox *)',
        f'module {array_name} (',
        '  input  wire PRE_B,',
        f'  input  wire [{rows - 1}:0] WL,',
        f'  output wire [{cols - 1}:0] BL',
        ');',
        '`ifndef SYNTHESIS',
        f'  reg [{cols - 1}:0] mem [0:{rows - 1}];',
        f'  reg [{cols - 1}:0] bl_r;',
        '  integer _i;',
        '  initial begin',
        *row_lits,
        f"    bl_r = {{{cols}{{1'b1}}}};",
        '  end',
        '  always @(*) begin',
        '    if (!PRE_B) begin',
        f"      bl_r = {{{cols}{{1'b1}}}};",
        '    end else begin',
        f"      bl_r = {{{cols}{{1'b1}}}};",
        f'      for (_i = 0; _i < {rows}; _i = _i + 1)',
        '        if (WL[_i]) bl_r = bl_r & mem[_i];',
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
        f'  output reg  [{word_bits - 1}:0] q',
        ');',
        f'  wire [{row_w - 1}:0] row_addr = addr[{addr_w - 1}:{mux_w}];',
        *([] if mux_w == 0 else [f'  wire [{mux_w - 1}:0] col_sel = addr[{mux_w - 1}:0];']),
        f'  wire [{rows - 1}:0] wl;',
        f'  wire [{cols - 1}:0] bl;',
        '  genvar r;',
        '  generate',
        f'    for (r = 0; r < {rows}; r = r + 1) begin : g_dec',
        '      assign wl[r] = (!cen) && (row_addr == r);',
        '    end',
        '  endgenerate',
        f'  {array_name} u_array (',
        '    .PRE_B(~cen),',
        '    .WL(wl),',
        '    .BL(bl)',
        '  );',
        '  integer b;',
        '  always @(posedge clk) begin',
        '    if (!cen) begin',
        f'      for (b = 0; b < {word_bits}; b = b + 1)',
        *(
            ['        q[b] <= bl[b];'] if mux_w == 0
            else [f'        q[b] <= bl[b * {col_mux} + col_sel];']
        ),
        '    end',
        '  end',
        'endmodule',
    ]
    v_path = out_dir / f'{macro}.v'
    v_path.write_text('\n'.join(v_lines) + '\n')

    # -----------------------------------------------------------------------
    # Metrics summary
    # -----------------------------------------------------------------------
    total_bits = rows * cols
    used_bits = len(words) * word_bits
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
        words=len(words),
        word_bits=word_bits,
        used_bits=used_bits,
        rows=rows,
        cols=cols,
        col_mux=col_mux,
        total_bits=total_bits,
        zero_bits=n_zero_bits,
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
        analytic_rc=dict(
            t_wl_ns=round(t_wl_s * 1e9, 3),
            t_bl_eval_ns=round(t_bl_eval_s * 1e9, 3),
            t_access_ns=round(t_access_ns, 3),
            t_precharge_ns=round(t_pre_ns, 3),
            est_fmax_mhz=round(f_max_mhz, 1),
            c_wl_ff=round(c_wl_total * 1e15, 2),
            c_bl_ff=round(c_bl_worst * 1e15, 2),
            energy_per_array_bit_fj=round(e_per_array_bit_fj, 2),
            energy_per_word_bit_fj=round(e_per_word_bit_fj, 2),
        ),
        files=dict(
            gds=str(gds_path),
            spice=str(spice_path),
            lef=str(lef_path),
            lib=str(lib_path),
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
    args = ap.parse_args()
    m = generate(args.hex_file, args.out, name=args.name, voltage=args.voltage,
                 width=args.width, col_mux=args.col_mux, max_words=args.max_words)
    rc = m['analytic_rc']
    print(f"{m['macro']} ({m['voltage']}V): {m['rows']}x{m['cols']} = {m['total_bits']:,} bits "
          f"(mux {m['col_mux']}, {m['words']}x{m['word_bits']}b)")
    print(f"  Bitcell : {m['bitcell_um'][0]:.2f} x {m['bitcell_um'][1]:.2f} um "
          f"= {m['bitcell_um2']:.4f} um^2 ({m['raw_density_mbit_mm2']:.3f} Mbit/mm^2 raw)")
    print(f"  Macro   : {m['macro_um'][0]:.1f} x {m['macro_um'][1]:.1f} um "
          f"= {m['macro_area_mm2']:.5f} mm^2 ({m['macro_density_mbit_mm2']:.3f} Mbit/mm^2, "
          f"{m['area_efficiency_pct']:.1f}% eff -> {m['wafer_space_1x1_mbit_array_only']:.1f} Mbit / wafer.space 1x1)")
    print(f"  Timing* : t_acc={rc['t_access_ns']:.3f} ns (WL {rc['t_wl_ns']:.3f} + BL {rc['t_bl_eval_ns']:.3f}), "
          f"t_pre={rc['t_precharge_ns']:.3f} ns (~{rc['est_fmax_mhz']:.0f} MHz)")
    print(f"  Energy* : {rc['energy_per_array_bit_fj']:.1f} fJ/array-bit, "
          f"{rc['energy_per_word_bit_fj']:.1f} fJ/word-bit  (*analytic PDK RC)")


if __name__ == '__main__':
    main()
