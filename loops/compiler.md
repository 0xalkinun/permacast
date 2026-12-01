# Compiler Loop (Track 2 FPGA & Tiny Tapeout ASIC)

Compile any `SPEC.md` model into a faster, smaller, lower-energy bit-exact
Verilog circuit in [compile.py](../compile.py) (plus [chip.v](../chip.v) and
[boards/tt-ihp.v](../boards/tt-ihp.v) for Tiny Tapeout).

Follow all rules in [LOOP.md](LOOP.md).

## Scope (pick ONE sub-target per run)

### A. Tiny Tapeout ASIC (`compile.py --tiny` + `chip.v`)
- **Inner gate (~15s):** Verilator bit-exact on 4 torture + 4 tiny models,
  plus Yosys/ABC IHP SG13G2 area, FFs, and `LTP`:
  ```bash
  mkdir -p out/loops
  python3 bench.py --tiny-rtl --save out/loops/tiny_base.json
  python3 bench.py --tiny-rtl --compare out/loops/tiny_base.json
  ```
- **Mandatory cross-check (before commit):** Ensure `--tiny` edits do not
  regress FPGA LUTs/ticks (`python3 bench.py --rtl --synth-k7`).
- **Ground-truth outer gate (before claiming a tile-slot win):** Full
  LibreLane IHP SG13G2 GDSII hardening (`0` KLayout/Magic DRC, `0` Netgen
  LVS, `0` Antenna, `50 MHz` timing clean across slow/typ/fast corners) +
  post-layout gate-level 115200-baud UART Verilator simulation vs. `ref.py`.
  *(Remember: real post-CTS/resizer area expands ~1.31–1.36× over raw Yosys
  due to `sg13g2_tiehi` + shift-register `sg13g2_dlygate4sd3_1` hold buffers.)*
- **Keep bar:** ≥ 2% geomean SG13G2 area reduction (or crossing a physical
  `2×2` / `3×2` / `4×2` tile boundary) with zero tick/LTP blowup.

### B. ECP5 Compiler Golf (Track 2 — real routed silicon today)
- **Target:** Pinned `models/levels3-units404.pc` (`5acad3045405`) on
  ECP5-85F (`nextpnr-ecp5 --85k --package CABGA381 --seed 1`).
- **Inner gate (~20s):** `python3 bench.py --rtl models/levels3-units404.pc --lanes 256 --vector 8 --unroll 2`
- **Ground-truth gate (~2–5 min):**
  ```bash
  python3 bench.py --ecp5 --save out/loops/ecp5_base.json
  python3 bench.py --ecp5 --compare out/loops/ecp5_base.json
  ```
- **Keep bar:** ≥ 2% real routed `steps/s = Fmax / ticks` improvement (current
  record: `44,153 steps/s` at `256×8×2`), bit-exact in Verilator.

### C. Kintex-7 Flagships (`compile.py` FPGA `512×64×8`)
- **Inner gate (~25s ticks):** `python3 bench.py --rtl --save out/loops/k7_base.json`
- **Synth gate (~2 min):** `python3 bench.py --rtl --synth-k7 --compare out/loops/k7_base.json`
- **Keep bar:** ≥ 2% geomean tick reduction (or lower `LTP` / ≥ 5% LUT cut
  at equal ticks) while staying strictly inside XC7K480T caps (`LUTs ≤ 200k`,
  `RAMB36 ≤ 800`, `LTP ≤ 21`). Treat `LTP` as a pre-P&R proxy until real
  Vivado P&R / physical `YZCA-00338` Fmax is measured.

## High-leverage directions

- **`--tiny` ASIC:** Cutting the `~30 µm²/FF` post-CTS `tiehi` + shift-register
  hold-buffer tax, deeper ROM constant sharing across layers, tighter FSM
  control widths, or streaming multi-byte UART framing.
- **ECP5 / K7 FPGA:** Overlapping vector-op execution with matmul drain,
  reducing critical-path depth in fused epilogues or sign-magnitude adder
  trees, tighter RAM-bank packing to free `DP16KD`/`RAMB36E1`.
