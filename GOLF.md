# Permacast Golf

[SPEC.md](SPEC.md) is the one boundary between training, compilers and software
baselines. That makes it an open benchmark with three tracks:

1. **Model Golf** — highest quality within a fixed silicon ROM budget across
   three first-class tasks: **Language Modeling (TinyStories)**, **Chess**
   (zero-search), and **Driving** (`comma2k19` camera-to-trajectory).
2. **Compiler Golf** — fastest and smallest bit-exact chip for a pinned model.
3. **Baseline Bounty** — faster bit-exact [cpu.c](cpu.c) or [gpu.py](gpu.py)
   implementations to keep our baselines honest.

Every entry is verified bit for bit against [ref.py](ref.py).

## Verify an entry

Prepare the canonical validation file for your task (`python stories.py`,
`python chess_data.py`, or `python driving_data.py`), then run:

    python golf.py model.pc --valid data/stories-valid.txt --sim 256
    python golf.py model.pc --valid data/chess-valid.bin --sim 256
    python golf.py model.pc --valid data/driving-valid.bin --sim 256

`golf.py` auto-detects the task from the model's `SPEC.md` interface, verifies
the validation file's SHA-256, computes exact ROM and RAM bits, checks
bit-exact agreement with `ref.py` (in PyTorch and Verilator), scores held-out
performance, and prints a leaderboard row.

## Hardware ROM Tiers

All three Model Golf tasks share the same four hardware-tied ROM ceilings:

| Tier | ROM limit | Target hardware |
| --- | --- | --- |
| **Tiny Tapeout** | ≤ 16,384 bits (2 KB) | Standard-cell logic ROM on Tiny Tapeout (IHP SG13G2 130 nm) |
| **ECP5** | ≤ 1,600,000 bits (~200 KB) | Lattice ECP5-85F FPGA |
| **GF180** | ≤ 4,200,000 bits (~525 KB) | `wafer.space` GF180MCU 1×1 mask-ROM die |
| **K7** | ≤ 24,000,000 bits (~3 MB) | Surplus Xilinx Kintex-7 XC7K480T BRAM |

Any valid `permacast 0` model is allowed—any architecture, training framework,
distillation, sparsity or weight range—as long as `ref.py` accepts it, its
declared ROM bits fit the tier ceiling, and all training uses only the task's
canonical training data.

---

## Track 1A: Language Modeling (TinyStories)

- **Interface:** `in x 256` (byte) → 256-element score vector `y` (`SCALE = 256`)
  with optional sampling `choice`.
- **Canonical valid:** `data/stories-valid.txt` (SHA-256 `f82fdbcc9626`),
  first 2,048 windows of 256 bytes, each begun from zero state.
- **Metric:** Held-out **bits per byte (bpb)** — lower is better.

> **Transparency note:** Entries marked `KD` were distilled during training from an external BF16 ByteTransformer teacher trained solely on `stories-train.txt` (v1: 27.5M, `0.707 bpb`; v2: 51.1M, `0.639 bpb`). The teacher is discarded before export; every exported `.pc` model is a standalone, bit-exact `SPEC.md` integer circuit.

| Tier | Model | SHA-256 | ROM, bits | RAM, bits | Bits per byte | Notes |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Tiny Tapeout | `tiny-16k-v4` | `7d1f6354d7a4` | 15,957 | 45,875 | **2.730** | 3L 3-bit MinGRU (no shift states), 15u, 7m, 16r, 2-bit `E` + 1-bit `[-1, 0]` `Wy`, 25k KD (GDSII **`4×2 @ 64.0%`**, `633 nJ/B`, 0 DRC/LVS) |
| Tiny Tapeout | `tiny-16k-v3` | `e255d2b8224d` | 16,154 | 42,101 | 2.732 | 2L mixed 2-bit I/O + 3-bit MinGRU+shift, 18u, 2× logit scale, 25k KD |
| Tiny Tapeout | `tiny-16k` | `f3d42701a650` | 16,024 | 34,893 | 2.861 | 1L 3-bit `[-4, 3]` GRU, 22u, bottleneck head, KD |
| Tiny Tapeout | `tiny-16k-2x2` | `747582714aa6` | 15,492 | 40,258 | 2.897 | 2L 3-bit MinGRU (no shift), 12u, 11m, 16r, 1-bit `Wy`, 20k KD (GDSII **`3×2 @ 72.9%`**, `455 nJ/B`, 0 DRC/LVS) |
| ECP5 | `mingru6-ecp5` | `42c760c221ef` | 1,582,064 | 507,445 | **0.971** | 6L 3-bit `[-4, 3]` MinGRU+shift+GLU+scale, 108u, 152 FFN, 35k KD |
| ECP5 | `mingru4-ecp5` | `9e74fc770add` | 1,565,082 | 423,283 | 0.986 | 4L 3-bit `[-4, 3]` MinGRU+shift+GLU+scale, 146u, 30k KD |
| ECP5 | `levels3-units404` | `5acad3045405` | 1,588,544 | 114,093 | 1.097 | 1L 3-bit GRU, 404u (baseline) |
| GF180 | `mingru6-gf180` | `779c52fa51c1` | 4,129,096 | 854,613 | **0.865** | 6L 3-bit `[-4, 3]` MinGRU+shift+GLU+scale, 188u, 240 FFN, 35k KD |
| GF180 | `mingru5-gf180` | `4bb364eff7fe` | 4,062,108 | 770,665 | 0.886 | 5L 3-bit `[-4, 3]` MinGRU+shift+GLU+scale, 220u, 30k KD |
| GF180 | `levels3-units720-steps40k` | `48079bf05481` | 4,091,264 | 196,345 | 0.952 | 1L 3-bit GRU, 720u (baseline) |
| K7 | `mingru7-units448-k7` | `404631375f97` | 23,953,472 | 2,288,841 | **0.770** | 7L 3-bit `[-4, 3]` MinGRU+shift+GLU+scale, 448u, 512 FFN, 35k KD |
| K7 | `mingru6-units504-k7` | `276ecc9b4877` | 23,948,224 | 2,125,097 | 0.786 | 6L 3-bit `[-4, 3]` MinGRU+shift+GLU+scale, 504u, 30k KD |
| K7 | `mingru5-units512-k7` | `522520863290` | 20,489,472 | 1,372,937 | 0.855 | 5L 3-bit MinGRU+shift+GLU, 512u, 20k |

---

## Track 1B: Zero-Search Chess (Lichess Stockfish)

- **Interface:** `in x 780 0 1` (side-to-move normalized binary board: 64×12
  piece planes + 4 castling + 8 en-passant files) → 1,858 UCI move logits `y`
  (`SCALE = 256`) + `argmax choice y`. One step = one move, zero tree search.
- **Canonical valid:** `data/chess-valid.bin` (SHA-256 `3b5e7327a656`),
  20,000 held-out unique Lichess positions evaluated by Stockfish (depth ≥ 18).
- **Metric:** Held-out **Top-1 Stockfish move accuracy** (higher is better) and
  **bits per move (bpm)** (lower is better), alongside 40-game head-to-head
  matches vs. Stockfish 19 (`UCI_LimitStrength`).

> **Transparency note:** Entries marked `KD` were distilled during training from an external 49.9M BF16 ResGLU teacher (`3.124 bpm`, `38.16%` top-1) trained solely on `chess-train.bin` (8M unique Stockfish depth ≥ 18 positions) and discarded before export.

| Tier | Model | SHA-256 | ROM, bits | RAM, bits | Top-1 (Top-5) | Bits/move | Match vs. Stockfish 19 (40g) | Notes |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| Tiny Tapeout | `chess-tiny-16k` | `00193474fe39` | 16,213 | 93,915 | **2.38%** (7.07%) | 8.958 | 0W–2D–38L vs 1320 (45% vs random) | 1L 2-bit `[-2, 1]` ResGLU, 3u, 8× scale (GDSII **`2×2 @ 68.7%`**, `236 nJ/move`, 0 DRC/LVS) |
| ECP5 | `chess-ecp5` | `00b38ff3f943` | 1,579,304 | 282,934 | **28.97%** (64.90%) | 3.674 | 1W–7D–32L vs 1320 (81% vs random) | 3L 3-bit ResGLU, 144u, 152 FFN, 96 head |
| GF180 | `chess-gf180` | `7340e950ca5c` | 4,097,640 | 483,718 | **35.07%** (73.58%) | 3.171 | 0W–10D–30L vs 1500 (~1162 Elo, 90% legal) | 4L 3-bit ResGLU, 256u, 160 head, 50k KD |
| K7 | `chess-k7` | `d89bc66ad374` | 23,277,030 | 1,421,162 | **39.91%** (78.83%) | **2.856** | **1W–11D–28L vs 1700** / 6D vs 1900 (~1415–1464 Elo) | 8L 3-bit ResGLU, 512u, 512 FFN, 60k KD |

---

## Track 1C: Camera-to-Trajectory Driving (`comma2k19`)

- **Interface:** `in x 512 -128 127` (32×16 road-ROI signed int8 grayscale
  camera frame at 20 Hz) → `out y` of 6 signed integers: ego-frame future
  lateral driving path in centimeters at +0.5s, +1.0s, +1.5s, +2.0s, +2.5s,
  +3.0s (~14m–90m ahead on I-280).
- **Canonical valid:** `data/driving-valid.bin` (SHA-256 `a41933359602`),
  330 contiguous 100-frame (5 s) clips (33,000 frames) from 3 completely unseen
  California highway driving routes (zero route overlap with `driving-train.bin`).
- **Metric:** Held-out **path MAE (cm)** across all 6 horizons — lower is
  better (trivial zero-steer `y = 0` baseline: **90.6 cm** MAE, 1s = 33.7 cm,
  3s = 193.9 cm, RMSE = 158.3 cm).

> **Transparency note:** Entries marked `KD` were distilled during training from an external 1.29M BF16 2D-Conv + GRU teacher (`45.0 cm` valid MAE) trained solely on `driving-train.bin` (18 train routes) and discarded before export.

| Tier | Model | SHA-256 | ROM, bits | RAM, bits | Path MAE | 1s / 3s MAE | RMSE | Notes |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| *Baseline* | *Zero-steer (`y = 0`)* | — | 0 | 0 | 90.6 cm | 33.7 / 193.9 cm | 158.3 cm | Drive straight baseline |
| Tiny Tapeout | `driving-tiny-16k-v2` | `39b53e60f7b9` | 13,398 | 5,082 | **62.6 cm** | 21.7 / 139.1 cm | 122.7 cm | 1L 2-bit zero-mean `W0` + 3-bit Vision MinGRU+GLU, 10u, 20 FFN, post-shift biases (GDSII **`4×2 @ 62.3%`**, `120 nJ/frame`, 0 DRC/LVS) |
| Tiny Tapeout | `driving-tiny-16k-2x2` | `cc4c930f0ece` | 11,286 | 3,906 | 64.3 cm | **20.7** / 143.8 cm | 124.3 cm | 1L 2-bit zero-mean `W0` + 3-bit MinGRU+GLU (no shift), 9u, 12 FFN (GDSII **`3×2 @ 69.3%`**, `75 nJ/frame`, 0 DRC/LVS) |
| Tiny Tapeout | `driving-tiny-16k` | `bb1377c588c4` | 15,330 | 7,959 | 70.0 cm | 21.8 / 159.1 cm | 136.4 cm | 1L 2-bit I/O + 3-bit Vision MinGRU, 11u (v1) |
| ECP5 | `driving-ecp5-v2` | `a406667a0be4` | 1,488,468 | 379,542 | **49.1 cm** | 17.0 / 111.8 cm | 104.1 cm | 4L 3-bit multi-scale spatial zero-mean `W0` Vision MinGRU+GLU, 128u, 176 FFN (standalone, zero KD) |
| ECP5 | `driving-ecp5` | `890fac4b2cda` | 1,489,552 | 379,524 | 56.5 cm | 19.0 / 125.5 cm | 110.5 cm | 4L 3-bit Vision MinGRU+GLU, 128u, 176 FFN, KD (v1) |
| GF180 | `driving-gf180-qat` | `e38115d0dcab` | 4,117,472 | 659,634 | **48.2 cm** | **15.1** / **108.2 cm** | **104.0 cm** | 5L 3-bit Vision MinGRU+GLU, 224u, 256 FFN, `--nmos-reg 25.0` (**`-86.1%` physical 1T ROM NMOS**, `12.92 mm²` `--icg` GDSII @ `47.1 MHz`, `243.2 µJ/frame` @ 5V / `104.5 µJ` @ 3.3V) |
| GF180 | `driving-gf180-v5` | `3f42705ec90d` | 4,074,346 | 865,948 | 48.9 cm | 15.4 / 108.6 cm | 104.5 cm | 7L 3-bit multi-scale spatial zero-mean `W0` Vision MinGRU+GLU, 176u, 208 FFN, dropout 0.15 (standalone, zero KD) |
| GF180 | `driving-gf180-v4` | `dfbebc8acd4f` | 4,117,962 | 669,714 | 49.8 cm | 16.1 / 112.7 cm | 106.7 cm | 4L 3-bit multi-scale spatial zero-mean `W0` Vision MinGRU+GLU, 240u, 256 FFN (standalone, zero KD) |
| GF180 | `driving-gf180` | `974e810ba5e6` | 4,085,500 | 740,702 | 55.0 cm | 17.9 / 124.0 cm | 106.6 cm | 5L 3-bit Vision MinGRU+GLU, 204u, 256 FFN, KD (v1) |
| K7 | `driving-k7-v2` | `9304dd560c7f` | 23,152,196 | 2,168,456 | **46.6 cm** | **14.8 / 105.7 cm** | **102.6 cm** | 7L 3-bit multi-scale spatial zero-mean `W0` Vision MinGRU+GLU, 448u, 480 FFN (standalone, zero KD) |
| K7 | `driving-k7` | `cd4f9fe0a98e` | 23,154,026 | 2,164,424 | 50.8 cm | 17.6 / 111.7 cm | 103.2 cm | 7L 3-bit Vision MinGRU+GLU, 448u, 480 FFN (v1) |

---

## Track 2: Compiler Golf

Compile the pinned canonical model **`levels3-units404`** (SHA-256
`5acad3045405`) to Verilog targeting a Lattice **ECP5-85F** with open tools
(Yosys + `nextpnr-ecp5 --85k --package CABGA381 --seed 1`).

- Output must match `ref.py` bit for bit in simulation (`tb.v`).
- Ranked by **steps per second** (`clock_MHz * 1e6 / ticks_per_step`), with
  logic cells, flip-flops, block RAMs and multipliers reported honestly.

| Entry | `L × V × U` | Ticks/step | Clock, MHz | Steps/s | Logic cells | BRAMs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `compile.py` (`V=8, U=2`, GF(2) RNG) | 256 × 8 × 2 | **1,396** | 61.6 | **44,153** | 51,869 | 163 |
| `compile.py` (K-unroll `U=2`) | 256 × 4 × 2 | 1,709 | 69.4 | 40,595 | 48,532 | 155 |
| `compile.py` (K-unroll `U=4`) | 128 × 8 × 4 | 1,396 | 52.3 | 37,463 | 41,406 | 163 |
| `compile.py` (shared vec mul) | 256 × 4 × 1 | 2,721 | 77.1 | 28,327 | 52,727 | 133 |
| `compile.py` (`70751cb`) | 256 × 4 × 1 | 2,721 | 72.1 | 26,495 | 52,625 | 133 |
| `compile.py` (`2fefbaf`) | 256 × 4 × 1 | 2,721 | 70.4 | 25,890 | 42,055 | 133 |

## Track 3: Baseline Bounty

Help the software baselines beat our chips harder. Open a PR improving
[cpu.c](cpu.c) (single core) or [gpu.py](gpu.py) (1 stream or 1,024 streams)
while passing `python test.py` bit for bit. Every verified improvement is
merged and published in [BENCH.md](BENCH.md).

## Autonomous loops

Because every track shares the same immutable integer oracle ([SPEC.md](SPEC.md)
+ [ref.py](ref.py)), all three tracks support tight, automated hill-climbing
loops—for humans or coding agents:

| Loop | Mutable surface | Gate (`--save` / `--compare` JSON into `out/loops/`) | Outer ground truth |
| --- | --- | --- | --- |
| **Model** (Track 1) | `train*.py` → standalone `.pc` | `python golf.py cand.pc --valid data/<task>-valid.* --sim 256` (+ `bench.py --tiny-rtl` for Tiny Tapeout) | Bit-exact `ref.py` + `BENCH.md` (`--fast`, `--energy`, Stockfish match, or LibreLane GDSII) |
| **Compiler** (Track 2 / ASIC) | `compile.py`, `chip.v`, `boards/tt-ihp.v` | `python bench.py --tiny-rtl` (~15s), `--rtl --synth-k7` (~2m), or `--ecp5` (~3m) | Real `nextpnr-ecp5` Fmax, XC7 LUT/BRAM/`LTP` caps, or LibreLane SG13G2 GDSII (0 DRC/LVS) + post-layout UART sim |
| **Baseline** (Track 3) | `cpu.c` or `gpu.py` | `python bench.py --fast --only cpu\|gpu` (~20s, 4 torture + 5 flagship models) | `python test.py` + `python bench.py --energy` |

Rules shared by all three loops:
- **Immutable boundary:** Never edit `SPEC.md`, `ref.py`, canonical validation files, or weaken assertions in `test.py`/`bench.py`/`golf.py`.
- **One hypothesis per step:** Snapshot a baseline (`--save`), make one focused edit, run the gate (`--compare`), and immediately **keep** or **revert**. Log every attempt (kept and reverted) to gitignored `out/loops/<track>.tsv`.
- **Anti-slop keep bar:** Keep only bit-exact wins above noise (typically `≥ 2%` geomean or a discrete tile/timing boundary) with no sibling regressions (e.g., `--tiny` edits must not bloat K7 LUTs). Deleting code at equal score is always a keep.
- **No valid-mining or proxy claims:** Do not seed-mine fixed validation splits (especially 3-route `driving-valid.bin`), and never publish proxy numbers (`--tiny-rtl` Yosys area or K7 `LTP`) as final physical silicon results.
- **Verify before committing:** Run `python test.py` on every kept commit; update `BENCH.md`/`GOLF.md` only when promoting verified results.
