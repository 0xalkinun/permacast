# Permacast Golf

[SPEC.md](SPEC.md) is the one boundary between training, compilers and software
baselines. That makes it an open benchmark with three tracks:

1. **Model Golf** — lowest bits per byte within a fixed ROM budget.
2. **Compiler Golf** — fastest and smallest bit-exact chip for a pinned model.
3. **Baseline Bounty** — faster bit-exact [cpu.c](cpu.c) or [gpu.py](gpu.py)
   implementations to keep our baselines honest.

Every entry is verified bit for bit against [ref.py](ref.py).

## Verify an entry

Prepare the canonical validation file with `python stories.py` (SHA-256
`f82fdbcc962645c8866a2e49e07827574d15c529931da2b7c566caaa1a902c23`), then run:

    python golf.py model.pc --valid data/stories-valid.txt --sim 256

This validates `model.pc` against `SPEC.md`, computes its exact ROM and RAM
bits, checks bit-exact agreement with `ref.py` (in PyTorch and Verilator),
scores it on the held-out text, and prints a leaderboard row.

## Track 1: Model Golf

Any valid `permacast 0` model is allowed—any architecture, training framework,
distillation, sparsity or weight range—as long as:

- `ref.py` accepts it and produces a 256-element score vector `y` (either as
  `out y`, or as the `y` value before sampling `choice` with `SCALE = 256`).
- Its declared **ROM bits** (sum of `elements * signed_bits(min, max)` over all
  `const` entries, excluding sampling table `GUMBEL` if present—or total ROM as
  reported by `golf.py`) fit within the tier's ceiling.
- It is evaluated on the first 2,048 windows of 256 bytes of `stories-valid.txt`,
  each begun from zero state, using `python golf.py`.

### Hardware ROM Tiers

| Tier | ROM limit | Target hardware |
| --- | --- | --- |
| **Tiny Tapeout** | ≤ 16,384 bits (2 KB) | Standard-cell logic ROM on Tiny Tapeout |
| **ECP5** | ≤ 1,600,000 bits (~200 KB) | Lattice ECP5-85F FPGA |
| **GF180** | ≤ 4,200,000 bits (~525 KB) | `wafer.space` GF180MCU 1×1 mask-ROM die |
| **K7** | ≤ 24,000,000 bits (~3 MB) | Surplus Xilinx Kintex-7 XC7K480T BRAM |

### Current Leaderboard (TinyStories valid, bits per byte — lower is better)

> **Transparency note:** Entries marked `KD` were distilled during training from an external BF16 ByteTransformer teacher trained solely on `stories-train.txt` (v1: 27.5M, `0.707 bpb`; v2: 51.1M, `0.639 bpb`). The teacher is used only for training loss and discarded before export—every exported `.pc` model is a standalone, bit-exact `SPEC.md v0` integer circuit within its stated ROM budget.

| Tier | Model | SHA-256 | ROM, bits | RAM, bits | Bits per byte | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| Tiny Tapeout | `tiny-16k-v3` | `e255d2b8224d` | 16,154 | 42,101 | **2.732** | 2L mixed 2-bit I/O + 3-bit MinGRU+shift, 18 units, 2× logit scale, 25k KD |
| Tiny Tapeout | `tiny-16k` | `f3d42701a650` | 16,024 | 34,893 | 2.861 | 1L 3-bit `[-4, 3]` GRU, 22 units, bottleneck head, KD |
| ECP5 | `mingru6-ecp5` | `42c760c221ef` | 1,582,064 | 507,445 | **0.971** | 6L 3-bit `[-4, 3]` MinGRU+shift+GLU+scale, 108 units, 152 FFN, 35k KD |
| ECP5 | `mingru4-ecp5` | `9e74fc770add` | 1,565,082 | 423,283 | 0.986 | 4L 3-bit `[-4, 3]` MinGRU+shift+GLU+scale, 146 units, 30k KD |
| ECP5 | `mingru4-units148` | `6d3f3a6f1856` | 1,556,228 | 325,945 | 1.037 | 4L 3-bit MinGRU+shift+GLU, 148 units, 25k steps |
| ECP5 | `levels3-units404` | `5acad3045405` | 1,588,544 | 114,093 | 1.097 | 1L 3-bit GRU, 404 units |
| GF180 | `mingru6-gf180` | `779c52fa51c1` | 4,129,096 | 854,613 | **0.865** | 6L 3-bit `[-4, 3]` MinGRU+shift+GLU+scale, 188 units, 240 FFN, 35k KD |
| GF180 | `mingru5-gf180` | `4bb364eff7fe` | 4,062,108 | 770,665 | 0.886 | 5L 3-bit `[-4, 3]` MinGRU+shift+GLU+scale, 220 units, 30k KD |
| GF180 | `levels3-units720-steps40k` | `48079bf05481` | 4,091,264 | 196,345 | 0.952 | 1L 3-bit GRU, 720 units, 40k steps |
| K7 | `mingru7-units448-k7` | `404631375f97` | 23,953,472 | 2,288,841 | **0.770** | 7L 3-bit `[-4, 3]` MinGRU+shift+GLU+scale, 448 units, 512 FFN, 35k KD |
| K7 | `mingru6-units504-k7` | `276ecc9b4877` | 23,948,224 | 2,125,097 | 0.786 | 6L 3-bit `[-4, 3]` MinGRU+shift+GLU+scale, 504 units, 30k KD |
| K7 | `mingru5-units512-k7-v2` | `07dced2ebe5c` | 20,683,264 | 1,808,137 | 0.797 | 5L 3-bit `[-4, 3]` MinGRU+shift+GLU+scale, 512 units, 30k KD |
| K7 | `mingru5-units512-k7` | `522520863290` | 20,489,472 | 1,372,937 | 0.855 | 5L 3-bit MinGRU+shift+GLU, 512 units, 20k steps |

## Track 2: Compiler Golf

Compile the pinned canonical model **`levels3-units404`** (SHA-256
`5acad3045405`) to Verilog targeting a Lattice **ECP5-85F** with open tools
(Yosys + `nextpnr-ecp5 --85k --package CABGA381 --seed 1`).

- Output must match `ref.py` bit for bit in simulation (`tb.v`).
- Ranked by **steps per second** (`clock_MHz * 1e6 / ticks_per_step`), with
  logic cells, flip-flops, block RAMs and multipliers reported honestly.

| Entry | Matrix × Vector | Ticks/step | Clock, MHz | Steps/s | Logic cells | BRAMs |
| --- | --- | --- | --- | --- | --- | --- |
| `compile.py` (shared vec mul) | 256 × 4 | 2,721 | 77.1 | **28,327** | 52,727 | 133 |
| `compile.py` (`70751cb`) | 256 × 4 | 2,721 | 72.1 | 26,495 | 52,625 | 133 |
| `compile.py` (`2fefbaf`) | 256 × 4 | 2,721 | 70.4 | 25,890 | 42,055 | 133 |

## Track 3: Baseline Bounty

Help the software baselines beat our chips harder. Open a PR improving
[cpu.c](cpu.c) (single core) or [gpu.py](gpu.py) (1 stream or 1,024 streams)
while passing `python test.py` bit for bit. Every verified improvement is
merged and published in [BENCH.md](BENCH.md).
