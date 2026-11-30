# Bench

What the compiler makes of each model across all three first-class tasks
(**Language**, **Chess**, and **Driving**). Every chip, CPU run, and GPU run
here matches [ref.py](ref.py) bit for bit.

## Models & Software Baselines

- **ROM and RAM bits** are the memory the model declares: its constants, and
  every other vector.
- **CPU steps per second** are for `cpu.c` built with GCC 16.2.1 (`-O3 -march=native -fwrapv`)
  on one core of a 12th Gen Intel Core i7-12700KF, best of three runs.
- **GPU steps per second** are for `gpu.py` with PyTorch 2.11.0 (TF32 disabled,
  CUDA Graph) on an NVIDIA GeForce RTX 3090: one stream, and 1,024 streams
  together.

### Language Modeling (TinyStories, held-out bits per byte — lower is better)

| Model | SHA-256 | ROM, bits | RAM, bits | Bits per byte | CPU steps/s | GPU 1-stream | GPU 1,024 streams |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| random-32 | f75ff9cdadc1 | 163,200 | 19,241 | 8.121 | 724,431 | 14,365 | 3,211,397 |
| stories-2 | 4a851456186c | 1,587,712 | 133,897 | 1.149 | 80,986 | 12,009 | 1,802,549 |
| loops2-units512 | c372d2317dc0 | 1,587,200 | 234,761 | 1.149 | 48,427 | 8,844 | 1,292,431 |
| levels3-units404 | 5acad3045405 | 1,588,544 | 114,093 | 1.097 | 97,558 | 11,138 | 2,033,943 |
| levels3-loops2-units404 | f78c1edc28e3 | 1,588,948 | 194,893 | 1.130 | 60,049 | 8,047 | 1,528,189 |
| levels7-units340 | 34ed38242a89 | 1,590,024 | 101,985 | 1.106 | 111,688 | 11,621 | 2,196,841 |
| levels3-units600-steps40k | 6f03816c5051 | 2,999,744 | 166,225 | 0.989 | 57,237 | 11,234 | 1,642,367 |
| levels3-units720-steps40k | 48079bf05481 | 4,091,264 | 196,345 | 0.952 | 44,993 | 11,184 | 1,337,703 |
| tiny-16k-v3 | e255d2b8224d | 16,154 | 42,101 | 2.732 | 593,042 | 7,641 | 2,716,698 |
| mingru6-ecp5 | 42c760c221ef | 1,582,064 | 507,445 | 0.971 | 35,559 | 2,044 | 794,460 |
| mingru6-gf180 | 779c52fa51c1 | 4,129,096 | 854,613 | 0.865 | 19,616 | 1,751 | 580,902 |
| mingru6-units504-k7 | 276ecc9b4877 | 23,948,224 | 2,125,097 | 0.786 | 6,463 | 1,496 | 254,153 |
| mingru7-units448-k7 | 404631375f97 | 23,953,472 | 2,288,841 | **0.770** | 6,649 | 1,372 | 242,860 |

### Zero-Search Chess (Lichess Stockfish depth ≥ 18, 1 step = 1 move)

| Model | SHA-256 | ROM, bits | RAM, bits | Top-1 (bpm) | CPU moves/s | GPU 1-stream | GPU 1,024 streams |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| chess-tiny-16k | 00193474fe39 | 16,213 | 93,915 | 2.38% (8.958) | 233,950 | 16,712 | 3,948,018 |
| chess-ecp5 | 00b38ff3f943 | 1,579,304 | 282,934 | 28.97% (3.674) | 72,781 | 6,704 | 1,900,314 |
| chess-gf180 | 7340e950ca5c | 4,097,640 | 483,718 | 35.07% (3.171) | 40,173 | 5,395 | 1,290,411 |
| chess-k7 | d89bc66ad374 | 23,277,030 | 1,421,162 | **39.91% (2.856)** | 7,353 | 2,389 | 374,766 |

### Camera-to-Trajectory Driving (`comma2k19`, 1 step = 1 frame @ 20 Hz)

| Model | SHA-256 | ROM, bits | RAM, bits | Path MAE (1s / 3s) | CPU frames/s | GPU 1-stream | GPU 1,024 streams |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| driving-tiny-16k | bb1377c588c4 | 15,330 | 7,959 | 70.0 cm (21.8 / 159.1) | 1,430,386 | 10,292 | 6,734,346 |
| driving-ecp5 | 890fac4b2cda | 1,489,552 | 379,524 | 56.5 cm (19.0 / 125.5) | 82,833 | 2,977 | 1,337,471 |
| driving-gf180 | 974e810ba5e6 | 4,085,500 | 740,702 | 55.0 cm (17.9 / 124.0) | 22,754 | 2,475 | 788,368 |
| driving-k7 | cd4f9fe0a98e | 23,154,026 | 2,164,424 | **50.8 cm (17.6 / 111.7)** | 6,867 | 1,387 | 260,944 |

## Lattice ECP5-85F Chips (Yosys + `nextpnr-ecp5`)

- **Ticks per step** are counted in simulation with Verilator 5.052 (bit-exact vs. `ref.py`).
- **Clock, logic cells, flip-flops, block RAMs and multipliers** are for a
  Lattice ECP5-85F, built with Yosys 0.66 and `nextpnr-ecp5` 0.11.1 at seed 1.

| Model | Matrix lanes | Vector lanes | Ticks per step | Clock, MHz | Steps per second | Logic cells | Flip-flops | Block RAMs | Multipliers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| random-32 | 1 | 1 | 15,521 | 93.2 | 6,002 | 1,101 | 683 | 14 | 1 |
| random-32 | 32 | 4 | 800 | 85.6 | 107,021 | 5,234 | 2,856 | 19 | 4 |
| random-32 | 256 | 4 | 672 | 81.5 | 121,299 | 25,347 | 10,137 | 36 | 4 |
| stories-2 | 1 | 1 | 722,561 | 59.8 | 83 | 1,633 | 845 | 96 | 1 |
| stories-2 | 32 | 4 | 23,000 | 78.8 | 3,425 | 6,569 | 3,450 | 105 | 4 |
| stories-2 | 256 | 4 | 3,288 | 78.1 | 23,764 | 30,734 | 11,943 | 112 | 4 |
| levels3-units404 | 1 | 1 | 483,125 | 59.9 | 124 | 1,786 | 876 | 96 | 1 |
| levels3-units404 | 32 | 4 | 15,845 | 83.2 | 5,253 | 8,209 | 3,666 | 112 | 4 |
| levels3-units404 | 256 | 4 | 2,714 | 73.6 | **27,127** | 52,750 | 13,173 | 133 | 4 |
| levels3-units600-steps40k | 32 | 4 | 30,526 | 69.2 | 2,268 | 9,449 | 3,792 | 188 | 4 |
| levels3-units600-steps40k | 256 | 4 | 5,078 | does not fit | | | | | |
| mingru6-ecp5 | 256 | 4 | 5,838 | 51.6 | **8,833** | 57,286 | 15,591 | 198 | 12 |
| chess-ecp5 | 256 | 4 | 5,221 | 66.5 | **12,738** | 51,952 | 13,163 | 142 | 12 |
| driving-ecp5 | 256 | 4 | 5,579 | 64.6 | **11,581** | 54,871 | 13,263 | 117 | 12 |

*(Note: Small-depth `≤ 64`-word constant-vector ROMs and RAM slots now pack into shared `DP16KD` banks with early `next` scheduling and combinational `shr`, cutting `driving-ecp5` from 24,287 FFs + 304 `TRELLIS_DPR16X4` to 13,263 FFs + 0 `TRELLIS_DPR16X4` and closing `nextpnr-ecp5` in ~14 min—all three ECP5 flagships now close full P&R. On `levels3-units404` and `chess-ecp5`, seed-1 `nextpnr-ecp5` Fmax shifted slightly from earlier builds—77.1 → 73.6 MHz and 72.8 → 66.5 MHz—while LUTs/FFs dropped and `ticks` improved.)*

## Kintex-7 XC7K480T (Synthesis, Pre-P&R)

- **Ticks per step** are bit-exact in Verilator 5.052 (`compile.py` with shared vector-lane multipliers and small-depth ROM/RAM bank packing).
- **LUTs, FFs, `RAMB36E1`, and `DSP48E1`** are post-synthesis counts from Yosys 0.66 (`synth_xilinx -family xc7`, out of 298,600 LUTs, 597,200 FFs, 955 `RAMB36E1`, 1,920 `DSP48E1`).
- Place-and-route Fmax and real hardware speed will be recorded here once the `YZCA-00338` board is brought up (`#6` / `#7`). At 150 MHz, all three K7 flagships beat both 1-core `cpu.c` and 1-stream RTX 3090 (while losing to 1,024-stream GPU throughput by ~30–42×).

| Task | Model | Matrix × Vector | Ticks/step | Projected @ 150 MHz | vs. 1-core CPU / 1-stream GPU | LUTs | Flip-flops | `RAMB36E1` | `DSP48E1` |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Language | `mingru7-units448-k7` | 512 × 8 | 20,655 | 7,262 B/s | 1.09× / 5.29× | 89,452 | 47,579 | 730 | 24 |
| Language | `mingru7-units448-k7` | 512 × 16 | 18,951 | **7,915 B/s** | 1.19× / 5.77× | 75,124 | 35,644 | 740 (+48 R18) | 48 |
| Chess | `chess-k7` | 512 × 8 | 17,744 | 8,454 moves/s | 1.15× / 3.54× | — | — | — | — |
| Chess | `chess-k7` | 512 × 16 | 16,951 | **8,849 moves/s** | 1.20× / 3.70× | 67,786 | 30,590 | 644 (+36 R18) | 48 |
| Driving | `driving-k7` | 512 × 8 | 21,258 | 7,056 fps | 1.03× / 5.09× | — | — | — | — |
| Driving | `driving-k7` | 512 × 16 | 19,604 | **7,651 fps** | 1.11× / 5.52× | 68,082 | 32,468 | 698 (+23 R18) | 48 |

## Tiny Tapeout ASIC (IHP SG13G2 130 nm, Post-Synthesis)

- Synthesized with Yosys 0.66 + ABC (`-DSYNTHESIS`, `sg13g2_stdcell_typ_1p20V_25C.lib`) from `compile.py --tiny` (`1 × 1` combinational logic ROMs + streaming vector-input `matmul` projection + fused streaming `matmul → sampling/argmax` tail + combinational inline ops).
- All builds verified bit-exact against `ref.py` in Verilator. On IHP SG13G2 Tiny Tapeout, a `2 × 2` (4-tile) slot provides ~136,000 µm² and a `4 × 2` (8-tile) slot provides ~272,000 µm² core area.

| Task | Build | Ticks/step | Flip-flops | Sequential area, µm² | Total area, µm² | Est. TT IHP slot |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Language | `tiny-16k-v3` (standard `1 × 1`) | 5,499 | 10,274 | 503,311 | 792,008 | >24 tiles (does not fit) |
| Language | `tiny-16k-v3` (`--tiny 1 × 1`, core) | 4,423 | 1,732 | 84,849 | **167,158** | `4 × 2` (~61% density) |
| Language | `tiny-16k-v3` (`--tiny 1 × 1` + `chip.v` UART) | 4,423 | 1,904 | 93,275 | **181,464** | `4 × 2` (~67%) / `6 × 2` |
| Chess | `chess-tiny-16k` (`--tiny 1 × 1`, core) | 6,445 | 633 | 31,010 | **79,323** | **`2 × 2`** (~58% density) |
| Chess | `chess-tiny-16k` (`--tiny 1 × 1` + `chip.v` UART) | 6,445 | 824 | 40,367 | **97,626** | **`2 × 2`** (~72%) / `3 × 2` |
| Driving | `driving-tiny-16k` (`--tiny 1 × 1`, core) | 1,413 | 1,374 | 67,311 | **162,149** | **`4 × 2`** (~60% density) |
| Driving | `driving-tiny-16k` (`--tiny 1 × 1` + `chip.v` UART) | 1,413 | 1,652 | 80,929 | **188,946** | **`4 × 2`** (~69%) / `6 × 2` |

## Energy Baselines (Watts & Joules/step)

Reproducible via `python bench.py --energy --seconds 3.0 models/*.pc`:

- **GPU (measured, NVML):** NVIDIA GeForce RTX 3090 board energy read directly from the hardware cumulative millijoule accumulator (`nvmlDeviceGetTotalEnergyConsumption` via `ctypes` on `libnvidia-ml.so.1`, zero external packages) over an uninterrupted 3.0 s CUDA Graph window (`allow_tf32 = False`, after 0.5 s steady-state warmup, bit-exact verified against [ref.py](ref.py)). True P8 idle is ~24.5 W (~110 W once a CUDA context is active).
- **CPU (Intel RAPL, ready in `bench.py --energy`):** Reads `/sys/class/powercap/intel-rapl:0/energy_uj` (package) and `intel-rapl:0:0/energy_uj` (core) with wrap-around handling when readable. On this host `energy_uj` is `0400 root`, so CPU Watts/Joule rows are left unmeasured (`—`) rather than estimated—run `sudo python3 bench.py --energy ...` (or grant read access) to populate them.
- **FPGA (awaiting physical XC7K480T):** Wall/rail Watts and Joules/step will be measured and added here once the `YZCA-00338` board arrives (`#6` / `#8`).

| Task | Model | GPU 1-stream W | GPU 1-stream s/s | GPU 1-stream J/step | GPU 1-stream s/J | GPU 1,024 W | GPU 1,024 s/s | GPU 1,024 J/step | GPU 1,024 s/J |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Language | `tiny-16k-v3` | 159.5 W | 8,186 | 19.48 mJ | 51 | 314.9 W | 2,714,951 | 116.0 µJ | 8,622 |
| Language | `levels3-units404` | 176.3 W | 12,512 | 14.09 mJ | 71 | 365.9 W | 2,039,995 | 179.4 µJ | 5,575 |
| Language | `mingru6-ecp5` | 156.3 W | 2,076 | 75.32 mJ | 13 | 325.1 W | 800,804 | 405.9 µJ | 2,463 |
| Language | `mingru6-gf180` | 165.5 W | 1,763 | 93.90 mJ | 11 | 360.4 W | 605,461 | 595.2 µJ | 1,680 |
| Language | `mingru7-units448-k7` | 178.8 W | 1,386 | **129.05 mJ** | 8 | 373.9 W | 244,711 | **1.53 mJ** | 654 |
| Chess | `chess-tiny-16k` | 159.6 W | 18,783 | 8.50 mJ | 118 | 307.5 W | 4,125,808 | 74.5 µJ | 13,417 |
| Chess | `chess-ecp5` | 163.4 W | 7,532 | 21.70 mJ | 46 | 342.6 W | 2,025,029 | 169.2 µJ | 5,911 |
| Chess | `chess-gf180` | 170.2 W | 6,050 | 28.13 mJ | 36 | 364.3 W | 1,344,050 | 271.0 µJ | 3,690 |
| Chess | `chess-k7` | 182.7 W | 2,677 | **68.26 mJ** | 15 | 373.4 W | 392,434 | **951.5 µJ** | 1,051 |
| Driving | `driving-tiny-16k` | 160.0 W | 11,526 | 13.88 mJ | 72 | 206.5 W | 7,477,798 | 27.6 µJ | 36,216 |
| Driving | `driving-ecp5` | 160.1 W | 3,342 | 47.91 mJ | 21 | 325.7 W | 1,336,187 | 243.8 µJ | 4,102 |
| Driving | `driving-gf180` | 163.6 W | 2,470 | 66.23 mJ | 15 | 362.1 W | 787,080 | 460.1 µJ | 2,173 |
| Driving | `driving-k7` | 181.9 W | 1,450 | **125.41 mJ** | 8 | 360.0 W | 264,948 | **1.36 mJ** | 736 |

*(Honest takeaway: At 1 stream—the real-time single-agent regime—an RTX 3090 burns **68–129 mJ/step** across the K7 flagships (`8–15 steps/J`). At 1,024 streams, however, the same RTX 3090 amortizes its ~360–374 W draw down to **0.95–1.53 mJ/step** (`654–1,051 steps/J`), which will rival or beat a ~15–20 W 28 nm Kintex-7 FPGA on batched energy per step. Winning batched energy decisively is why the roadmap targets custom mask-ROM silicon beyond the K7 FPGA proof.)*
