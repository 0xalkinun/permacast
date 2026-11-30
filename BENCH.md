# Bench

What the compiler makes of each model across all three first-class tasks
(**Language**, **Chess**, and **Driving**). Every chip, CPU run, and GPU run
here matches [ref.py](ref.py) bit for bit.

## Models & Software Baselines

- **ROM and RAM bits** are the memory the model declares: its constants, and
  every other vector.
- **CPU steps per second** are for `cpu.c` (packed 2/4/8/16-bit multi-row
  AVX2/AVX-VNNI + fused matmul epilogues & LERP) built with GCC 16.2.1
  (`-O3 -march=native -fwrapv`) on one core of a 12th Gen Intel Core i7-12700KF.
- **GPU steps per second** are for `gpu.py` (`nvcc` 13.4 CUDA C codegen:
  persistent cooperative `__dp4a` megakernel for 1 stream, paired Ampere INT8
  Tensor Core `mma.sync` GEMMs + CUDA Graph replay for 1,024 streams) on an
  NVIDIA GeForce RTX 3090.

### Language Modeling (TinyStories, held-out bits per byte — lower is better)

| Model | SHA-256 | ROM, bits | RAM, bits | Bits per byte | CPU steps/s | GPU 1-stream | GPU 1,024 streams |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| random-32 | f75ff9cdadc1 | 163,200 | 19,241 | 8.121 | 1,391,146 | 218,682 | 10,493,705 |
| stories-2 | 4a851456186c | 1,587,712 | 133,897 | 1.149 | 172,634 | 79,165 | 7,041,621 |
| loops2-units512 | c372d2317dc0 | 1,587,200 | 234,761 | 1.149 | 105,419 | 56,977 | 5,535,182 |
| levels3-units404 | 5acad3045405 | 1,588,544 | 114,093 | 1.097 | 224,462 | 84,868 | 7,200,020 |
| levels3-loops2-units404 | f78c1edc28e3 | 1,588,948 | 194,893 | 1.130 | 142,582 | 63,453 | 5,857,029 |
| levels7-units340 | 34ed38242a89 | 1,590,024 | 101,985 | 1.106 | 279,658 | 85,423 | 7,420,849 |
| levels3-units600-steps40k | 6f03816c5051 | 2,999,744 | 166,225 | 0.989 | 131,613 | 65,620 | 6,565,195 |
| levels3-units720-steps40k | 48079bf05481 | 4,091,264 | 196,345 | 0.952 | 97,760 | 66,265 | 5,704,604 |
| tiny-16k-v3 | e255d2b8224d | 16,154 | 42,101 | 2.732 | 1,158,463 | 187,061 | 8,942,503 |
| mingru6-ecp5 | 42c760c221ef | 1,582,064 | 507,445 | 0.971 | 147,770 | 27,112 | 3,922,173 |
| mingru6-gf180 | 779c52fa51c1 | 4,129,096 | 854,613 | 0.865 | 75,277 | 24,932 | 3,080,256 |
| mingru6-units504-k7 | 276ecc9b4877 | 23,948,224 | 2,125,097 | 0.786 | 15,977 | 17,988 | 1,661,971 |
| mingru7-units448-k7 | 404631375f97 | 23,953,472 | 2,288,841 | **0.770** | 15,820 | 16,125 | 1,496,171 |

### Zero-Search Chess (Lichess Stockfish depth ≥ 18, 1 step = 1 move)

| Model | SHA-256 | ROM, bits | RAM, bits | Top-1 (bpm) | CPU moves/s | GPU 1-stream | GPU 1,024 streams |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| chess-tiny-16k | 00193474fe39 | 16,213 | 93,915 | 2.38% (8.958) | 663,817 | 29,946 | 13,125,875 |
| chess-ecp5 | 00b38ff3f943 | 1,579,304 | 282,934 | 28.97% (3.674) | 183,586 | 49,930 | 8,426,924 |
| chess-gf180 | 7340e950ca5c | 4,097,640 | 483,718 | 35.07% (3.171) | 86,335 | 38,016 | 6,470,995 |
| chess-k7 | d89bc66ad374 | 23,277,030 | 1,421,162 | **39.91% (2.856)** | 17,197 | 24,868 | 2,515,148 |

### Camera-to-Trajectory Driving (`comma2k19`, 1 step = 1 frame @ 20 Hz)

| Model | SHA-256 | ROM, bits | RAM, bits | Path MAE (1s / 3s) | CPU frames/s | GPU 1-stream | GPU 1,024 streams |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| driving-tiny-16k | bb1377c588c4 | 15,330 | 7,959 | 70.0 cm (21.8 / 159.1) | 3,832,313 | 273,722 | 27,655,307 |
| driving-ecp5 | 890fac4b2cda | 1,489,552 | 379,524 | 56.5 cm (19.0 / 125.5) | 192,358 | 40,352 | 7,847,765 |
| driving-gf180 | 974e810ba5e6 | 4,085,500 | 740,702 | 55.0 cm (17.9 / 124.0) | 76,081 | 29,855 | 4,346,370 |
| driving-k7 | cd4f9fe0a98e | 23,154,026 | 2,164,424 | **50.8 cm (17.6 / 111.7)** | 16,514 | 17,324 | 1,720,943 |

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
| levels3-units404 | 256 | 4 | 2,714 | 73.6 | 27,127 | 52,750 | 13,173 | 133 | 4 |
| levels3-units404 (`U=2`) | 256 | 4 | **1,709** | 69.4 | **40,595** | 48,532 | 17,909 | 155 | 5 |
| levels3-units404 (`U=4`) | 128 | 8 | 1,396 | 52.3 | 37,463 | 41,406 | 13,923 | 163 | 11 |
| levels3-units600-steps40k | 32 | 4 | 30,526 | 69.2 | 2,268 | 9,449 | 3,792 | 188 | 4 |
| levels3-units600-steps40k | 256 | 4 | 5,078 | does not fit | | | | | |
| mingru6-ecp5 | 256 | 4 | 5,838 | 51.6 | 8,833 | 57,286 | 15,591 | 198 | 12 |
| mingru6-ecp5 (`U=2`) | 128 | 4 | **4,653** | 59.2 | **12,722** | 34,146 | 9,869 | 133 | 8 |
| chess-ecp5 | 256 | 4 | 5,221 | 66.5 | **12,738** | 51,952 | 13,163 | 142 | 12 |
| chess-ecp5 (`U=2`) | 128 | 4 | 4,944 | 59.5 | 12,035 | 31,403 | 8,838 | 142 | 9 |
| driving-ecp5 | 256 | 4 | 5,579 | 64.6 | 11,581 | 54,871 | 13,263 | 117 | 12 |
| driving-ecp5 (`U=2`) | 128 | 4 | **4,133** | 63.3 | **15,316** | 32,105 | 9,356 | 120 | 9 |

*(Note: Real `nextpnr-ecp5` P&R at `U=2` pushes `levels3-units404` to **40,595 steps/s** (+43% over the prior 28,327 record, with fewer LUTs), `mingru6-ecp5` (`128 × 4 × 2`) to **12,722 B/s** (+44% faster with 40% fewer LUTs and 33% fewer BRAMs), and `driving-ecp5` (`128 × 4 × 2`) to **15,316 fps** (766× real-time, +32% faster with 41% fewer LUTs). Notice `levels3-units404` `128 × 8 × 4` has fewer ticks (1,396 vs. 1,709) but lower routed Fmax (52.3 vs. 69.4 MHz, `LTP` 19 vs. 15), illustrating why `bench.py --rtl` gates on logic depth.)*

## Kintex-7 XC7K480T (Synthesis, Pre-P&R)

- **Ticks per step** are bit-exact in Verilator 5.052 (`compile.py` with `U`-way K-unrolled sign-magnitude/carry-in MAC banks, 2-bank power-of-two `mat_m` BRAM splitting, fused 2-stage store-engine matmul epilogues, hard matmul-drain RAM-bank conflict avoidance, shared vector-lane multipliers, and small-depth ROM/RAM bank packing).
- **LUTs, FFs, `RAMB36E1`, and `DSP48E1`** are post-synthesis counts from Yosys 0.66 (`synth_xilinx -family xc7`, out of 298,600 LUTs, 597,200 FFs, 955 `RAMB36E1`, 1,920 `DSP48E1`).
- Place-and-route Fmax and real hardware speed will be recorded here once the `YZCA-00338` board is brought up. At `512 × 64 × 8` (4,096 MACs/tick; 57–64% LUTs, 11–14% FFs, 71–76% `RAMB36E1`, 7% `DSP48E1`), projected 150 MHz throughput is **42.1k–49.0k steps/s** (`5.44–6.19×` faster than the original `512 × 16 × 1` sequential build), beating both the hardened 1-core AVX-VNNI CPU (`2.55–3.10×`) and 1-stream persistent CUDA RTX 3090 (`1.94–3.04×`)—and still beating both even at a conservative 100 MHz (`1.70–2.07×` CPU, `1.29–2.03×` 1-stream GPU). Even the lower-area `512 × 16 × 4` fallback (28–33% LUTs) beats both single-stream baselines at 150 MHz. Against the 1,024-stream Tensor-Core GPU, a single K7 still trails by `31–52×` on raw batched throughput.

| Task | Model | `L × V × U` | Ticks/step | Projected @ 150 MHz | vs. 1-core CPU / 1-stream GPU | LUTs | Flip-flops | `RAMB36E1` | `DSP48E1` | `LTP` |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Language | `mingru7-units448-k7` | 512 × 16 × 1 | 18,951 | 7,915 B/s | 0.50× / 0.49× | 75,124 | 35,644 | 740 (+48 R18) | 48 | — |
| Language | `mingru7-units448-k7` | 512 × 16 × 4 | 6,403 | 23,427 B/s | 1.48× / 1.45× | 98,538 | 47,907 | 716 | 32 | — |
| Language | `mingru7-units448-k7` | **512 × 64 × 8** | **3,060** | **49,020 B/s** | **3.10× / 3.04×** | 179,712 | 80,075 | 700 (+58 R18) | 128 | **18** |
| Chess | `chess-k7` | 512 × 16 × 1 | 16,951 | 8,849 moves/s | 0.51× / 0.36× | 67,786 | 30,590 | 644 (+36 R18) | 48 | — |
| Chess | `chess-k7` | 512 × 16 × 4 | 5,561 | 26,974 moves/s | 1.57× / 1.08× | 84,381 | 43,280 | 691 (+24 R18) | 35 | — |
| Chess | `chess-k7` | **512 × 64 × 8** | **3,082** | **48,670 moves/s** | **2.83× / 1.96×** | 165,039 | 64,676 | 700 | 135 | **18** |
| Driving | `driving-k7` | 512 × 16 × 1 | 19,604 | 7,651 fps | 0.46× / 0.44× | 68,082 | 32,468 | 698 (+23 R18) | 48 | — |
| Driving | `driving-k7` | 512 × 16 × 4 | 6,873 | 21,825 fps | 1.32× / 1.26× | 87,485 | 41,574 | 670 | 35 | — |
| Driving | `driving-k7` | **512 × 64 × 8** | **3,561** | **42,123 fps** | **2.55× / 2.43×** | 169,156 | 68,345 | 657 (+13 R18) | 135 | **17** |

## Tiny Tapeout ASIC (IHP SG13G2 130 nm, Post-Synthesis)

- Synthesized with Yosys 0.66 + ABC (`-DSYNTHESIS`, flattened, `sg13g2_stdcell_typ_1p20V_25C.lib`, reproducible via `python bench.py --tiny-rtl`) from `compile.py --tiny` (`1 × 1` combinational logic ROMs + single-stage `RD=1` read + circular shift-register sequential RAMs including streaming input + fused store-engine epilogues with shared lane/epilogue multiplier + streaming input/argmax) and [boards/tt-ihp.v](boards/tt-ihp.v) (`tt_um_permacast`).
- All builds verified bit-exact against `ref.py` in Verilator. On IHP SG13G2 Tiny Tapeout, a `2 × 2` (4-tile) slot provides ~136,000 µm², `3 × 2` provides ~204,000 µm², and `4 × 2` (8-tile) provides ~272,000 µm² core area.

| Task | Build | Ticks/step | Flip-flops | Sequential area, µm² | Total area, µm² | Est. TT IHP slot |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Language | `tiny-16k-v3` (standard `1 × 1`) | 5,499 | 10,274 | 503,311 | 792,008 | >24 tiles (does not fit) |
| Language | `tiny-16k-v3` (`--tiny 1 × 1`, core) | 4,365 | 1,337 | 65,498 | **128,171** | **`3 × 2`** (~63% density) / `4 × 2` (~47%) |
| Language | `tiny-16k-v3` (`--tiny 1 × 1` + `tt-ihp.v` UART) | 4,365 | 1,509 | 73,924 | **142,227** | **`3 × 2`** (~70% density) / `4 × 2` (~52%) |
| Chess | `chess-tiny-16k` (`--tiny 1 × 1`, core) | 6,433 | 428 | 20,967 | **61,922** | **`2 × 2`** (~46% density) |
| Chess | `chess-tiny-16k` (`--tiny 1 × 1` + `tt-ihp.v` UART) | 6,433 | 534 | 26,160 | **70,890** | **`2 × 2`** (~52% density) |
| Driving | `driving-tiny-16k` (`--tiny 1 × 1`, core) | 1,378 | 967 | 47,372 | **122,363** | **`3 × 2`** (~60% density) / `4 × 2` (~45%) |
| Driving | `driving-tiny-16k` (`--tiny 1 × 1` + `tt-ihp.v` UART) | 1,378 | 1,163 | 56,974 | **139,315** | **`3 × 2`** (~68% density) / `4 × 2` (~51%) |

## Energy Baselines (Watts & Joules/step)

Reproducible via `python bench.py --energy --seconds 3.0 models/*.pc`:

- **GPU (measured, NVML):** NVIDIA GeForce RTX 3090 board energy read directly from the hardware cumulative millijoule accumulator (`nvmlDeviceGetTotalEnergyConsumption` via `ctypes` on `libnvidia-ml.so.1`, zero external packages) over an uninterrupted 3.0 s window (`gpu.py` compiled CUDA backend, after 0.5 s steady-state warmup, bit-exact verified against [ref.py](ref.py)). True P8 idle is ~23.4 W.
- **CPU (Intel RAPL, ready in `bench.py --energy`):** Reads `/sys/class/powercap/intel-rapl:0/energy_uj` (package) and `intel-rapl:0:0/energy_uj` (core) with wrap-around handling when readable. On this host `energy_uj` is `0400 root`, so CPU Watts/Joule rows are left unmeasured (`—`) rather than estimated—run `sudo python3 bench.py --energy ...` (or grant read access) to populate them.
- **FPGA (awaiting physical XC7K480T):** Wall/rail Watts and Joules/step will be measured and added here once the `YZCA-00338` board arrives.

| Task | Model | GPU 1-stream W | GPU 1-stream s/s | GPU 1-stream J/step | GPU 1-stream s/J | GPU 1,024 W | GPU 1,024 s/s | GPU 1,024 J/step | GPU 1,024 s/J |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Language | `tiny-16k-v3` | 151.1 W | 185,352 | 815.0 µJ | 1,227 | 186.7 W | 8,966,390 | 20.8 µJ | 48,022 |
| Language | `levels3-units404` | 173.5 W | 83,965 | 2.07 mJ | 484 | 238.0 W | 7,122,930 | 33.4 µJ | 29,933 |
| Language | `mingru6-ecp5` | 165.5 W | 26,852 | 6.17 mJ | 162 | 241.8 W | 3,889,645 | 62.2 µJ | 16,088 |
| Language | `mingru6-gf180` | 170.4 W | 25,879 | 6.58 mJ | 152 | 274.5 W | 3,264,028 | 84.1 µJ | 11,891 |
| Language | `mingru7-units448-k7` | 198.9 W | 17,700 | **11.24 mJ** | 89 | 317.4 W | 1,595,381 | **199.0 µJ** | 5,026 |
| Chess | `chess-tiny-16k` | 154.7 W | 30,204 | 5.12 mJ | 195 | 298.9 W | 13,047,868 | 22.9 µJ | 43,660 |
| Chess | `chess-ecp5` | 177.8 W | 53,144 | 3.35 mJ | 299 | 320.7 W | 8,293,641 | 38.7 µJ | 25,865 |
| Chess | `chess-gf180` | 175.2 W | 40,452 | 4.33 mJ | 231 | 349.9 W | 6,657,541 | 52.5 µJ | 19,030 |
| Chess | `chess-k7` | 202.8 W | 26,133 | **7.76 mJ** | 129 | 365.0 W | 2,593,153 | **140.8 µJ** | 7,104 |
| Driving | `driving-tiny-16k` | 154.6 W | 289,105 | 534.6 µJ | 1,870 | 177.6 W | 27,502,096 | 6.5 µJ | 154,865 |
| Driving | `driving-ecp5` | 166.1 W | 41,891 | 3.97 mJ | 252 | 268.0 W | 7,870,799 | 34.1 µJ | 29,366 |
| Driving | `driving-gf180` | 169.5 W | 31,886 | 5.32 mJ | 188 | 303.9 W | 4,510,758 | 67.4 µJ | 14,842 |
| Driving | `driving-k7` | 191.7 W | 17,992 | **10.66 mJ** | 94 | 325.0 W | 1,784,675 | **182.1 µJ** | 5,492 |

*(Honest takeaway: Hardening `gpu.py` with a persistent cooperative `__dp4a` kernel cut 1-stream RTX 3090 energy by 9–12× down to **7.8–11.2 mJ/step** (`89–129 steps/J`) across the K7 flagships; physical K7 wall/rail Watts and J/step at 42k–49k steps/s will be measured here once the `YZCA-00338` board arrives. At 1,024 streams, however, Ampere INT8 Tensor Cores drive the same RTX 3090 down to **141–199 µJ/step** (`5,026–7,104 steps/J`), which decisively beats any 28 nm FPGA on batched energy per step. Winning batched energy requires custom mask-ROM silicon beyond an FPGA.)*
