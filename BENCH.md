# Bench

What the compiler makes of each model across all three first-class tasks
(**Language**, **Chess**, and **Driving**). Every chip, CPU run, and GPU run
here matches [ref.py](ref.py) bit for bit.

## Models & Software Baselines

- **ROM and RAM bits** are the memory the model declares: its constants, and
  every other vector.
- **CPU steps per second** are for `cpu.c` (L2-fit zero-unpack 8-bit + packed
  2/4/8/16-bit multi-row AVX2/AVX-VNNI + fused matmul epilogues & LERP) built
  with GCC 16.2.1 (`-O3 -march=native -fwrapv`) on one core of a 12th Gen Intel
  Core i7-12700KF.
- **GPU steps per second** are for `gpu.py` (`nvcc` 13.4 CUDA C codegen:
  persistent cooperative `__dp4a` megakernel for 1 stream, paired Ampere INT8
  Tensor Core `mma.sync` GEMMs + CUDA Graph replay for 1,024 streams) on an
  NVIDIA GeForce RTX 3090.

### Language Modeling (TinyStories, held-out bits per byte — lower is better)

| Model | SHA-256 | ROM, bits | RAM, bits | Bits per byte | CPU steps/s | GPU 1-stream | GPU 1,024 streams |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| random-32 | f75ff9cdadc1 | 163,200 | 19,241 | 8.121 | 1,411,261 | 218,682 | 10,493,705 |
| stories-2 | 4a851456186c | 1,587,712 | 133,897 | 1.149 | 168,631 | 79,165 | 7,041,621 |
| loops2-units512 | c372d2317dc0 | 1,587,200 | 234,761 | 1.149 | 109,431 | 56,977 | 5,535,182 |
| levels3-units404 | 5acad3045405 | 1,588,544 | 114,093 | 1.097 | 243,616 | 84,868 | 7,200,020 |
| levels3-loops2-units404 | f78c1edc28e3 | 1,588,948 | 194,893 | 1.130 | 154,327 | 63,453 | 5,857,029 |
| levels7-units340 | 34ed38242a89 | 1,590,024 | 101,985 | 1.106 | 303,824 | 85,423 | 7,420,849 |
| levels3-units600-steps40k | 6f03816c5051 | 2,999,744 | 166,225 | 0.989 | 139,106 | 65,620 | 6,565,195 |
| levels3-units720-steps40k | 48079bf05481 | 4,091,264 | 196,345 | 0.952 | 105,178 | 66,265 | 5,704,604 |
| tiny-16k-v3 | e255d2b8224d | 16,154 | 42,101 | 2.732 | 1,153,764 | 187,061 | 8,942,503 |
| tiny-16k-v4 | 7d1f6354d7a4 | 15,957 | 45,875 | 2.730 | 1,061,170 | 145,722 | 8,406,328 |
| tiny-16k-2x2 | 747582714aa6 | 15,492 | 40,258 | 2.897 | 1,210,757 | 182,757 | 9,005,380 |
| mingru6-ecp5 | 42c760c221ef | 1,582,064 | 507,445 | 0.971 | 166,233 | 27,112 | 3,922,173 |
| mingru6-gf180 | 779c52fa51c1 | 4,129,096 | 854,613 | 0.865 | 78,611 | 24,932 | 3,080,256 |
| mingru6-units504-k7 | 276ecc9b4877 | 23,948,224 | 2,125,097 | 0.786 | 16,102 | 17,988 | 1,661,971 |
| mingru7-units448-k7 | 404631375f97 | 23,953,472 | 2,288,841 | **0.770** | 16,310 | 16,125 | 1,496,171 |

### Zero-Search Chess (Lichess Stockfish depth ≥ 18, 1 step = 1 move)

| Model | SHA-256 | ROM, bits | RAM, bits | Top-1 (bpm) | CPU moves/s | GPU 1-stream | GPU 1,024 streams |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| chess-tiny-16k | 00193474fe39 | 16,213 | 93,915 | 2.38% (8.958) | 659,240 | 29,946 | 13,125,875 |
| chess-ecp5 | 00b38ff3f943 | 1,579,304 | 282,934 | 28.97% (3.674) | 205,372 | 49,930 | 8,426,924 |
| chess-gf180 | 7340e950ca5c | 4,097,640 | 483,718 | 35.07% (3.171) | 91,051 | 38,016 | 6,470,995 |
| chess-k7 | d89bc66ad374 | 23,277,030 | 1,421,162 | **39.91% (2.856)** | 17,325 | 24,868 | 2,515,148 |

### Camera-to-Trajectory Driving (`comma2k19`, 1 step = 1 frame @ 20 Hz)

| Model | SHA-256 | ROM, bits | RAM, bits | Path MAE (1s / 3s) | CPU frames/s | GPU 1-stream | GPU 1,024 streams |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| driving-tiny-16k | bb1377c588c4 | 15,330 | 7,959 | 70.0 cm (21.8 / 159.1) | 4,618,313 | 273,722 | 27,655,307 |
| driving-tiny-16k-2x2 | cc4c930f0ece | 11,286 | 3,906 | 64.3 cm (20.7 / 143.8) | 4,694,077 | 233,080 | 25,867,591 |
| driving-tiny-16k-v2 | 39b53e60f7b9 | 13,398 | 5,082 | 62.6 cm (21.7 / 139.1) | 4,437,149 | 226,235 | 26,206,587 |
| driving-ecp5 | 890fac4b2cda | 1,489,552 | 379,524 | 56.5 cm (19.0 / 125.5) | 230,573 | 40,352 | 7,847,765 |
| driving-ecp5-v2 | a406667a0be4 | 1,488,468 | 379,542 | 49.1 cm (17.0 / 111.8) | 224,808 | 40,586 | 7,838,491 |
| driving-gf180 | 974e810ba5e6 | 4,085,500 | 740,702 | 55.0 cm (17.9 / 124.0) | 80,727 | 29,855 | 4,346,370 |
| driving-gf180-v4 | dfbebc8acd4f | 4,117,962 | 669,714 | 49.8 cm (16.1 / 112.7) | 85,826 | 35,410 | 5,423,882 |
| driving-gf180-v5 | 3f42705ec90d | 4,074,346 | 865,948 | 48.9 cm (15.4 / 108.6) | 76,085 | 24,318 | 3,937,349 |
| driving-gf180-qat | e38115d0dcab | 4,117,472 | 659,634 | **48.2 cm (15.1 / 108.2)** | 81,725 | 34,005 | 5,073,219 |
| driving-k7 | cd4f9fe0a98e | 23,154,026 | 2,164,424 | 50.8 cm (17.6 / 111.7) | 16,856 | 17,324 | 1,720,943 |
| driving-k7-v2 | 9304dd560c7f | 23,152,196 | 2,168,456 | **46.6 cm (14.8 / 105.7)** | 16,959 | 17,182 | 1,732,698 |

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
| levels3-units404 (`U=2`) | 256 | 4 | 1,709 | 69.4 | 40,595 | 48,532 | 17,909 | 155 | 5 |
| levels3-units404 (`U=4`) | 128 | 8 | 1,396 | 52.3 | 37,463 | 41,406 | 13,923 | 163 | 11 |
| levels3-units404 (`U=2`) | 256 | 8 | **1,396** | 61.6 | **44,153** | 51,869 | 20,064 | 163 | 9 |
| levels3-units600-steps40k | 32 | 4 | 30,526 | 69.2 | 2,268 | 9,449 | 3,792 | 188 | 4 |
| levels3-units600-steps40k | 256 | 4 | 5,078 | does not fit | | | | | |
| mingru6-ecp5 | 256 | 4 | 5,838 | 51.6 | 8,833 | 57,286 | 15,591 | 198 | 12 |
| mingru6-ecp5 (`U=2`) | 128 | 4 | 4,653 | 59.2 | 12,722 | 34,146 | 9,869 | 133 | 8 |
| mingru6-ecp5 (`U=4`) | 128 | 8 | **2,591** | 41.8 | **16,126** | 55,231 | 12,987 | 163 | 16 |
| chess-ecp5 | 256 | 4 | 5,221 | 66.5 | 12,738 | 51,952 | 13,163 | 142 | 12 |
| chess-ecp5 (`U=2`) | 128 | 4 | 4,944 | 59.5 | 12,035 | 31,403 | 8,838 | 142 | 9 |
| chess-ecp5 (`U=2`) | 128 | 8 | **4,133** | 61.1 | **14,782** | 34,000 | 9,643 | 146 | 17 |
| driving-ecp5-v2 | 256 | 4 | 5,460 | 57.5 | 10,537 | 54,844 | 12,287 | 119 | 8 |
| driving-ecp5-v2 (`U=2`) | 128 | 4 | 4,133 | 58.0 | 14,026 | 33,036 | 9,563 | 120 | 9 |
| driving-ecp5-v2 (`U=4`) | 128 | 8 | **2,477** | 51.0 | **20,576** | 54,078 | 12,744 | 146 | 19 |

*(Note: Real `nextpnr-ecp5` P&R with `V=8` + O(1)-depth GF(2) `xorshift32` and K-unrolling pushes `levels3-units404` (`256 × 8 × 2`) to **44,153 steps/s** (+70% over the original 25,890 Track 2 baseline), `mingru6-ecp5` (`128 × 8 × 4`) to **16,126 B/s** (+83% over `256 × 4 × 1`), `chess-ecp5` (`128 × 8 × 2`) to **14,782 moves/s** (+16% with 35% fewer LUTs), and `driving-ecp5-v2` (`128 × 8 × 4`) to **20,576 fps** (1,029× real-time on a $15 ECP5-85F!).)*

## Kintex-7 XC7K480T (Synthesis, Pre-P&R)

- **Ticks per step** are bit-exact in Verilator 5.052 (`compile.py` with `U`-way K-unrolled sign-magnitude/carry-in MAC banks, 2-bank power-of-two `mat_m` BRAM splitting, fused 2-stage store-engine matmul epilogues, hard matmul-drain RAM-bank conflict avoidance, shared vector-lane multipliers, GF(2) O(1)-depth `xorshift32` for `V ≥ 8`, and small-depth ROM/RAM bank packing).
- **LUTs, FFs, `RAMB36E1`, and `DSP48E1`** are post-synthesis counts from Yosys 0.66 (`synth_xilinx -family xc7`, out of 298,600 LUTs, 597,200 FFs, 955 `RAMB36E1`, 1,920 `DSP48E1`).
- Place-and-route Fmax and real hardware speed will be recorded here once the `YZCA-00338` board is brought up. At `512 × 64 × 8` (4,096 MACs/tick; 55–60% LUTs, 11–13% FFs, 71–76% `RAMB36E1`, 7% `DSP48E1`), projected 150 MHz throughput is **42.1k–49.0k steps/s** (`5.44–6.19×` faster than the original `512 × 16 × 1` sequential build), beating both the hardened 1-core AVX-VNNI CPU (`2.48–3.01×`) and 1-stream persistent CUDA RTX 3090 (`1.96–3.04×`)—and still beating both even at a conservative 100 MHz (`1.66–2.00×` CPU, `1.30–2.03×` 1-stream GPU). Even the lower-area `512 × 16 × 4` fallback (28–33% LUTs) beats both single-stream baselines at 150 MHz. Against the 1,024-stream Tensor-Core GPU, a single K7 still trails by `31–52×` on raw batched throughput.

| Task | Model | `L × V × U` | Ticks/step | Projected @ 150 MHz | vs. 1-core CPU / 1-stream GPU | LUTs | Flip-flops | `RAMB36E1` | `DSP48E1` | `LTP` |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Language | `mingru7-units448-k7` | 512 × 16 × 1 | 18,951 | 7,915 B/s | 0.49× / 0.49× | 75,124 | 35,644 | 740 (+48 R18) | 48 | — |
| Language | `mingru7-units448-k7` | 512 × 16 × 4 | 6,403 | 23,427 B/s | 1.44× / 1.45× | 98,538 | 47,907 | 716 | 32 | — |
| Language | `mingru7-units448-k7` | **512 × 64 × 8** | **3,060** | **49,020 B/s** | **3.01× / 3.04×** | 179,712 | 80,075 | 700 (+58 R18) | 128 | **18** |
| Chess | `chess-k7` | 512 × 16 × 1 | 16,951 | 8,849 moves/s | 0.51× / 0.36× | 67,786 | 30,590 | 644 (+36 R18) | 48 | — |
| Chess | `chess-k7` | 512 × 16 × 4 | 5,561 | 26,974 moves/s | 1.56× / 1.08× | 84,381 | 43,280 | 691 (+24 R18) | 35 | — |
| Chess | `chess-k7` | **512 × 64 × 8** | **3,082** | **48,670 moves/s** | **2.81× / 1.96×** | 165,039 | 64,676 | 700 | 135 | **18** |
| Driving | `driving-k7` | 512 × 16 × 1 | 19,604 | 7,651 fps | 0.45× / 0.44× | 68,082 | 32,468 | 698 (+23 R18) | 48 | — |
| Driving | `driving-k7` | 512 × 16 × 4 | 6,873 | 21,825 fps | 1.29× / 1.26× | 87,485 | 41,574 | 670 | 35 | — |
| Driving | `driving-k7-v2` | **512 × 64 × 8** | **3,561** | **42,123 fps** | **2.48× / 2.45×** | 171,918 | 70,485 | 657 (+13 R18) | 135 | **21** |

## Tiny Tapeout ASIC (IHP SG13G2 130 nm — Physical GDSII Signoff)

- **Hardened end-to-end to tapeout-ready GDSII** using LibreLane 3.0.17 (`tt-support-tools`, `ihp-sg13g2` PDK, `CLOCK_PERIOD = 20 ns` / 50 MHz, `RUN_KLAYOUT_DRC = 1`) from `compile.py --tiny` (`1 × 1` combinational logic ROMs + single-stage `RD=1` read + circular shift-register RAMs + in-place matmul RAM reuse + fused store-engine epilogues with shared lane/epilogue multiplier + streaming input/argmax) wrapped in [boards/tt-ihp.v](boards/tt-ihp.v) (`tt_um_permacast`) + [chip.v](chip.v) (115200-baud UART at `DIVIDE = 434`).
- **Physical tile truth vs. Yosys synthesis:** Actual Tiny Tapeout IHP SG13G2 usable core areas are **`126,685 µm²`** (`2 × 2`, `0.132 mm²` die), **`193,261 µm²`** (`3 × 2`, `0.200 mm²` die), and **`259,837 µm²`** (`4 × 2`, `0.268 mm²` die). Post-CTS/resizer physical area expands **`1.31–1.36×`** over raw Yosys `-flatten` synthesis (primarily one `sg13g2_tiehi` per `sg13g2_dfrbpq_1` FF plus `sg13g2_dlygate4sd3_1` hold delay buffers on shift-register `Q→D` chains). Consequently, `chess-tiny-16k` physically closes **`2 × 2`** cleanly (`68.7%` util), while `driving-tiny-16k-2x2` and `tiny-16k-2x2` (whose raw Yosys areas looked `2 × 2`) physically require **`3 × 2`** (`69.3%` and `72.9%`), and the higher-accuracy `driving-tiny-16k-v2` and `tiny-16k-v4` champions close **`4 × 2`** (`62.3%` and `64.0%`).
- **Signoff & gate-level verification:** All five GDSII builds pass **0 KLayout DRC, 0 Magic DRC, 0 Netgen LVS, 0 Antenna, and 0 setup/hold/slew/cap violations** across all three PVT corners (`slow 1.08V 125°C`, `typ 1.20V 25°C`, `fast 1.32V -40°C`). Every final post-layout gate-level netlist (`tt_um_permacast.nl.v`, 12.8k–24.1k cells) is additionally simulated in Verilator from randomized 0/1 flip-flop power-up states over real 115200-baud UART and verified **bit-exact against [ref.py](ref.py)**.
- **OpenSTA power & compute energy** are measured post-layout at 50 MHz (`typ 1.20V 25°C`); core compute steps/s and nJ/step reflect the compute core at 50 MHz (`50e6 / ticks`, while host-driven 115200-baud UART is I/O-bound unless clocked faster or paired with SPI/parallel I/O). Raw Yosys pre-P&R area regression remains reproducible in seconds via `python bench.py --tiny-rtl`.

| Task | Model | TT IHP Slot | Die / Core | Post-Route StdCell (Util) | Cells (FFs) | Fmax (slow / typ) | Power @ 50 MHz | Core @ 50 MHz | Energy/step (Steps/J) | DRC / LVS / GL-Sim |
| --- | --- | :---: | --- | --- | --- | --- | ---: | ---: | --- | :---: |
| Chess | `chess-tiny-16k` | **`2 × 2`** | `0.132 mm²` (`126.7k µm²`) | `87,057 µm²` (**68.7%**) | `6,839` (`487` FF) | **81.9 / 128.2 MHz** | **1.84 mW** (`3.0 µW` lk) | `7,771` moves/s | **236.2 nJ** (**4.23M/J**) | **0 / 0 / bit-exact ✅** |
| Driving | `driving-tiny-16k-2x2` | **`3 × 2`** | `0.200 mm²` (`193.3k µm²`) | `133,973 µm²` (**69.3%**) | `9,818` (`839` FF) | **73.4 / 116.7 MHz** | **3.27 mW** (`4.6 µW` lk) | **43,478** fps | **75.2 nJ** (**13.29M/J**) | **0 / 0 / bit-exact ✅** |
| Language | `tiny-16k-2x2` | **`3 × 2`** | `0.200 mm²` (`193.3k µm²`) | `140,841 µm²` (**72.9%**) | `9,748` (`986` FF) | **72.3 / 112.9 MHz** | **4.44 mW** (`4.4 µW` lk) | `9,768` B/s | **454.6 nJ** (**2.20M/J**) | **0 / 0 / bit-exact ✅** |
| Driving | `driving-tiny-16k-v2` | **`4 × 2`** | `0.268 mm²` (`259.8k µm²`) | `161,935 µm²` (**62.3%**) | `11,535` (`1,063` FF) | **63.3 / 101.2 MHz** | **4.04 mW** (`7.3 µW` lk) | **33,738** fps | **119.8 nJ** (**8.35M/J**) | **0 / 0 / bit-exact ✅** |
| Language | `tiny-16k-v4` | **`4 × 2`** | `0.268 mm²` (`259.8k µm²`) | `166,397 µm²` (**64.0%**) | `10,948` (`1,214` FF) | **62.5 / 98.0 MHz** | **5.31 mW** (`7.1 µW` lk) | `8,386` B/s | **633.2 nJ** (**1.58M/J**) | **0 / 0 / bit-exact ✅** |

*(Pre-P&R Yosys baseline for comparison: standard non-`--tiny` `tiny-16k-v3` required `792,008 µm²` and `10,274` FFs (`>24` tiles, does not fit); `--tiny` cuts sequential area by ~10× and brings all three domains cleanly into `2 × 2`–`4 × 2` physical silicon.)*

## GF180MCU 1T Mask-ROM Macros (180 nm — `wafer.space` Target)

- **Open-source generator ([boards/gf180_rom.py](boards/gf180_rom.py)):** Zero-dependency Python generator that compiles any Permacast `.hex` weight bank directly into a 1-transistor-per-bit diffusion-programmed NOR mask-ROM macro (**GDSII + SPICE + LEF 5.7 + multi-corner `tt`/`ss`/`ff` Liberty `.lib` + glitch-free 2-stage clocked precharge-evaluate Verilog wrapper**) on official `gf180mcuD` PDK rules—supporting both **3.3V thin-oxide** (`nfet_03v3`/`pfet_03v3`, `0.64 × 0.84 µm = 0.538 µm²/bit`) and **5.0V thick-oxide** (`dualgate` + `V5_Xtor` + `nfet_05v0`/`pfet_05v0`, `0.72 × 1.56 µm = 1.123 µm²/bit` for native single-supply 5V `wafer.space` compatibility).
- **Physical verification:** Generated macros include integrated `Metal3` wordline straps, periodic `PCOMP`/`NCOMP` substrate/well taps (`DF.13`/`DF.14` compliant), and a 4-finger stacked `NWELL` PMOS bitline precharge strip (`N_PRE = 4`, cutting worst-case precharge time by 4× for `<1%` area). Verified with **0 FEOL/BEOL/offgrid/connectivity errors** on official `gf180mcuD` KLayout DRC (`gf180mcu.drc`), **100% transistor-for-transistor netlist match** on official KLayout LVS (`gf180mcu.lvs`), clean Yosys + OpenROAD LEF/LIB/STA ingestion (`gf180mcu_fd_sc_mcu7t5v0`, setup & hold met at 50 MHz), and bit-exact Verilator/Icarus simulation against `.hex`.
- **Density vs. foundry SRAM:** Foundry `gf180mcu_fd_ip_sram__sram512x8m8wm1` (4 Kbit) occupies `0.2094 mm²` (`0.0196 Mbit/mm²`). Our 1T NOR mask-ROM reaches **`1.581 Mbit/mm²`** array (`1.415 Mbit/mm²` with synthesized 7T decoder/mux periphery @ 70% util) at **3.3V** (**72–81× denser than foundry SRAM**), and **`0.728 Mbit/mm²`** array (`0.680 Mbit/mm²` with periphery) at **5.0V** (**35–37× denser**).
- **SPICE transient calibration (`ngspice` 42 on official `gf180mcuD` BSIM3):** Access times (`t_acc`), 90% precharge times (`t_pre90`), and dynamic read energies (`fJ/arr-bit`) below are calibrated directly to `ngspice` BSIM3 transient simulations (`design.ngspice` + `sm141064.ngspice`, distributed M2/M3/Poly2 RC from `gf180mcu_fd_sc_mcu7t5v0__nom.tlef`) across `tt` (25°C), `ss` (125°C), and `ff` (-40°C / 125°C leakage droop `<1.9%`). *(Honest correction: real BSIM3 sidewall/overlap drain capacitance and short-channel saturation are ~1.7–2.2× slower/heavier than our initial analytic Elmore RC estimate; SPICE also caught that a single-finger PMOS precharge transistor failed to finish precharging 512-row 5.0V bitlines at `ss` 125°C, which `N_PRE = 4` stacked PMOS fingers fixed cleanly.)*

| Benchmark Bank / Full Model | Voltage | Geometry (Banks) | Used Bits | Array Area | Array Density | Synth Periph (`7T`) | Full Density (w/ Periph @ 70%) | `wafer.space` 1×1 (`12.92 mm²`) | BSIM3 `t_acc` (`tt/ss`) / `t_pre90` (`ss`) / Energy (`tt`) |
| --- | :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| *Foundry SRAM (`sram512x8m8wm1`)* | *5.0V* | *512 × 8b (1)* | *4,096* | *0.2094 mm²* | *0.020 Mbit/mm²* | *included* | *0.020 Mbit/mm²* | *0.25 Mbit (ref)* | *—* |
| `driving-gf180-v5` `0_ep_add.hex` | **3.3V** | 426 × 304 (mux 4) | 129,200 | 0.0842 mm² | 1.538 Mbit/mm² | 0.0198 mm² | **1.150 Mbit/mm²** | **14.9 Mbit** | `1.14 / 1.74 ns` · `2.61 ns` · `718 fJ/arr-b` |
| `driving-gf180-v5` `0_ep_add.hex` | **5.0V** | 214 × 608 (mux 8) | 129,200 | 0.1832 mm² | 0.710 Mbit/mm² | 0.0236 mm² | **0.599 Mbit/mm²** | **7.7 Mbit** | `1.24 / 2.15 ns` · `3.49 ns` · `1,211 fJ/arr-b` |
| `driving-gf180-v5` `mat1.hex` | **3.3V** | 964 × 768 (mux 16) | 740,352 | 0.4682 mm² | **1.581 Mbit/mm²** | 0.0382 mm² | **1.415 Mbit/mm²** | **18.3 Mbit** | `2.74 / 4.20 ns` · `6.37 ns` · `1,936 fJ/arr-b` |
| `driving-gf180-v5` `mat1.hex` | **5.0V** | 482 × 1536 (mux 32) | 740,352 | 1.0172 mm² | **0.728 Mbit/mm²** | 0.0512 mm² | **0.680 Mbit/mm²** | **8.8 Mbit** | `2.86 / 4.90 ns` · `7.99 ns` · `3,070 fJ/arr-b` |
| Full `mingru6-gf180` (all ROMs) | **3.3V / 5.0V** | 14 banks (≤512 Kb) | 4,187,000 | **2.68 / 5.77 mm²** | 1.56 / 0.73 Mbit/mm² | — | — | **20.7% / 44.7% of die** | `≤1.78 / ≤3.38 ns` (`tt`) · `≤4.1 / ≤9.7 ns` (`ss` pre90) |
| Full `chess-gf180` (all ROMs) | **3.3V / 5.0V** | 10 banks (≤512 Kb) | 4,124,000 | **2.63 / 5.68 mm²** | 1.57 / 0.73 Mbit/mm² | — | — | **20.4% / 43.9% of die** | `≤1.88 / ≤3.55 ns` (`tt`) · `≤4.4 / ≤10.2 ns` (`ss` pre90) |
| Full `driving-gf180-v5` (all ROMs) | **3.3V / 5.0V** | 12 banks (≤512 Kb) | 4,092,000 | **2.61 / 5.64 mm²** | 1.57 / 0.73 Mbit/mm² | — | — | **20.2% / 43.6% of die** | `≤2.18 / ≤4.06 ns` (`tt`) · `≤5.1 / ≤11.7 ns` (`ss` pre90) |

### Transistor-Minimal 1T Mask-ROM Encoding, QAT & Open-PDK Crossover

- **Physical weight asymmetry (`ngspice` 42 BSIM3, 512-row bitline — 5.0V thick-oxide & 3.3V thin-oxide):** In a 1T diffusion-programmed NOR mask-ROM, `bit == 1` omits the NMOS pull-down (zero drain/gate capacitance, zero bitline discharge), whereas `bit == 0` instantiates an NMOS pull-down, yielding a superlinear bitline energy law $E_{\text{array}} \propto p_0(C_{\text{M2}} + p_0 R C_{\text{drain}})V_{\text{DD}}^2$. Direct `ngspice` BSIM3 sweeps (`sm141064.ngspice`, 512 rows) across `N_NMOS = 480 → 256 → 133 → 76 → 32` show:
  - **5.0V thick-oxide (`nfet_05v0`/`pfet_05v0`):** Expected bitline energy `E_bl·p0` drops **`43.8×`** (`7,886 → 2,865 → 1,083 → 511 → 180 fJ`, `15.4×` from `480 → 76`), `ss t_acc` improves **`2.93×`** (`7.08 → 4.75 → 3.47 → 2.88 → 2.42 ns`), and `ss t_pre90` improves **`2.45×`** (`9.03 → 7.08 → 5.34 → 4.41 → 3.68 ns`).
  - **3.3V thin-oxide (`nfet_03v3`/`pfet_03v3`):** Expected bitline energy `E_bl·p0` drops a further **`2.84×`** at every density (`2,779 → 1,004 → 380 → 180 → 63 fJ` — **`43.8×`** lower at `N=76` and **`125×`** lower at `N=32` vs. raw 5.0V!), while `ss t_acc` improves to `3.84 → 2.60 → 1.91 → 1.59 → 1.35 ns` (`ss t_pre90` `4.25 → 3.07 → 2.26 → 1.86 → 1.56 ns`).
- **Co-designed encoding (`--encode auto`) + Transistor-Deletion QAT (`--nmos-reg`):** [boards/gf180_rom.py](boards/gf180_rom.py) pairs balanced frequency-optimal $k$-bit symbol coding (`sym3`, post-register decode = zero half-cycle timing impact, `+3.8%` bank area) with per-bitline polarity inversion (`col_inv`, `0.0 µm²` periphery, guarantees `max_col_zeros ≤ rows/2`). Crucially, pushing weights toward zero *without* encoding **worsens** 1T NOR energy by **`+44–81%`** (two's-complement `0 = 000` maximizes NMOS count); co-designing `--nmos-reg` with `--encode auto` deletes **`51–87%`** of physical NMOS transistors and cuts 5.0V array energy **`2.65–11.5×`** while **matching or improving** held-out quality across all three domains (below, BSIM3-calibrated 5.0V `64 × 1` chips):

| Domain (Model / Setup) | `--nmos-reg λ` | Held-out Quality | Raw `p0` (`E_arr`) | Enc `p0` (NMOS vs. `λ=0` raw) | Enc `E_arr` (Ratio vs. `λ=0` raw) | Worst `ss` Fmax |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| **Chess** (`4.10 Mb`, 8k) | `0.00` | `28.95%` (`3.603 bpm`) | `0.556` (`2,931 fJ`) | `0.313` (`-43.8%`) | `1,311 fJ` (`2.24×↓`) | `70.2 MHz` |
| **Chess** (`4.10 Mb`, 8k) | **`0.75`** | **`29.62%` (`3.596 bpm`)** | `0.586` (`3,179 fJ`) | `0.273` (**`-50.8%`**) | `1,106 fJ` (**`2.65×↓`**) | `71.0 MHz` |
| **Chess** (`4.10 Mb`, 8k) | `2.00` | `28.92%` (`3.615 bpm`) | `0.656` (`3,804 fJ`) | `0.218` (**`-60.8%`**) | `850 fJ` (**`3.45×↓`**) | `73.0 MHz` |
| **Chess** (`4.10 Mb`, 8k) | `5.00` | `27.47%` (`3.710 bpm`) | `0.769` (`4,955 fJ`) | `0.146` (**`-73.7%`**) | `564 fJ` (**`5.20×↓`**) | `77.2 MHz` |
| **Language** (`4.13 Mb`, 4k) | `0.00` | `1.0556 bpb` | `0.522` (`2,683 fJ`) | `0.308` (`-41.0%`) | `1,291 fJ` (`2.08×↓`) | `67.6 MHz` |
| **Language** (`4.13 Mb`, 4k) | **`0.50`** | **`1.0550 bpb`** | `0.671` (`3,932 fJ`) | `0.203` (**`-61.1%`**) | `785 fJ` (**`3.42×↓`**) | `69.0 MHz` |
| **Language** (`4.13 Mb`, 4k) | `1.50` | `1.0887 bpb` | `0.765` (`4,866 fJ`) | `0.139` (**`-73.5%`**) | `527 fJ` (**`5.09×↓`**) | `69.0 MHz` |
| **Driving** (`4.12 Mb`, 5k) | `0.00` | `51.6 cm` (`16.5 / 118.0`) | `0.645` (`3,649 fJ`) | `0.220` (`-65.8%`) | `836 fJ` (`4.36×↓`) | `74.9 MHz` |
| **Driving** (`4.12 Mb`, 5k) | **`25.0`** | **`48.2 cm` (`15.1 / 108.2`)** | `0.814` (`5,267 fJ`) | `0.113` (**`-82.5%`**) | `406 fJ` (**`8.99×↓`**) | `79.4 MHz` |
| **Driving** (`4.12 Mb`, 5k) | `60.0` | `50.3 cm` (`16.2 / 114.9`) | `0.857` (`5,727 fJ`) | `0.087` (**`-86.6%`**) | `318 fJ` (**`11.49×↓`**) | `81.7 MHz` |
| **Driving** (`4.12 Mb`, 5k) | `150.0` | `52.7 cm` (`16.8 / 120.9`) | `0.903` (`6,246 fJ`) | `0.060` (**`-90.7%`**) | `235 fJ` (**`15.50×↓`**) | `79.4 MHz` |

- **Component ablation across all three domains (`64 × 1`, `≤768 Kb` banks, `rows ≤ 512`):** Measured via `compile.py --macros` (`--max-bank-bits 786432`, uniform `rows ≤ 512` bank geometry on both 5.0V and 3.3V, BSIM3-calibrated `boards/gf180_rom.py` equations) on the matched-budget QAT pairs above, with held-out quality verified bit-exact via `golf.py`. Pure `+ sym3` applies balanced 3-bit frequency coding on `elem_bits = 3` matrix banks without `col_inv`; `+ sym3 + col_inv` (`--encode auto`) adds per-bitline inversion across all banks. Key findings:
  - `col_inv` alone (`0.0 µm²` periphery) enforces `max_col_zeros ≤ rows/2` on every bitline, lifting worst-case `ss` Fmax from `49.1-56.5 MHz` to `67.4 MHz` (5.0V) and `102.6-117.9 MHz` to `140.8 MHz` (3.3V).
  - Pure `sym3` captures most of the lossless NMOS and energy savings (`-40.1%` to `-65.1%` NMOS, `2.04-4.23×` lower 5.0V energy), but leaves worst-case `ss` Fmax capped at `49.4-66.7 MHz` because uncoded non-matrix banks (`elem_bits > 4`) and outlier bitlines retain dense columns.
  - Pairing `sym3 + col_inv` captures both gains simultaneously (`2.08-4.36×` lower 5.0V energy, `67.6-74.9 MHz` `ss` Fmax). Applying `--nmos-reg` without encoding (`raw`) degrades NMOS (`+5.4%`, `+28.4%`, `+26.3%`) and 5.0V energy (`3,178`, `3,932`, `5,267 fJ/arr-bit`, i.e., `0.92×`, `0.68×`, `0.69×`) because two's-complement `0 = 000` maximizes NMOS count; pairing `--nmos-reg` with `--encode auto` reaches `2.65-8.99×` (5.0V) and `2.78-9.60×` (3.3V) lower array energy while improving held-out quality across all three domains.
  - On full-chip Driving QAT silicon (below, active-window post-layout Verilator SAIF + OpenSTA 2.7.0), adding per-bank `--icg + clkbuf_4` further cuts total chip energy from `352.6 µJ` (5.0V) / `142.5 µJ` (3.3V) ungated to `281.1 µJ` (5.0V) / `112.3 µJ` (3.3V) (`-20.3%` / `-21.2%` system reduction). Raw bank-level JSON (including full-trained `models/` lossless ablations and Chess `384 Kb` cross-checks) is stored in `out/ablation_sweep/ablation.json`.

| Domain (Held-out Quality) | Ablation Step | `p0` (`ΔNMOS`) | 5.0V `E_arr` (Ratio) | 3.3V `E_arr` (Ratio) | Worst `ss` Fmax (5.0V / 3.3V) |
| --- | --- | ---: | ---: | ---: | ---: |
| **Chess** (`4.10 Mb`, 8k; `28.95%` / `3.603 bpm`) | Raw (`encode='none'`, `λ=0`) | `0.556` (`0.0%`) | `2,930.9 fJ` (`1.00×`) | `990.3 fJ` (`1.00×`) | `56.5 / 117.9 MHz` |
| **Chess** (`4.10 Mb`, 8k; lossless) | `+ col_inv` only (`encode='col'`) | `0.431` (`-22.5%`) | `2,036.5 fJ` (`1.44×↓`) | `675.3 fJ` (`1.47×↓`) | `67.4 / 140.8 MHz` |
| **Chess** (`4.10 Mb`, 8k; lossless) | `+ sym3` only (no `col_inv`) | `0.315` (`-43.3%`) | `1,323.3 fJ` (`2.21×↓`) | `430.2 fJ` (`2.30×↓`) | `66.7 / 138.6 MHz` |
| **Chess** (`4.10 Mb`, 8k; lossless) | `+ sym3 + col_inv` (`auto`) | `0.313` (`-43.7%`) | `1,311.1 fJ` (`2.23×↓`) | `425.9 fJ` (`2.33×↓`) | `70.5 / 147.3 MHz` |
| **Chess** (`29.62%` / `3.596 bpm`) | `+ QAT (λ=0.75) + auto` | **`0.273`** (**`-50.9%`**) | **`1,105.2 fJ`** (**`2.65×↓`**) | **`356.8 fJ`** (**`2.78×↓`**) | **`73.3 / 153.2 MHz`** |
| **Language** (`4.13 Mb`, 4k; `1.0556 bpb`) | Raw (`encode='none'`, `λ=0`) | `0.522` (`0.0%`) | `2,683.3 fJ` (`1.00×`) | `902.2 fJ` (`1.00×`) | `55.1 / 116.8 MHz` |
| **Language** (`4.13 Mb`, 4k; lossless) | `+ col_inv` only (`encode='col'`) | `0.463` (`-11.4%`) | `2,248.7 fJ` (`1.19×↓`) | `749.3 fJ` (`1.20×↓`) | `67.4 / 140.8 MHz` |
| **Language** (`4.13 Mb`, 4k; lossless) | `+ sym3` only (no `col_inv`) | `0.313` (`-40.1%`) | `1,318.7 fJ` (`2.04×↓`) | `428.8 fJ` (`2.10×↓`) | `55.1 / 116.8 MHz` |
| **Language** (`4.13 Mb`, 4k; lossless) | `+ sym3 + col_inv` (`auto`) | `0.308` (`-41.0%`) | `1,291.5 fJ` (`2.08×↓`) | `419.2 fJ` (`2.15×↓`) | `67.6 / 141.4 MHz` |
| **Language** (`1.0550 bpb`) | `+ QAT (λ=0.50) + auto` | **`0.203`** (**`-61.1%`**) | **`785.3 fJ`** (**`3.42×↓`**) | **`251.6 fJ`** (**`3.59×↓`**) | **`69.0 / 147.6 MHz`** |
| **Driving** (`4.12 Mb`, 5k; `51.6 cm`) | Raw (`encode='none'`, `λ=0`) | `0.645` (`0.0%`) | `3,649.4 fJ` (`1.00×`) | `1,247.8 fJ` (`1.00×`) | `49.1 / 102.6 MHz` |
| **Driving** (`4.12 Mb`, 5k; lossless) | `+ col_inv` only (`encode='col'`) | `0.351` (`-45.6%`) | `1,524.4 fJ` (`2.39×↓`) | `499.4 fJ` (`2.50×↓`) | `67.4 / 140.8 MHz` |
| **Driving** (`4.12 Mb`, 5k; lossless) | `+ sym3` only (no `col_inv`) | `0.225` (`-65.1%`) | `862.8 fJ` (`4.23×↓`) | `277.0 fJ` (`4.50×↓`) | `49.4 / 105.9 MHz` |
| **Driving** (`4.12 Mb`, 5k; lossless) | `+ sym3 + col_inv` (`auto`) | `0.220` (`-65.8%`) | `836.4 fJ` (`4.36×↓`) | `267.7 fJ` (`4.66×↓`) | `74.9 / 156.2 MHz` |
| **Driving** (`48.2 cm`, `driving-gf180-qat`) | `+ QAT (λ=25.0) + auto` | **`0.113`** (**`-82.5%`**) | **`405.7 fJ`** (**`8.99×↓`**) | **`130.0 fJ`** (**`9.60×↓`**) | **`79.4 / 160.9 MHz`** |

- **`ngspice` 42 BSIM3 bitline-length sensitivity (`R ∈ {128, 256, 512, 1024}` rows):** Direct transient simulations on official `gf180mcuD` BSIM3 models (`design.ngspice` + `sm141064.ngspice`, 4-section distributed Metal2 RC from `gf180mcu_fd_sc_mcu7t5v0__nom.tlef`, verified within `<0.1%` of 8-section RC at `R = 1024`, `N_PRE = 4` stacked PMOS fingers, `15 fF` sense load, `120 ns` full-rail settled cycle so every bitline discharges to `<0.1% VDD` before precharge; raw JSON in `out/ablation_sweep/bsim3_bl_sweep.json`).
  - **Superlinear scaling across length:** Dropping occupancy `15×` (`p0 = 0.9375 → 0.0625`) cuts expected `tt` bitline energy `E_bl·p0` by `34.5×`, `40.0×`, `44.1×`, and `46.7×` at `R = 128, 256, 512, 1024` (5.0V) and `33.7×`, `39.7×`, `44.4×`, and `47.5×` (3.3V), because the fixed `15 fF` sense and precharge-drain capacitance shrinks relative to bitline diffusion capacitance at larger `R`. At `R = 512`, `N = 256, 133, 76, 32` match the 512-row baseline above within `≤1.3%`; at dense `N = 480`, full-rail discharge yields conservative `ss t_pre90 = 11.09 ns` (5.0V) / `4.67 ns` (3.3V) vs. `9.03 / 4.25 ns` under a shorter `20-25 ns` cycle where `N = 480` does not reach `0 V`.
  - **Honest `R = 1024` `N_PRE = 4` precharge knee (`ss` 125°C):** On 5.0V thick-oxide (`1.61 mm` bitline), `N_PRE = 4` hits a clear precharge limit on dense arrays: `p0 = 0.9375` (`N = 960`) requires `t_pre90 = 21.60 ns` (`t_acc = 13.49 ns`, `22.6 MHz` 2-phase Fmax) and fails direct transient precharge closure at both 30 MHz (`90.0% VDD` precharge, `35.6% VDD` residual evaluate) and 50 MHz (`71.0% VDD` precharge). At `p0 = 0.50` (`t_pre90 = 14.20 ns`, `34.0 MHz`), `N_PRE = 4` closes 30 MHz (`96.8% VDD`) but still fails 50 MHz (`87.9% VDD`). Only encoded/QAT occupancies (`p0 ≤ 0.25`, `t_pre90 = 9.93 → 6.73 ns`, `47.9-69.2 MHz`) restore clean `30-50 MHz` precharge closure at `R = 1024` 5.0V with `N_PRE = 4`, quantifying why [boards/gf180_chip.py](boards/gf180_chip.py) caps general 5.0V banks at `rows ≤ 512`. On 3.3V thin-oxide (`0.86 mm` bitline at `R = 1024`), `N_PRE = 4` closes precharge across all densities (`t_pre90 = 9.08 → 2.81 ns`, `52.2-128.2 MHz`).

| Rows `R` | `p0` (`N_NMOS`) | 5.0V `E_bl·p0` (`tt`) | 5.0V `ss` `t_acc` / `t_pre90` | 5.0V `ss` Fmax | 3.3V `E_bl·p0` (`tt`) | 3.3V `ss` `t_acc` / `t_pre90` | 3.3V `ss` Fmax |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `128` | `0.9375` (`120`) | `2,328.0 fJ` | `2.08 / 3.24 ns` | `133.8 MHz` | `840.9 fJ` | `1.18 / 1.40 ns` | `186.5 MHz` |
| `128` | `0.5000` (`64`) | `891.0 fJ` | `1.51 / 2.31 ns` | `166.2 MHz` | `324.1 fJ` | `0.87 / 1.01 ns` | `211.2 MHz` |
| `128` | `0.2500` (`32`) | `345.3 fJ` | `1.18 / 1.78 ns` | `186.5 MHz` | `126.5 fJ` | `0.69 / 0.79 ns` | `228.5 MHz` |
| `128` | `0.1250` (`16`) | `147.6 fJ` | `1.02 / 1.52 ns` | `198.6 MHz` | `54.3 fJ` | `0.60 / 0.68 ns` | `238.3 MHz` |
| `128` | `0.0625` (`8`) | `67.5 fJ` | `0.94 / 1.39 ns` | `205.3 MHz` | `24.9 fJ` | `0.55 / 0.63 ns` | `243.5 MHz` |
| `256` | `0.9375` (`240`) | `4,209.3 fJ` | `3.72 / 5.85 ns` | `78.8 MHz` | `1,499.5 fJ` | `2.07 / 2.49 ns` | `140.0 MHz` |
| `256` | `0.5000` (`128`) | `1,543.8 fJ` | `2.57 / 4.00 ns` | `111.2 MHz` | `551.1 fJ` | `1.44 / 1.71 ns` | `169.8 MHz` |
| `256` | `0.2500` (`64`) | `571.6 fJ` | `1.92 / 2.94 ns` | `145.4 MHz` | `204.5 fJ` | `1.09 / 1.27 ns` | `193.3 MHz` |
| `256` | `0.1250` (`32`) | `235.7 fJ` | `1.59 / 2.41 ns` | `161.6 MHz` | `84.5 fJ` | `0.91 / 1.05 ns` | `207.6 MHz` |
| `256` | `0.0625` (`16`) | `105.3 fJ` | `1.43 / 2.15 ns` | `170.7 MHz` | `37.8 fJ` | `0.82 / 0.93 ns` | `215.7 MHz` |
| `512` | `0.9375` (`480`) | `7,971.9 fJ` | `6.99 / 11.09 ns` | `43.1 MHz` | `2,816.4 fJ` | `3.85 / 4.67 ns` | `93.5 MHz` |
| `512` | `0.5000` (`256`) | `2,849.4 fJ` | `4.70 / 7.38 ns` | `63.5 MHz` | `1,005.0 fJ` | `2.60 / 3.11 ns` | `122.0 MHz` |
| `512` | `0.2500` (`128`) | `1,024.0 fJ` | `3.39 / 5.26 ns` | `86.8 MHz` | `360.5 fJ` | `1.88 / 2.22 ns` | `147.8 MHz` |
| `512` | `0.1250` (`64`) | `411.8 fJ` | `2.74 / 4.20 ns` | `106.5 MHz` | `144.7 fJ` | `1.53 / 1.78 ns` | `165.2 MHz` |
| `512` | `0.0625` (`32`) | `180.9 fJ` | `2.41 / 3.67 ns` | `120.0 MHz` | `63.5 fJ` | `1.35 / 1.55 ns` | `175.6 MHz` |
| `1024` | `0.9375` (`960`) | `15,496.8 fJ` | `13.49 / 21.60 ns` | `22.6 MHz` | `5,450.0 fJ` | `7.39 / 9.08 ns` | `52.2 MHz` |
| `1024` | `0.5000` (`512`) | `5,460.5 fJ` | `8.93 / 14.20 ns` | `34.0 MHz` | `1,912.6 fJ` | `4.90 / 5.94 ns` | `77.6 MHz` |
| `1024` | `0.2500` (`256`) | `1,928.9 fJ` | `6.33 / 9.93 ns` | `47.9 MHz` | `672.3 fJ` | `3.47 / 4.15 ns` | `100.6 MHz` |
| `1024` | `0.1250` (`128`) | `764.1 fJ` | `5.02 / 7.80 ns` | `60.3 MHz` | `265.1 fJ` | `2.76 / 3.25 ns` | `117.5 MHz` |
| `1024` | `0.0625` (`64`) | `332.0 fJ` | `4.37 / 6.73 ns` | `69.2 MHz` | `114.8 fJ` | `2.40 / 2.81 ns` | `128.2 MHz` |

- **Physical DRC coupling & zero-area antenna closure:** Extreme transistor deletion (`>78%` NMOS deleted) leaves sparse wordlines with `≤12` NMOS gates, exposing `ANT.1` (Poly2-to-gate plasma antenna ratio `>200`) on continuous Poly2 wordlines. Segmenting Poly2 + trimming Metal3 straps per `tap_every`-column block (omitting Poly2/contacts on all-1 blocks) guarantees `ANT.1 = 0` down to 1 NMOS/row at `0 µm²` area cost, while explicit `gf180mcu_fd_sc_mcu7t5v0__antenna` diodes on `dec_lo[0..15]` eliminate all `ANT.16_ii_ANT.3` flags. Verified on a hardened `768 Kb` `sym3`-encoded bank (`rom_mat_b0`, `-78.3%` NMOS, `1.416 mm²` baseline die -> `1.476 mm²` upgraded 24-segment `PRE_B` zero-DRV die in [boards/gf180_rom.py](boards/gf180_rom.py)): **0 non-density KLayout DRC + 0 Antenna (`ANT.1 = 0`, `ANT.16_ii_ANT.3 = 0`)**, **0 slew/cap/fanout/setup/hold violations across all 9 PVT+RC corners** on the upgraded zero-DRV bank (closing `3,508` slew / `518` cap / `177` fanout / `33` hold violations present in the initial `1.416 mm²` baseline macro), **100% LVS match**, and **4,096/4,096 bit-exact post-PnR Verilator gate-level simulation**.
- **Open-PDK Logic-ROM vs. 1T Mask-ROM vs. Foundry SRAM crossover (`gf180mcuD`, 70% stdcell util):** Yosys/ABC synthesized combinational logic ROMs beat 1T-5V mask-ROMs up to `16 Kb`, crossing over at **`~48–64 Kb`** on dense weights (`chess`), while ABC compresses structured sparse weights (`driving W0`) **`5.3×`** better—shifting the crossover up to **`~256–512 Kb`**:

| Capacity | Foundry SRAM (`512×8`) | Logic-ROM (`chess` dense) | Logic-ROM (`driving` sparse) | 1T Mask-ROM (5.0V w/ periph) | 1T Mask-ROM (3.3V w/ periph) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1 Kb` (`1,008 b`) | `0.603 mm²` | **`0.0086 mm²`** | **`0.0017 mm²`** | `0.0116–0.0189 mm²` | `0.0106–0.0179 mm²` |
| `4 Kb` (`4,080 b`) | `0.697 mm²` | **`0.0208 mm²`** | **`0.0040 mm²`** | `0.0270–0.0272 mm²` | `0.0234–0.0237 mm²` |
| `16 Kb` (`16,320 b`) | `2.787 mm²` | **`0.0681 mm²`** | **`0.0115 mm²`** | `0.0864–0.0885 mm²` | `0.0735–0.0756 mm²` |
| `64 Kb` (`65,472 b`) | `5.026 mm²` | `0.1854 mm²` (`1.10×`) | **`0.0348 mm²`** (`0.21×`) | **`0.1690 mm²`** | **`0.1192 mm²`** |
| `256 Kb` (`262 Kb`) | `15.08 mm²` | *(OOM/timeout)* | *(OOM/timeout)* | **`0.462 mm²`** | **`0.268 mm²`** |
| `1,024 Kb` (`1 Mb`) | `55.28 mm²` | — | — | **`1.951 mm²`** | **`1.082 mm²`** |
| `4,096 Kb` (`4 Mb`) | `216.10 mm²` | — | — | **`7.153 mm²` (`30.2×↓`)** | **`3.967 mm²` (`54.5×↓`)** |

- **All three `GF180` domains fit `wafer.space` 1×1 (`12.92 mm²`, 5.0V, `64 × 1`, `768 Kb` ROM banks, `--encode auto`):** Byte-bucketed `--macros` bank packing, width-preserving slot coloring, fused `V=1` Gumbel-sampling `argmax` (cutting 7 SRAMs / `1.03 mm²` on `mingru6-gf180`), and 2D MaxRects floorplanning fit Language, Chess, and Driving cleanly inside one `12.92 mm²` `wafer.space` 1×1 die with `2.14–4.14 mm²` open stdcell core:

| Model (`64 × 1`, `5.0V`, `≤768 Kb` banks) | ROM / SRAM Macros | Raw → Enc NMOS (`%` saved) | BSIM3 `E_arr` (`tt`) / `ss` Fmax | Hardened Macros / Open Core (`12.92 mm²`) |
| --- | :---: | ---: | ---: | ---: |
| `chess-gf180` (lossless `--encode auto`) | `8` ROM + `7` SRAM | `2,129k → 1,847k` (`-13.2%`) | `2,114 fJ/ab` · `67.4 MHz` | `8.785 mm²` / **`4.135 mm²` open** |
| `driving-gf180-v4` (lossless `--encode auto`) | `9` ROM + `12` SRAM | `2,738k → 1,013k` (`-63.0%`) | `899 fJ/ab` · `74.9 MHz` | `10.466 mm²` / **`2.454 mm²` open** |
| `driving-gf180-qat` (`48.2 cm`, `--nmos-reg 25`) | `9` ROM + `12` SRAM | `3,532k → 490k` (**`-86.1%`**) | **`406 fJ/ab`** · **`79.4 MHz`** | `10.466 mm²` / **`2.454 mm²` open** |
| `mingru6-gf180` (lossless `--encode auto`) | `10` ROM + `13` SRAM | `2,240k → 1,874k` (`-16.4%`) | `2,072 fJ/ab` · `67.4 MHz` | `10.782 mm²` / **`2.138 mm²` open** |

### Full-Chip `wafer.space` 1×1 GF180MCU Layout (`chess-gf180`, 180 nm 5.0V)

![Permacast chess-gf180 GF180MCU 12.92 mm² die shot](boards/chess-gf180-die.png)

- **Full-chip hierarchical GDSII (`boards/gf180_chip.py` + LibreLane 3.0.17 `gf180mcuD`):** Assembled `chess-gf180` (`64 × 1`, `compile.py --macros` with fused `V=1` store-engine `argmax` eliminating the `34.0 Kb` logit RAM) into **8 custom 5.0V `--encode auto --icg` 1T NOR mask-ROM macros** (`4,174,272` bits across 5 × 768 Kb `rom_mat_b0..b4`, `rom_mat_b5`, `rom_ep_add`, `rom_ep_mul`, with foundry `icgtp_4` per-bank clock gating and glitch-free active-only `PRE_B = !(clk || cen_q)` gating) + **7 official foundry `gf180mcu_fd_ip_sram` macros** (`7× sram256x8m8wm1`, `14.0 Kbit`, with `WEN[7:0]` 4-way sub-word packing on the `780 × 2`-bit board buffer) + **64-lane MAC compute core + 115200-baud UART (`DIVIDE = 261`)** inside the exact `wafer.space` 1×1 usable core (`3,040 × 4,250 µm = 12.920 mm²`).
- **Physical layout & routing:** Hardened all 8 ROM banks (`Metal1–Metal4`, `Metal5` open overhead, GDS-exact `OBS Metal4` leaving `~96%` of `Metal4` vertical tracks open over the arrays plus bloated `1.0 µm` perimeter `Metal1–Metal3` obstructions sealing bank edges) and placed + routed `gf180_wafer_top` (`102,785` stdcells + `15` macros, `195,962` total instances including fill/tap/endcap, `12.920 mm²` die: `8.834 mm²` hardened macros + `1.115 mm²` top-level stdcell core @ **`28.4%` stdcell util**, `78.0%` total; `4.057 m` total wirelength; **`0` TrDRC, `0` OpenROAD antenna, `0` PDN violations, `1.82 mV` worst / `0.024 mV` average IR drop**).
- **Post-layout RC-extracted multi-corner STA (all 9 PVT + RC corners):**
  - **Hold (register-to-register):** **0 violations across all 9 corners** (`+0.588 ns` worst-case `max_ff_n40C_5v50`, `+0.616 ns` `min_ff_n40C_5v50`, `+1.084 ns` `nom_tt_025C_5v00`, `+2.117 ns` `max_ss_125C_4v50`).
  - **Setup Fmax (`24,885` ticks/move):** **`37.2 MHz`** `nom_tt_025C_5v00` (`+6.436 ns` @ 30 MHz, `0` violations, **`1,495 moves/s`** at Fmax / `1,206 moves/s` at 30 MHz), **`56.4 MHz`** `nom_ff_n40C_5v50`, **`21.2 MHz`** `nom_ss_125C_4v50`, and **`19.6 MHz`** `max_ss_125C_4v50` (`788–852 moves/s` even at worst-case 125°C / 4.5V slow silicon).
- **Verification (DRC, LVS, & Post-Layout Gate-Level UART Simulation):**
  - **Official KLayout deep-mode DRC (`gf180mcu.drc`, `run_mode=deep`, `decks=all,-density`, `variant=D`, 673.9 MB GDSII):** **0 non-density DRC errors** (0 FEOL, 0 Metal1–5 width/spacing, 0 Via1–5, 0 offgrid, 0 connectivity/latchup, and 0 `ANT.1` / `ANT.16` antenna errors). Only pre-fill chip density rules (`DCF.1a` / `M1.4..M5.4` / `MT.3`) remain for shuttle dummy comp/metal fill.
  - **LVS:** Every 1T NOR ROM array passed **100% transistor-for-transistor KLayout LVS (`gf180mcu.lvs`)**; foundry SRAMs are foundry-verified; top-level has **0 disconnected pins / 0 PDN shorts or opens**.
  - **Post-layout gate-level simulation:** The complete post-layout gate-level netlist (`gf180_wafer_top.nl.v` + all 8 hardened bank `.nl.v` + 7 foundry SRAMs + `gf180mcu_fd_sc_mcu7t5v0.v`) simulated with Verilator (`--x-initial unique`) over real 115200-baud 8N1 UART (`DIVIDE = 261`) matched **[ref.py](ref.py) 100% bit-for-bit on 3/3 held-out Lichess chess positions** (`a4c3`, `f3d1`, `b4a3`).
- **Active-window SAIF 5.0V & 3.3V power and energy (`nom_tt_025C_5v00` @ 30 MHz, `24,885` ticks/move, `0.829 ms`):** Combining post-PnR Verilator SAIF OpenSTA (`188.11 mW` compute core + UART + CTS → `155.88 µJ/move`), SAIF per-bank RCX periphery power (`33.74 µJ/move`), exact per-move BSIM3 ROM reads (`71.92 µJ/move` @ 5.0V / `23.90 µJ/move` @ 3.3V), and official PDK Liberty SRAM access energies (`32.37 µJ/move` @ 5.0V / `13.00 µJ/move` @ 3.3V) yields **`354.7 mW`** total (`2.7 W/cm²`, zero heatsink), **`293.9 µJ/move`** @ 5.0V (**`3,402 moves/J`**), and **`113.7 µJ/move`** @ 3.3V on lossless Chess (`247.4 µJ/move` @ 5.0V / `97.3 µJ/move` @ 3.3V with converged QAT):
  - At 5.0V lossless, beats **1-core Intel i7-12700KF (`382.0 µJ/move`) by `1.30×`** (`1.54×` converged QAT) and **1-stream RTX 3090 (`4,332 µJ/move`) by `14.7×`** (`17.5×` QAT) on an open 180 nm node with zero external memory.
  - *Honest limitation:* At 5.0V lossless it trails **1,024-stream batched 8 nm RTX 3090 Tensor Cores (`52.6 µJ/move`) by `5.59×`** (narrowing to **`2.16×`** lossless / **`1.85×`** QAT at 3.3V), reflecting the `(5.0/1.0)² = 25×` `CV²` supply voltage penalty relative to modern 1V silicon.
- **Transparent `wafer.space` 1×1 shuttle budget & pre-tapeout checklist:**
  - **Shuttle slot:** `wafer.space` GF180MCU 1×1 (`3.932 × 5.122 mm` full die, 72-pad / 56-I/O default padframe, `12.92 mm²` usable core): **`$7,000` early-bird / `$7,500` standard** for **1,000 bare dies** (`$7.00–$7.50 / die`). Optional QFN-64 packaging + bring-up breakout PCB adds ~$1,500–$3,000 for a small batch.
  - **Remaining steps before GDS freeze:** (1) drop any chosen core into the official `wafer.space` 72-pad ring (`gf180mcu_fd_io`), (2) run shuttle dummy comp/metal fill and final reticle-level KLayout DRC + hierarchical LVS signoff.

| Metric | `chess-gf180` (`wafer.space` 1×1, 5.0V, `--encode auto --icg`) | vs. 1-core i7-12700KF | vs. 1-stream RTX 3090 | vs. 1,024-stream RTX 3090 |
| --- | --- | --- | --- | --- |
| **Die / Macro / StdCell Area** | `12.92 mm²` (`8.83` macro + `1.12` stdcell, `28.4%` util) | - | - | - |
| **Weights / Activation Memory** | `4.17 Mbit` 1T NOR ROM (8 banks) + `14.0 Kbit` SRAM (`7× 256×8`) | zero external RAM/flash | zero external RAM/flash | zero external RAM/flash |
| **Fmax (`nom_tt` / `nom_ss` / `nom_ff`)** | **`37.2` / `21.2` / `56.4 MHz`** (`0` r2r hold viols, all 9 corners) | - | - | - |
| **Throughput @ 30 MHz (`nom_tt`)** | **`1,206 moves/s`** (`0.83 ms/move`; `1,495 moves/s` @ Fmax) | `0.013×` (`91,051`) | `0.030×` (`40,452`) | `0.00018×` (`6.66M`) |
| **SAIF Power / Energy per Move (5.0V / 3.3V)** | **`354.7 mW` · `293.9 µJ` @ 5V (`113.7 µJ` @ 3.3V; QAT `247.4 / 97.3 µJ`)** | **`1.30×` lossless / `1.54×` QAT** @ 5V (`3.36× / 3.92×` @ 3.3V) | **`14.7×` / `17.5×` better** @ 5V (`38.1× / 44.5×` @ 3.3V) | `0.18×` @ 5V (`0.46× / 0.54×` @ 3.3V) |
| **Verification** | **`0` KLayout deep DRC (`decks=all,-density`) · 1T ROM LVS · 3/3 UART GL-sim ✅** | bit-exact vs. `ref.py` | bit-exact vs. `ref.py` | bit-exact vs. `ref.py` |

### Segmented-Poly2 `--encode auto --icg` & Transistor-Deletion QAT Full-Chip Layouts (`wafer.space` 1×1, `12.92 mm²`)

![Permacast driving-gf180-qat Transistor-Deletion 12.92 mm² die shot](boards/driving-gf180-qat-die.png)

![Permacast mingru6-gf180 Language 12.92 mm² die shot](boards/stories-gf180-die.png)

- **Visual Transistor Deletion in physical silicon:** On [boards/driving-gf180-qat-die.png](boards/driving-gf180-qat-die.png) (`driving-gf180-qat`, `48.2 cm` MAE, `-86.1%` NMOS vs. raw), the bright green bands inside `rom_mat_b1` (top right) and `rom_mat_b3` (second row right) are physical array regions where `--nmos-reg 25.0` + `--encode auto` + segmented Poly2 omitted `85–91%` of NMOS pull-downs and Poly2 segments, shrinking the full-chip `12.92 mm²` GDSII from **`673.9 MB`** (Chess) and **`678.0 MB`** (Language) down to **`333.0 MB`** (Driving QAT).
- **Active-window SAIF 5.0V & 3.3V energy breakdown (30 MHz `nom_tt_025C_5v00`, zero double-counting):** Combining post-PnR Verilator SAIF OpenSTA core+CTS power, SAIF per-bank RC-extracted periphery OpenSTA power across all hardened banks, exact 1-step Verilator RTL read counters × per-bank BSIM3 array energy (`5.0V` and exact per-bank `3.3V` thin-oxide BSIM3, `3.01–3.10×↓`), and official PDK Liberty SRAM access energies:
  - **Transistor-Deletion QAT collapses Driving's 4.34 Mbit ROM array energy `-87.1%`**, from `130.2 µJ` (unencoded `λ=0` raw) down to **`16.8 µJ/frame`** (`6.0%` of full-chip `281.1 µJ` energy, smaller than its 12 activation SRAMs at `50.7 µJ`) and **`5.4 µJ/frame`** at 3.3V thin-oxide.
  - **Active-window SAIF OpenSTA power & per-bank ICG closure (`--icg`) across all three domains:** Full-chip energies below use active-compute-window Verilator post-layout SAIF traces (`VerilatedSaifC`, `missed_saif_nets = 0`, 100% bit-exact) evaluated in OpenSTA 2.7.0 with official 5.0V (`tt_025C_5v00`) and 3.3V (`tt_025C_3v30`) PDK Liberty libraries plus exact per-bank BSIM3 ROM bitline energies (replacing earlier vectorless OpenSTA defaults, which underestimated top-level combinational MAC switching by `1.87-18.34×`). Once ROM bitlines drop to `6.0%` of chip energy (`16.8 µJ` on Driving QAT), ungated bank clock trees dominate (`BankPeriph 105.7 µJ` = `30.0%` of ungated Driving QAT total). Adding two foundry ICG cells (`gf180mcu_fd_sc_mcu7t5v0__icgtp_4` on `clk_addr` and `clk_q`) plus `clkbuf_4` CTS cuts Driving bank periphery energy `3.09×` (`105.7 → 34.2 µJ` at 5.0V, `43.9 → 13.7 µJ` at 3.3V), cutting full-chip step energy `20.3%` (`352.6 → 281.1 µJ` at 5.0V; `142.5 → 112.3 µJ` at 3.3V). Sparse QAT weights also cut top-level combinational MAC power `12.8-29.7%` without zero-skipping logic (`63.94 → 44.96 mW` on Driving, `77.75 → 67.81 mW` on Chess, `70.07 → 61.04 mW` on Language). Across all three QAT domains, 180 nm 5.0V chips beat a 1-core Intel i7-12700KF (`1.29-1.54×`) and 1-stream RTX 3090 (`15.1-18.2×`), while 3.3V reaches `97.3-142.3 µJ/step` (`3.29-3.92×` vs. 1-core CPU, `1.69-2.07×` behind batched `B=1,024` 8 nm GPU).
  - **Full-chip signoff, 3-level hierarchical LVS & standalone zero-DRV bank upgrade:** All three hardened `12.92 mm²` dies (built with the baseline bank macro) pass **0 deep-mode KLayout DRC errors (`gf180mcu.drc`, `run_mode=deep`, `decks=all,-density`)**, **0 top-level register-to-register hold violations across all 9 PVT+RC corners (`+0.523` to `+0.602 ns` at `max_ff_n40C_5v50`)**, **`30.1-37.2 MHz` `nom_tt` Fmax** (`16.8-21.2 MHz` `nom_ss`, `<0.01%` energy/step delta vs. 30 MHz), and **100% bit-exact 115200-baud UART Verilator GL-sim** (`3/3` Chess, `2/2` Driving QAT, `9/9` Language). Driving QAT additionally passed **3-level hierarchical Magic 8.3.623 + Netgen 1.5.316 LVS** with `0` device, net, or property mismatches (Level 1 flat GDSII `rom_mat_b0_array`: `109,092` merged / `113,700` raw MOSFETs; Level 2 DEF+LEF `rom_mat_b0`: `3,816` devices; Level 3 DEF+LEF `gf180_wafer_top`: `47,787` devices across all 9 ROMs and 12 SRAMs). Separately, [boards/gf180_rom.py](boards/gf180_rom.py) has been upgraded to split `PRE_B` into 24 balanced top-edge segments (`nor2_4 → 4×clkbuf_8 → 24×clkbuf_12`), fanout-bounded `nand2_2+inv_8` WL drivers, 5×3 Liberty LUTs, and integrated sparse-row N+ antenna diodes, closing all 9-corner standalone bank electrical DRVs on `rom_mat_b0` (`3,508 → 0` slew, `518 → 0` cap, `177 → 0` fanout, `33 → 0` hold, `0` deep DRC, `4,096/4,096` GL-sim, `+0.005%` power, `+4.22%` bank die area).

| Full-Chip `wafer.space` 1×1 Build (`12.92 mm²`, `768 Kb` banks) | GDSII / Macros / StdCell (Util) | 9-Corner RCX Fmax (`nom_tt` / `nom_ss`, Top r2r Hold) | Active-Window SAIF 5.0V (`Top` + `Periph` + `ROM` + `SRAM`) | **5.0V SAIF Total** (vs. CPU / 1-GPU) | **3.3V SAIF Total** (vs. CPU / 1k-GPU) | Signoff (Deep DRC / LVS / UART GL-Sim) |
| --- | --- | --- | --- | --- | --- | --- |
| **Chess lossless + `--icg`** (`chess-gf180`, `8` ROM + `7` SRAM) | `673.9 MB` · `8.83` + `1.11 mm²` (`28.4%`) | **`37.2`** / `21.2 MHz` (**`0` hold**, `+0.588 ns`) | `155.9` + `33.7` + `71.9` + `32.4 µJ` | **`293.9 µJ`** (`1.30×` / `14.7×`) | **`113.7 µJ`** (`3.36×` / `2.16×` behind) | **`0` deep DRC** · **3/3 bit-exact** |
| **Chess converged QAT + `--icg`** (`34.48%`, `-51.2%` NMOS, SAIF on hardened die) | *(same hardened die)* | *(same)* | `146.9` + `33.6` + `34.5` + `32.4 µJ` | **`247.4 µJ`** (**`1.54×`** / **`17.5×`**) | **`97.3 µJ`** (**`3.92×`** / **`1.85×`** behind) | **SAIF bit-exact (`Comb -12.8%`)** |
| **Driving QAT ungated** (`driving-gf180-qat`, `9` ROM + `12` SRAM) | `333.0 MB` · `10.49` + `1.12 mm²` (`49.3%`) | *(ungated clock baseline)* | `179.5` + `105.7` + **`16.8`** + `50.7 µJ` | **`352.6 µJ`** (`1.19×` / `12.1×`) | **`142.5 µJ`** (`2.95×` / `2.63×` behind) | **SAIF bit-exact** |
| **Driving QAT + `--icg`** (`driving-gf180-qat`, `-82.5%` vs. `λ=0` raw, `9` ROM + `12` SRAM) | **`333.0 MB`** · `10.49` + `1.12 mm²` (`49.3%`) | **`34.6`** / `19.5 MHz` (**`0` hold**, `+0.602 ns`) | `179.5` + `34.2` + **`16.8`** + `50.7 µJ` | **`281.1 µJ`** (**`1.50×`** / **`15.1×`**) | **`112.3 µJ`** (**`3.74×`** / **`2.07×`** behind) | **`0` deep DRC** · **3-lvl LVS PASS** · **2/2 exact** |
| **Language lossless + `--icg`** (`mingru6-gf180`, `10` ROM + `13` SRAM) | `678.0 MB` · `10.83` + `1.03 mm²` (`53.3%`) | **`30.1`** / `16.8 MHz` (**`0` hold**, `+0.523 ns`) | `221.9` + `47.0` + `84.2` + `57.8 µJ` | **`410.9 µJ`** (`1.14×` / `16.0×`) | **`159.9 µJ`** (`2.92×` / `1.90×` behind) | **`0` deep DRC** · **9/9 bit-exact** |
| **Language converged QAT + `--icg`** (`0.877 bpb`, `-51.2%` NMOS, SAIF on hardened die) | *(same hardened die)* | *(same)* | `210.7` + `44.6` + `48.4` + `57.8 µJ` | **`361.5 µJ`** (**`1.29×`** / **`18.2×`**) | **`142.3 µJ`** (**`3.29×`** / **`1.69×`** behind) | **SAIF bit-exact (`Comb -12.9%`)** |

## Energy Baselines (Watts & Joules/step)

Reproducible via `python bench.py --energy --seconds 3.0 models/*.pc`:

- **GPU (measured, NVML):** NVIDIA GeForce RTX 3090 board energy read directly from the hardware cumulative millijoule accumulator (`nvmlDeviceGetTotalEnergyConsumption` via `ctypes` on `libnvidia-ml.so.1`, zero external packages) over an uninterrupted 3.0 s window (`gpu.py` compiled CUDA backend, after 0.5 s steady-state warmup, bit-exact verified against [ref.py](ref.py)). True P8 idle is ~23.4 W.
- **CPU (measured, Intel RAPL):** 12th Gen Intel Core i7-12700KF package energy read directly from `/sys/class/powercap/intel-rapl:0/energy_uj` (package idle: `7.3 W`, core idle: `5.5 W`, wrap-around handled) while running 1-core `cpu.c` bit-exact against [ref.py](ref.py) (`sudo .venv/bin/python3 bench.py --energy`). Package Watts (`28.5–38.4 W`) are divided by measured `cpu.c` compute steps/s (`J/step = pkg_W / steps_per_s`).
- **FPGA (awaiting physical XC7K480T):** Wall/rail Watts and Joules/step will be measured and added here once the `YZCA-00338` board arrives.

| Task | Model | CPU 1-core W | CPU J/step (s/J) | GPU 1-stream W | GPU 1-stream s/s | GPU 1-stream J/step (s/J) | GPU 1,024 W | GPU 1,024 s/s | GPU 1,024 J/step (s/J) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Language | `tiny-16k-v4` | 30.2 W | 29.3 µJ (34,152) | 152.8 W | 149,408 | 1.02 mJ (978) | 185.7 W | 8,378,051 | 22.2 µJ (45,119) |
| Language | `tiny-16k-v3` | 28.5 W | 25.7 µJ (38,939) | 151.1 W | 185,352 | 815.0 µJ (1,227) | 186.7 W | 8,966,390 | 20.8 µJ (48,022) |
| Language | `levels3-units404` | 34.4 W | 152.9 µJ (6,540) | 173.5 W | 83,965 | 2.07 mJ (484) | 238.0 W | 7,122,930 | 33.4 µJ (29,933) |
| Language | `mingru6-ecp5` | 34.0 W | 194.8 µJ (5,134) | 165.5 W | 26,852 | 6.17 mJ (162) | 241.8 W | 3,889,645 | 62.2 µJ (16,088) |
| Language | `mingru6-gf180` | 36.6 W | 467.7 µJ (2,138) | 170.4 W | 25,879 | 6.58 mJ (152) | 274.5 W | 3,264,028 | 84.1 µJ (11,891) |
| Language | `mingru7-units448-k7` | 37.3 W | **2.28 mJ** (439) | 198.9 W | 17,700 | **11.24 mJ** (89) | 317.4 W | 1,595,381 | **199.0 µJ** (5,026) |
| Chess | `chess-tiny-16k` | 33.9 W | 52.4 µJ (19,091) | 154.7 W | 30,204 | 5.12 mJ (195) | 298.9 W | 13,047,868 | 22.9 µJ (43,660) |
| Chess | `chess-ecp5` | 34.4 W | 161.8 µJ (6,180) | 177.8 W | 53,144 | 3.35 mJ (299) | 320.7 W | 8,293,641 | 38.7 µJ (25,865) |
| Chess | `chess-gf180` | 34.4 W | 382.0 µJ (2,618) | 175.2 W | 40,452 | 4.33 mJ (231) | 349.9 W | 6,657,541 | 52.5 µJ (19,030) |
| Chess | `chess-k7` | 37.9 W | **2.23 mJ** (449) | 202.8 W | 26,133 | **7.76 mJ** (129) | 365.0 W | 2,593,153 | **140.8 µJ** (7,104) |
| Driving | `driving-tiny-16k-2x2` | 34.5 W | 7.4 µJ (135,774) | 153.3 W | 277,342 | 552.9 µJ (1,809) | 178.0 W | 26,630,322 | 6.7 µJ (149,640) |
| Driving | `driving-tiny-16k-v2` | 34.4 W | 7.8 µJ (128,303) | 153.3 W | 251,695 | 609.1 µJ (1,642) | 178.7 W | 26,387,829 | 6.8 µJ (147,677) |
| Driving | `driving-ecp5-v2` | 35.1 W | 156.5 µJ (6,391) | 164.7 W | 42,088 | 3.91 mJ (256) | 272.7 W | 7,885,936 | 34.6 µJ (28,922) |
| Driving | `driving-gf180-v4` | 35.8 W | 420.5 µJ (2,378) | 175.5 W | 37,618 | 4.67 mJ (214) | 321.0 W | 5,582,851 | 57.5 µJ (17,392) |
| Driving | `driving-gf180-v5` | 36.2 W | 476.6 µJ (2,098) | 165.8 W | 24,318 | 6.82 mJ (147) | 307.0 W | 3,937,349 | 78.0 µJ (12,826) |
| Driving | `driving-gf180-qat` | — | — | 162.0 W | 38,126 | 4.25 mJ (235) | 305.9 W | 5,628,747 | 54.3 µJ (18,400) |
| Driving | `driving-k7-v2` | 38.4 W | **2.29 mJ** (436) | 193.7 W | 18,196 | **10.64 mJ** (94) | 334.4 W | 1,785,204 | **187.3 µJ** (5,339) |

*(Honest takeaway: On 1-stream inference across the K7 flagships, a single AVX-VNNI core of an i7-12700KF (`37.3–38.4 W`, **`2.23–2.29 mJ/step`**) already beats the hardened 1-stream RTX 3090 (`7.76–11.24 mJ/step`) by **3.5–4.9×** on energy per step; physical XC7K480T rail Watts and J/step at 42k–49k steps/s will be measured here once the `YZCA-00338` board arrives. At 1,024 streams, however, Ampere INT8 Tensor Cores drive the same RTX 3090 down to **141–199 µJ/step** (`5,026–7,104 steps/J`), beating 1-core CPU by **11.5–15.8×** and decisively beating any 28 nm FPGA on batched energy per step. Winning batched energy requires custom silicon beyond an FPGA—and on our hardened 130 nm IHP SG13G2 logic-ROM ASICs above, post-layout OpenSTA beats 1-core CPU by **46–222×**, beats the 1,024-stream RTX 3090 by **35–97×** (`75.2 nJ` vs `6.7 µJ` on `driving-tiny-16k-2x2`, `236.2 nJ` vs `22.9 µJ` on `chess-tiny-16k`, `633.2 nJ` vs `22.2 µJ` on `tiny-16k-v4`), and beats 1-stream RTX 3090 by **1,610–21,700×**!)*
