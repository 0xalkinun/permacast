# Bench

What the compiler makes of each model, written by `python bench.py`. Every chip
and every CPU run here matches the reference exactly.

## Models

- **ROM and RAM bits** are the memory the model declares: its constants, and
  every other vector.
- **Bits per byte** are the cross-entropy of the next byte on
  stories-valid.txt, in its first 2,048 windows of 256 bytes, each begun from
  zero state. Lower is better.
- **CPU steps per second** are for `cpu.c` built with GCC 16.2.1, on one core
  of the 12th Gen Intel Core i7-12700KF, the best of three runs of 10,000
  steps.
- **GPU steps per second** are for `gpu.py` with PyTorch 2.11.0 on an NVIDIA
  GeForce RTX 3090: one stream, and 1,024 streams together.

| Model | SHA-256 | ROM, bits | RAM, bits | Bits per byte | CPU steps per second | GPU steps per second | GPU, 1,024 streams |
| --- | --- | --- | --- | --- | --- | --- | --- |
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
| mingru7-units448-k7 | 404631375f97 | 23,953,472 | 2,288,841 | 0.770 | 6,649 | 1,372 | 242,860 |

## Chips

- **Ticks per step** are counted in simulation with Verilator 5.052.
- **Clock, logic cells, flip-flops, block RAMs and multipliers** are for a
  Lattice ECP5-85F, built with Yosys 0.66 and nextpnr 0.11.1 at seed 1.

| Model | Matrix lanes | Vector lanes | Ticks per step | Clock, MHz | Steps per second | Logic cells | Flip-flops | Block RAMs | Multipliers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random-32 | 1 | 1 | 15,521 | 93.2 | 6,002 | 1,101 | 683 | 14 | 1 |
| random-32 | 32 | 4 | 800 | 85.6 | 107,021 | 5,234 | 2,856 | 19 | 4 |
| random-32 | 256 | 4 | 672 | 81.5 | 121,299 | 25,347 | 10,137 | 36 | 4 |
| stories-2 | 1 | 1 | 722,561 | 59.8 | 83 | 1,633 | 845 | 96 | 1 |
| stories-2 | 32 | 4 | 23,000 | 78.8 | 3,425 | 6,569 | 3,450 | 105 | 4 |
| stories-2 | 256 | 4 | 3,288 | 78.1 | 23,764 | 30,734 | 11,943 | 112 | 4 |
| loops2-units512 | 1 | 1 | 1,247,383 | 61.7 | 49 | 1,683 | 843 | 96 | 1 |
| loops2-units512 | 32 | 4 | 39,536 | 72.0 | 1,821 | 6,496 | 3,440 | 105 | 4 |
| loops2-units512 | 256 | 4 | 5,488 | 82.7 | 15,064 | 30,676 | 11,933 | 112 | 4 |
| levels3-units404 | 1 | 1 | 483,125 | 59.9 | 124 | 1,786 | 876 | 96 | 1 |
| levels3-units404 | 32 | 4 | 15,845 | 83.2 | 5,253 | 8,209 | 3,666 | 112 | 4 |
| levels3-units404 | 256 | 4 | 2,721 | 70.4 | 25,890 | 42,055 | 13,058 | 133 | 4 |
| levels3-loops2-units404 | 1 | 1 | 809,983 | 64.2 | 79 | 1,774 | 875 | 96 | 1 |
| levels3-loops2-units404 | 32 | 4 | 26,474 | 86.9 | 3,282 | 8,236 | 3,664 | 112 | 4 |
| levels3-loops2-units404 | 256 | 4 | 4,462 | 67.6 | 15,147 | 44,790 | 13,056 | 133 | 4 |
| levels7-units340 | 1 | 1 | 363,253 | 64.1 | 176 | 1,707 | 893 | 96 | 2 |
| levels7-units340 | 32 | 4 | 12,037 | 66.7 | 5,538 | 7,079 | 3,900 | 112 | 36 |
| levels7-units340 | 256 | 4 | 2,385 | does not fit |  |  |  |  |  |
| levels3-units600-steps40k | 1 | 1 | 952,153 | 55.7 | 58 | 2,552 | 902 | 174 | 1 |
| levels3-units600-steps40k | 32 | 4 | 30,526 | 69.2 | 2,268 | 9,449 | 3,792 | 188 | 4 |
| levels3-units600-steps40k | 256 | 4 | 5,078 | does not fit |  |  |  |  |  |
| levels3-units720-steps40k | 1 | 1 | 1,315,153 | does not fit |  |  |  |  |  |
| levels3-units720-steps40k | 32 | 4 | 42,348 | does not fit |  |  |  |  |  |
| levels3-units720-steps40k | 256 | 4 | 5,948 | does not fit |  |  |  |  |  |

## Kintex-7 XC7K480T (Synthesis, Pre-P&R)

- **Ticks per step** are bit-exact in Verilator 5.052 (`compile.py` `f136d86` with shared vector-lane multipliers).
- **LUTs, FFs, `RAMB36E1`, and `DSP48E1`** are post-synthesis counts from Yosys 0.66 (`synth_xilinx -family xc7 -top top` with `boards/k7-480t.v` and `chip.v`, out of 298,600 LUTs, 597,200 FFs, 955 `RAMB36E1`, 1,920 `DSP48E1`).
- Place-and-route Fmax and real hardware speed will be recorded here once the `YZCA-00338` board is brought up (`#6` / `#7`); to beat 1-core `cpu.c` (`6,649` steps/s) on `mingru7-units448-k7`, `512 × 8` requires >138 MHz (`512 × 16` requires >126 MHz), while 1-stream RTX 3090 (`1,372` steps/s) is already beaten at 50 MHz (`2,421` steps/s).

| Model | Matrix lanes | Vector lanes | Ticks per step | LUTs | Flip-flops | `RAMB36E1` | `DSP48E1` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mingru6-units504-k7 | 512 | 8 | 19,459 | 93,486 | 44,190 | 676 | 24 |
| mingru6-units504-k7 | 512 | 16 | 17,873 | — | — | — | — |
| mingru7-units448-k7 | 512 | 8 | 20,655 | 89,452 | 47,579 | 730 | 24 |
| mingru7-units448-k7 | 512 | 16 | 18,964 | 125,543 | 72,386 | 730 | 48 |

## Tiny Tapeout ASIC (IHP SG13G2 130 nm, Post-Synthesis)

- Synthesized with Yosys 0.66 + ABC (`-DSYNTHESIS`, `sg13g2_stdcell_typ_1p20V_25C.lib`) from `compile.py --tiny` (`1 × 1` combinational logic ROMs + fused streaming `matmul -> sampling -> argmax` head + combinational inline ops, zero `.hex` files, zero length-256 output/sampling RAM arrays).
- All builds verified bit-exact against `ref.py` in Verilator (`test.py`). On IHP SG13G2 Tiny Tapeout, a `4 × 2` (8-tile) slot provides ~272,000 µm² core area (~66% density for full `chip.v` + `tiny-16k-v3`; `6 × 2` gives ~44% density with generous routing margin).

| Build | Ticks per step | Flip-flops | Sequential area, µm² | Combinational area, µm² | Total area, µm² | Est. TT IHP slot |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `tiny-16k-v3` (standard `1 × 1`) | 5,499 | 10,274 | 503,311 | 288,697 | 792,008 | >24 tiles (does not fit) |
| `tiny-16k-v3` (`--tiny 1 × 1`, core) | 4,423 | 1,796 | 87,984 | 77,747 | **165,731** | `4 × 2` (~61% density) |
| `tiny-16k-v3` (`--tiny 1 × 1` + `chip.v` UART) | 4,423 | 1,957 | 95,871 | 83,248 | **179,119** | `4 × 2` (~66%) / `6 × 2` |
| `tiny-16k` (`--tiny 1 × 1`, core) | 3,461 | 1,882 | 92,197 | 76,395 | 168,592 | `4 × 2` (~62% density) |
