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
| random-32 | f75ff9cdadc1 | 163,200 | 19,241 | 8.121 | 717,262 | 13,711 | 3,208,804 |
| stories-2 | 4a851456186c | 1,587,712 | 133,897 | 1.149 | 77,928 | 11,588 | 1,800,543 |
| loops2-units512 | c372d2317dc0 | 1,587,200 | 234,761 | 1.149 | 48,784 | 8,069 | 1,289,800 |
| levels3-units404 | 5acad3045405 | 1,588,544 | 114,093 | 1.097 | 95,624 | 11,090 | 2,029,580 |
| levels3-loops2-units404 | f78c1edc28e3 | 1,588,948 | 194,893 | 1.130 | 58,710 | 8,219 | 1,522,415 |
| levels7-units340 | 34ed38242a89 | 1,590,024 | 101,985 | 1.106 | 109,446 | 11,575 | 2,192,908 |
| levels3-units600-steps40k | 6f03816c5051 | 2,999,744 | 166,225 | 0.989 | 56,288 | 10,809 | 1,637,900 |
| levels3-units720-steps40k | 48079bf05481 | 4,091,264 | 196,345 | 0.952 | 43,964 | 10,629 | 1,341,796 |

## Chips

- **Ticks per step** are counted in simulation with Verilator 5.052.
- **Clock, logic cells, flip-flops, block RAMs and multipliers** are for a
  Lattice ECP5-85F, built with Yosys 0.66 and nextpnr 0.11.1 at seed 1.

| Model | Matrix lanes | Vector lanes | Ticks per step | Clock, MHz | Steps per second | Logic cells | Flip-flops | Block RAMs | Multipliers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random-32 | 1 | 1 | 15,557 | 93.1 | 5,987 | 1,779 | 789 | 16 | 1 |
| random-32 | 32 | 4 | 807 | 91.4 | 113,320 | 7,086 | 3,820 | 19 | 4 |
| random-32 | 256 | 4 | 679 | 84.0 | 123,730 | 28,636 | 11,293 | 25 | 4 |
| stories-2 | 1 | 1 | 723,077 | 68.6 | 95 | 1,789 | 889 | 102 | 1 |
| stories-2 | 32 | 4 | 23,127 | 80.4 | 3,475 | 7,125 | 3,948 | 112 | 4 |
| stories-2 | 256 | 4 | 3,415 | 78.0 | 22,852 | 31,763 | 14,235 | 134 | 4 |
| loops2-units512 | 1 | 1 | 1,247,899 | 68.8 | 55 | 2,030 | 1,143 | 105 | 2 |
| loops2-units512 | 32 | 4 | 39,661 | 74.3 | 1,873 | 8,133 | 4,935 | 117 | 8 |
| loops2-units512 | 256 | 4 | 5,613 | 69.9 | 12,451 | 32,796 | 15,222 | 139 | 8 |
| levels3-units404 | 1 | 1 | 483,533 | 68.3 | 141 | 1,802 | 924 | 102 | 1 |
| levels3-units404 | 32 | 4 | 15,945 | 81.5 | 5,109 | 9,235 | 4,288 | 126 | 4 |
| levels3-units404 | 256 | 4 | 2,821 | 71.3 | 25,279 | 46,141 | 16,365 | 183 | 4 |
| levels3-loops2-units404 | 1 | 1 | 810,391 | 67.1 | 83 | 2,086 | 1,183 | 105 | 2 |
| levels3-loops2-units404 | 32 | 4 | 26,572 | 76.0 | 2,860 | 10,293 | 5,299 | 131 | 8 |
| levels3-loops2-units404 | 256 | 4 | 4,560 | 59.2 | 12,975 | 46,155 | 17,376 | 188 | 8 |
| levels7-units340 | 1 | 1 | 363,597 | 72.1 | 198 | 2,000 | 944 | 102 | 2 |
| levels7-units340 | 32 | 4 | 12,121 | 66.0 | 5,449 | 8,037 | 4,647 | 129 | 36 |
| levels7-units340 | 256 | 4 | 2,469 | does not fit |  |  |  |  |  |
| levels3-units600-steps40k | 1 | 1 | 952,757 | 64.3 | 67 | 2,404 | 950 | 180 | 1 |
| levels3-units600-steps40k | 32 | 4 | 30,675 | 72.9 | 2,376 | 10,172 | 4,420 | 206 | 4 |
| levels3-units600-steps40k | 256 | 4 | 5,227 | does not fit |  |  |  |  |  |
| levels3-units720-steps40k | 1 | 1 | 1,315,877 | does not fit |  |  |  |  |  |
| levels3-units720-steps40k | 32 | 4 | 42,527 | does not fit |  |  |  |  |  |
| levels3-units720-steps40k | 256 | 4 | 6,127 | does not fit |  |  |  |  |  |
