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
