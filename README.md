# Permacast

[![test](https://github.com/0xalkinun/permacast/actions/workflows/test.yml/badge.svg)](https://github.com/0xalkinun/permacast/actions/workflows/test.yml)

Permacast is an open-source compiler that turns a trained neural network into a
chip that *is* that model. The weights are built into the chip as read-only
memory, so there is no external memory and nothing to load. Each model is
trained to an exact integer specification, and the hardware must match the
software reference bit for bit.

Everything we make is open: the training code, the compiler, the hardware
source, the test results and, on open processes, the chip layout. We publish
every measurement against a tuned CPU and a GPU running the same model,
including the ones we lose.

**Paper:** *Transistor-Deletion Co-Design: Physics, Coding, and Physical Closure of Multi-Megabit 1T NOR Mask-ROM Neural Accelerators* ([PDF](paper/main.pdf) | [LaTeX source](paper/main.tex) | [figure script](paper/make_figs.py)).

## Three first-class models

Everything runs through the same integer specification ([SPEC.md](SPEC.md)),
compiler ([compile.py](compile.py)), and bit-exact verifier ([golf.py](golf.py)):

- **Language modeling (`stories`)**: byte-level TinyStories generation (`in x 256` → next byte), down to **0.770 bpb** on K7, hardened to DRC/LVS-clean 130 nm IHP SG13G2 GDSII in **`3×2` (`0.200 mm²`, `455 nJ/byte`)** and **`4×2` (`0.268 mm²`, `2.730 bpb`, `633 nJ/byte`)**, and laid out as a full **4.30 Mbit 180 nm GF180MCU `wafer.space` 1×1 chip (`12.92 mm²`, `0.865 bpb`, `10×` `--encode auto --icg` 1T NOR ROM + `13×` foundry SRAM, `30.1 MHz` tt / `16.8 MHz` ss, `0` KLayout deep-mode DRC, `0` top-level hold viols across all 9 corners, active-window SAIF `410.9 µJ/byte` @ 5V / `159.9 µJ` @ 3.3V lossless and `361.5 / 142.3 µJ` converged QAT, bit-exact 9/9 UART GL-sim)**.
- **Zero-search chess (`chess`)**: 1-step board-to-move chess trained on Lichess Stockfish evaluations (`in x 780 0 1` → 1,858 UCI moves), reaching **39.91% top-1** Stockfish accuracy (winning/drawing vs. Stockfish 19 Elo 1700–1900 with zero tree search), hardened to DRC/LVS-clean 130 nm IHP SG13G2 GDSII in **`2×2` (`0.132 mm²`, `1.84 mW`, `236 nJ/move`)**, and laid out as a full **4.17 Mbit 180 nm GF180MCU `wafer.space` 1×1 chip (`12.92 mm²`, `8×` `--encode auto --icg` 1T NOR ROM + `7×` foundry SRAM, `37.2 MHz` tt / `21.2 MHz` ss, `0` KLayout deep-mode DRC, `0` top-level hold viols across all 9 corners, active-window SAIF `293.9 µJ/move` @ 5V / `113.7 µJ` @ 3.3V lossless and `247.4 / 97.3 µJ` converged QAT, bit-exact 3/3 UART GL-sim)**.
- **Camera-to-trajectory driving (`driving`)**: 20 Hz highway camera frames from `comma2k19` (`in x 512 -128 127` → 6 future lateral path waypoints in cm, +0.5s to +3.0s ahead), down to **46.6 cm MAE** (**14.8 cm** at 1 s) on unseen highway routes (standalone, zero KD), hardened to DRC/LVS-clean 130 nm IHP SG13G2 GDSII in **`3×2` (`0.200 mm²`, `64.3 cm`, `75 nJ/frame`)** and **`4×2` (`0.268 mm²`, `62.6 cm`, `120 nJ/frame`)**, and laid out via **Transistor-Deletion QAT (`driving-gf180-qat`, `4.34 Mbit`, `48.2 cm`, `-82.5%` NMOS vs. baseline raw / `-86.1%` vs. own unencoded QAT) + per-bank `--icg` clock gating** on **`12.92 mm²` GF180MCU (`34.6 MHz` tt / `19.5 MHz` ss, `0` KLayout deep-mode DRC, `0` top-level hold viols across all 9 corners, 3-level hierarchical LVS PASS, active-window SAIF `281.1 µJ/frame` @ 5V / `112.3 µJ` @ 3.3V, bit-exact 2/2 UART GL-sim)**.

See [GOLF.md](GOLF.md) for all 12 verified silicon-tier champions and [BENCH.md](BENCH.md) for CPU, GPU, FPGA, 130 nm, and 180 nm ASIC measurements.

## The pieces

Everything meets at the model format: a text file of integer constants and a
short program of integer operations.

| File | What it does |
|---|---|
| [SPEC.md](SPEC.md) | Defines the model format (scalar `in x n` and vector `in x n lo hi`) |
| [ref.py](ref.py) | The reference: runs a model and defines what is correct |
| [cpu.c](cpu.c) | The CPU baseline: runs any model fast on one core |
| [gpu.py](gpu.py) | The GPU baseline: runs copies of any model side by side on a GPU |
| [stories.py](stories.py) / [train.py](train.py) | Prepares TinyStories and trains byte-level language models |
| [chess_data.py](chess_data.py) / [train_chess.py](train_chess.py) | Prepares Lichess Stockfish positions and trains zero-search chess models |
| [driving_data.py](driving_data.py) / [train_driving.py](train_driving.py) | Prepares `comma2k19` highway video clips and trains temporal driving models |
| [compile.py](compile.py) | Compiles any model to Verilog (FPGA or `--tiny` ASIC logic-ROM) |
| [tb.v](tb.v) | The testbench that runs a compiled model in a simulator |
| [chip.v](chip.v) | The chip: a compiled model behind a serial port |
| [chip_tb.v](chip_tb.v) | The testbench that talks to the chip through its serial port |
| [boards](boards) | FPGA/ASIC wrappers (Tang Mega 138K, Kintex-7, Tiny Tapeout SG13G2), [gf180_rom.py](boards/gf180_rom.py) 1T mask-ROM generator, and [gf180_chip.py](boards/gf180_chip.py) full-chip `wafer.space` assembler |
| [demos](demos) | Driving road-overlay MP4 and interactive/Stockfish chess demos (CPU or live FPGA) |
| [host.py](host.py) | Lets a chip on a serial port write, and checks every byte |
| [test.py](test.py) | Tests everything against the reference |
| [bench.py](bench.py) | Measures chips against CPU and GPU baselines (`--write-bench` for [BENCH.md](BENCH.md)) |
| [golf.py](golf.py) | Verifies and scores [GOLF.md](GOLF.md) entries across all three tasks |
| [paper](paper) | 12-page arXiv preprint ([main.pdf](paper/main.pdf)), LaTeX source, bibliography, and vector figure generator |

The reference needs Python and NumPy, training and the GPU baseline need
PyTorch, the CPU baseline and the tests need a C compiler, and simulation
needs [Verilator](https://verilator.org) (plus optional `iverilog` for
Verilog-2005 lint). Dataset extraction for chess and driving uses `pyarrow`
and `ffmpeg`; [demos](demos) additionally use `Pillow` and `python-chess`.
FPGA synthesis uses [Yosys](https://yosyshq.net/yosys) and
[nextpnr](https://github.com/YosysHQ/nextpnr).

## Test

    python test.py

## Train

**Language (TinyStories):**

    python stories.py
    python train.py data/stories-train.txt data/stories-valid.txt model.pc --arch mingru

**Zero-search Chess (Lichess Stockfish):**

    python chess_data.py
    python train_chess.py data/chess-train.bin data/chess-valid.bin chess.pc

**Driving (`comma2k19` highway camera → path):**

    python driving_data.py
    python train_driving.py data/driving-train.bin data/driving-valid.bin driving.pc

Each trainer ends by checking that [ref.py](ref.py) reproduces its scores bit
for bit and evaluating held-out performance. Verify any model and simulate its
compiled Verilog in one command:

    python golf.py model.pc --valid data/stories-valid.txt --sim 256

## Simulate

The compiler builds a chip from lanes that work side by side: matrix lanes,
which only multiply and add, vector lanes, which do the rest, and an optional
K-unroll factor (`U`, power of two, default `1`, e.g. `512 64 8` for Kintex-7).
More lanes and unrolling make a faster and larger chip. Add `--tiny` for
standard-cell logic ROMs and streaming `argmax` targeting Tiny Tapeout ASICs.

    python compile.py model.pc out 32 4        # L=32, V=4, U=1 (or: 512 64 8)
    cd out
    verilator --binary -Wno-WIDTH --top tb ../tb.v permacast.v \
        --Mdir obj -o sim
    ./obj/sim +in=input +out=output
    python ../ref.py ../model.pc < input | cmp - output

For vector-input models (`in x n lo hi`, such as chess or driving), pass
`+vec=N` to `./obj/sim` with space-separated decimal inputs.

To simulate a standalone serial chip writing 300 bytes on its own:

    verilator --binary -Wno-WIDTH --top chip_tb ../chip_tb.v ../chip.v \
        permacast.v --Mdir obj_chip -o sim
    ./obj_chip/sim +seed=1 +loop=300 +out=story

## Run on a board

[boards](boards) puts the chip on a Sipeed Tang Mega 138K Dock
([tang-mega-138k.v](boards/tang-mega-138k.v)) and a surplus Xilinx Kintex-7
XC7K480T PCIe card ([k7-480t.v](boards/k7-480t.v), with a default `BSCANE2`
JTAG byte bridge paired with [k7_jtag.py](boards/k7_jtag.py), plus optional
UART), though neither has been tried on physical hardware yet.

    python host.py /dev/ttyUSB1 model.pc
    python boards/k7_jtag.py --verify models/mingru7-units448-k7.pc --steps 400
    python boards/k7_jtag.py --verify models/chess-k7.pc --data data/chess-valid.bin --steps 20
    python boards/k7_jtag.py --verify models/driving-k7-v2.pc --data data/driving-valid.bin --steps 100

## Open silicon

For standard-cell ASICs (Tiny Tapeout IHP SG13G2 130 nm), compile with `--tiny`
and wrap with [boards/tt-ihp.v](boards/tt-ihp.v). For megabit `wafer.space`
GF180MCU chips, [boards/gf180_rom.py](boards/gf180_rom.py) compiles `.hex`
weight banks into transistor-minimal 1T diffusion-programmed NOR mask-ROM
macros (`--encode auto`: balanced symbol coding + bitline polarity inversion,
segmented Poly2, 24-segment balanced `PRE_B` zero-DRV bank closure, GDSII, SPICE, LEF, BSIM3-calibrated Liberty, and Verilog),
paired with differentiable Transistor-Deletion QAT (`--nmos-reg` in `train*.py`).
[boards/gf180_chip.py](boards/gf180_chip.py) assembles all three `GF180` domains
(`chess-gf180`, `driving-gf180-qat`, `mingru6-gf180`) with foundry
`gf180mcu_fd_ip_sram` macros, optional per-bank foundry ICG clock gating
(`--icg`), and hierarchical LibreLane 3.0.17 configs inside a single
`12.92 mm²` `wafer.space` 1×1 slot:

    python compile.py models/chess-tiny-16k.pc out 1 1 --tiny
    python boards/gf180_rom.py out/mat0.hex -o out/rom --voltage 5p0 --encode auto --icg
    python boards/gf180_chip.py models/driving-gf180-qat.pc -o out/gf180 --matrix 64 --vector 1 --voltage 5p0 --max-bank-bits 786432 --encode auto --icg

## Demos

Both demos verify bit-exactness against [ref.py](ref.py) and run on `cpu.c`/`ref.py` today or a live Kintex-7 over JTAG (`--backend jtag`) / UART (`--backend uart`):

    python demos/driving_demo.py models/driving-k7-v2.pc -o out/driving-k7-demo.mp4
    python demos/chess_demo.py models/chess-k7.pc --play --color white
    python demos/chess_demo.py models/chess-k7.pc --vs-stockfish /path/to/stockfish --elo 1700 \
        --save-pgn out/chess-k7.pgn --render-mp4 out/chess-k7-demo.mp4

## Bench

    python bench.py model.pc --lanes 1 32 256 --valid data/stories-valid.txt
    python bench.py --energy models/mingru7-units448-k7.pc models/chess-k7.pc models/driving-k7-v2.pc

## Principles

- Everything stays as clean and minimal as possible: code, documents and
  layout.
- Few dependencies. We build what we can ourselves.
- Hardware matches the reference bit for bit, with no tolerance.
