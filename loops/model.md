# Model Loop (Track 1: Model Golf)

Train better standalone integer `SPEC.md` circuits within one of the four
fixed silicon ROM tiers (`≤ 16,384` Tiny Tapeout, `≤ 1,600,000` ECP5,
`≤ 4,200,000` GF180, `≤ 24,000,000` K7).

Follow all rules in [LOOP.md](LOOP.md).

## Scope (pick ONE `(task, tier)` cell per run)

| Task | Trainer | Canonical valid (`data/`) | Metric |
| --- | --- | --- | --- |
| `stories` | [train.py](../train.py) | `stories-valid.txt` (`f82fdbcc9626`) | Held-out **bpb** (lower is better) |
| `chess` | [train_chess.py](../train_chess.py) | `chess-valid.bin` (`3b5e7327a656`) | **Top-1 %** / **bpm** + Stockfish 19 match |
| `driving` | [train_driving.py](../train_driving.py) | `driving-valid.bin` (`a41933359602`) | Held-out **Path MAE cm** (lower is better) |

## Gates

1. **Train candidate** into scratch or `out/loops/<name>.pc` (never overwrite
   promoted `models/*.pc` until verified!). Keep `torch.backends.cuda.matmul.allow_tf32 = False`.
2. **Canonical verification gate:**
   ```bash
   # FPGA/GF180/K7 tiers:
   python3 golf.py out/loops/cand.pc --valid data/<task>-valid.<ext> --sim 256
   # Tiny Tapeout tier (must verify --tiny RTL + calibrated SG13G2 area):
   python3 golf.py out/loops/cand.pc --valid data/<task>-valid.<ext> --sim 1 --tiny
   python3 bench.py --tiny-rtl out/loops/cand.pc
   ```
3. **Promotion gate (only when beating the current `GOLF.md` champion):**
   - Copy verified model to `models/<name>.pc`.
   - Re-verify `bench.py --fast` (and `--energy` / `--tiny-rtl` / LibreLane
     GDSII if Tiny Tapeout; Stockfish 40-game match if Chess).
   - Update `GOLF.md` and `BENCH.md` honestly (mark `KD` explicitly if a
     training-only teacher was used; never commit teacher weights to git).

## Anti-overfitting & honesty rules

- **No blind valid-mining:** `driving-valid.bin` has only 3 unseen routes
  (330 clips), and `stories-valid.txt` / `chess-valid.bin` are fixed. Do NOT
  run 50 seed/LR sweeps selecting on `valid`. Favor clean architectural,
  quantization, or regularization ideas that improve training loss and
  generalize across tiers.
- **Hardware-aware co-design (Tiny Tapeout):** ROM bits alone do not decide
  whether a chip fits `2×2` / `3×2` / `4×2` silicon—RAM flip-flops and
  combinational logic-ROM compressibility matter just as much (e.g.,
  spatially smooth `W0` filters synthesize into significantly smaller ABC
  logic ROMs). Always gate Tiny Tapeout models on *both* quality and
  `bench.py --tiny-rtl` area.
- **Keep clean trainers:** Only fold changes into `train.py` /
  `train_chess.py` / `train_driving.py` once an idea proves itself cleanly;
  keep wild prototypes in scratch until validated.

## High-leverage targets right now

- **`(driving, gf180)`:** Currently `49.8 cm` vs. smaller `driving-ecp5-v2`
  at `49.1 cm` — clean capacity/regularization tuning should beat `48 cm`.
- **`(driving, tiny)` & `(stories, tiny)`:** Co-designing compact,
  ABC-compressible architectures to hit real physical `2×2` (`≤ 68k µm²`
  Yosys + UART) or sharpen `3×2`/`4×2` accuracy.
- **`(chess, tiny)`:** Breaking past the dense `780 → 1,858` rank-3 wall
  within `16,384` bits.
- **`(stories, ecp5|gf180|k7)` & `(chess, ecp5|gf180|k7)`:** Mixed-bit
  allocation across layers, cleaner integer residual/gating blocks, and
  longer QAT schedules.
