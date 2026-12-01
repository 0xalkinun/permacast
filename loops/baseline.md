# Baseline Loop (Track 3: `cpu.c` & `gpu.py`)

Make the software baselines beat our chips as hard as possible while staying
100% bit-exact against `ref.py` for **any** valid `SPEC.md` model.

Follow all rules in [LOOP.md](LOOP.md).

## Scope (pick ONE per run)

- **CPU (`cpu.c`):** Single-core throughput (`-O3 -march=native -fwrapv`).
- **GPU 1-stream (`gpu.py`):** Persistent cooperative single-stream latency.
- **GPU 1,024-stream (`gpu.py`):** Batched Ampere INT8 Tensor Core throughput.

## Gates

1. **Snapshot baseline (once):**
   ```bash
   mkdir -p out/loops
   python3 bench.py --fast --only cpu --save out/loops/cpu_base.json
   # or: --only gpu --save out/loops/gpu_base.json
   ```
2. **Inner gate (~15–25s, every iteration):**
   Runs 4 edge-case torture models (odd dims, wide 32-bit bounds, scalar &
   vector inputs) + 5 real flagship models, bit-exact checked vs. `ref.py`:
   ```bash
   python3 bench.py --fast --only cpu --compare out/loops/cpu_base.json
   # or: --only gpu --compare out/loops/gpu_base.json
   ```
3. **Outer gate (before committing / promoting to `BENCH.md`):**
   ```bash
   python3 test.py
   python3 bench.py --energy --seconds 3.0 models/mingru7-units448-k7.pc models/chess-k7.pc models/driving-k7-v2.pc
   ```

## Keep bar

- **Keep** if bit-exact on all torture + flagship models AND **≥ 2% geomean
  speedup** on the target column (or **≥ 5%** on a flagship with no >2%
  regression elsewhere), AND the code stays clean and readable.
- **Reject** any model-name/shape hardcoding, external library dependencies,
  or unsafe arithmetic (remember `-fwrapv` / exact 32-bit signed math and
  `allow_tf32 = False`).

## High-leverage directions

- **`cpu.c`:** Multi-row register blocking for 2/3-bit packed matmuls, SIMD
  nibble/3-bit LUT unpacking (`vpshufb`), tighter activation-to-pack fusion
  to cut L1 traffic, branchless clamp/epilogue vectorization.
- **`gpu.py` (1-stream):** Warp-specialized weight streaming, reducing
  grid-sync barriers across adjacent elementwise ops, coalesced 128-bit
  packed weight loads (`uint4`).
- **`gpu.py` (1,024-stream):** Fusing post-GEMM `mul`/`add`/`shr`/`clamp`
  epilogues directly into the `mma.sync` tile writeback, reducing shared-memory
  bank conflicts and extra global-memory round-trips.
