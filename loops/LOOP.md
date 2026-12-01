# Permacast Autonomous Optimization Loops

Everything in Permacast meets at one immutable boundary: [SPEC.md](../SPEC.md)
and [ref.py](../ref.py). Every loop optimizes a single, well-defined target
against an automated bit-exact oracle—zero floating-point tolerance, zero
unmeasured claims.

## The three loops

| Loop | Track | Mutable surface | Primary gate |
| --- | --- | --- | --- |
| [baseline.md](baseline.md) | Track 3: Baseline Bounty | `cpu.c` or `gpu.py` | `python3 bench.py --fast` (~20s) |
| [compiler.md](compiler.md) | Track 2 & Tiny Tapeout ASIC | `compile.py`, `chip.v`, `boards/tt-ihp.v` | `bench.py --tiny-rtl` / `--ecp5` / `--rtl --synth-k7` |
| [model.md](model.md) | Track 1: Model Golf | `train*.py` → standalone `.pc` | `python3 golf.py --valid --sim` (+ `--tiny-rtl`) |

## Universal rules (apply to every loop)

1. **Immutable boundary:** Never modify `SPEC.md`, `ref.py`, or any canonical
   `data/*-valid.*` file. Never weaken an assertion in `test.py`, `bench.py`,
   or `golf.py`.
2. **One hypothesis per iteration:** Measure a fresh baseline once with
   `--save out/loops/<name>.json`. Change one cohesive thing at a time, run
   the loop's gate with `--compare`, and immediately **keep** or **revert**
   (`git checkout -- <files>`). Never stack untested edits.
3. **Keep bar (anti-slop):** Keep a change only if ALL four hold:
   - **Bit-exact:** passes every torture test and target model against `ref.py`.
   - **Real gain:** beats the loop's minimum gain threshold (or crosses a
     discrete hardware boundary like a Tiny Tapeout tile slot or K7 `LTP`).
   - **No hidden regression:** does not silently regress sibling targets (e.g.,
     a `--tiny` edit bloating K7 LUTs, or a 1-stream GPU tweak tanking 1,024
     streams).
   - **Clean & minimal:** readable, dependency-light code. Removing code at
     equal or better score is *always* a keep. Never add brittle complexity
     for `< 1%` noise.
4. **Append-only experiment ledger (`out/loops/<loop>.tsv`, gitignored):** Log
   **every** attempt—both `keep` and `revert`—as one tab-separated row so
   future sessions never repeat dead ends:
   ```text
   timestamp	commit	status	metric	delta	hypothesis
   ```
5. **Proxy vs. ground truth:** Fast inner proxies (`--tiny-rtl` Yosys area,
   K7 Yosys `LTP`, training loss) guide search, never final claims. Before
   promoting a win to `BENCH.md` or `GOLF.md`, run the loop's ground-truth
   outer gate (`nextpnr-ecp5`, LibreLane GDSII + post-layout UART sim,
   `bench.py --energy`, or canonical `golf.py --valid --sim`).
6. **Commit & doc discipline:** Run `python3 test.py` before every commit.
   Commit each kept win cleanly as you go; update `BENCH.md`, `GOLF.md`, or
   `README.md` only when promoting verified results at the end of a run.
   Never commit `models/`, `out/`, `data/`, `*.pc`, or `abc.history`.

## Running a loop

Hand any coding agent (or follow yourself) this 3-line brief:

> Read `loops/LOOP.md` and `loops/<baseline|compiler|model>.md`. Pick one
> concrete target, snapshot the baseline into `out/loops/`, and run the
> hypothesize → edit → gate → keep/revert → log loop cleanly. Commit kept
> wins after `python3 test.py` passes and summarize the ledger when done.
