"""Talk to a Permacast chip on a serial port and check every step bit for bit.

python host.py port model.pc [seed] [steps] [--data FILE] [--baud 115200]

Supports scalar byte models (Language: autoregressive streaming from x=0) as
well as vector-input and multi-byte output models (Chess, Driving, or custom).
With --data, feeds real positions from data/chess-valid.bin, highway clips from
data/driving-valid.bin, or space-separated decimal rows from a text file.
"""
import argparse
import subprocess
import sys
import termios
import time
from math import prod
from pathlib import Path

from compile import out_bytes_for
from ref import Model


def read_exact(stream, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError(f'serial port closed after {len(buf)}/{n} bytes')
        buf.extend(chunk)
    return bytes(buf)


def decode_out(raw, out_len, out_bytes, signed):
    return [int.from_bytes(raw[i * out_bytes:(i + 1) * out_bytes], 'little', signed=signed)
            for i in range(out_len)]


def vector_stream(model, data_path, steps):
    """Yield (reset, x_list, label) for vector models from dataset or synthetic probe."""
    in_len = prod(model.shape[model.input])
    lo, hi = model.range[model.input]
    span = hi - lo + 1
    if data_path is None:
        n = 16 if steps < 0 else steps
        for i in range(n):
            yield False, [lo + ((i * in_len + j) * 7 % span) for j in range(in_len)], ''
        return
    if data_path.suffix == '.bin' and in_len == 780:
        import chess_data as cd
        raw = data_path.read_bytes()
        total = len(raw) // cd.RECORD_BYTES
        n = total if steps < 0 else min(steps, total)
        xs, ys = cd.unpack_records(raw[:n * cd.RECORD_BYTES])
        for i in range(n):
            yield False, xs[i].tolist(), f'target={cd.MOVES[int(ys[i])]}'
        return
    if data_path.suffix == '.bin' and in_len == 512:
        import numpy as np
        import driving_data as dd
        frames = np.fromfile(data_path, dtype=dd.FRAME_DTYPE)
        n = len(frames) if steps < 0 else min(steps, len(frames))
        for i in range(n):
            yield (i > 0 and i % dd.CLIP_LEN == 0), frames['x'][i].astype(int).tolist(), f'gt={frames["y"][i].tolist()}'
        return
    with open(data_path) as f:
        for i, line in enumerate(f):
            if steps >= 0 and i >= steps:
                break
            vals = [int(v) for v in line.split()]
            if vals:
                assert len(vals) == in_len, f'line {i}: expected {in_len} ints, got {len(vals)}'
                yield False, vals, ''


def reset_chip(chip, seed):
    termios.tcsendbreak(chip.fileno(), 0)
    chip.write(seed.to_bytes(4, 'little'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('port')
    ap.add_argument('model', type=Path)
    ap.add_argument('seed', nargs='?', type=int, default=1)
    ap.add_argument('steps', nargs='?', type=int, default=-1)
    ap.add_argument('--data', type=Path, help='chess-valid.bin, driving-valid.bin, or decimal rows')
    ap.add_argument('--baud', type=int, default=115200)
    args = ap.parse_args()

    text = args.model.read_text()
    model = Model(text, args.seed)
    vec = bool(model.shape[model.input])
    out_len = prod(model.shape[model.output])
    out_lo, out_hi = model.range[model.output]
    out_bytes = out_bytes_for(out_lo, out_hi)
    out_signed = out_lo < 0

    subprocess.run(['stty', '-f' if sys.platform == 'darwin' else '-F', args.port,
                    str(args.baud), 'raw', '-echo'], check=True)
    with open(args.port, 'r+b', buffering=0) as chip:
        reset_chip(chip, args.seed)
        t0 = time.perf_counter()
        if not vec and out_len == 1 and out_bytes == 1 and args.data is None:
            x, done = 0, 0
            while args.steps < 0 or done < args.steps:
                chip.write(bytes([x]))
                got = read_exact(chip, 1)[0]
                expected = int(model.step(x)[0])
                if got != expected:
                    sys.exit(f'\nstep {done}: chip sent {got} where reference sends {expected}')
                sys.stdout.buffer.write(bytes([got]))
                sys.stdout.buffer.flush()
                x = got
                done += 1
        else:
            chess_moves = None
            if vec and prod(model.shape[model.input]) == 780 and out_len == 1:
                import chess_data as cd
                chess_moves = cd.MOVES
            done = 0
            for need_reset, x, label in vector_stream(model, args.data, args.steps):
                if need_reset:
                    model = Model(text, args.seed)
                    reset_chip(chip, args.seed)
                chip.write(bytes(v & 0xFF for v in x))
                got = decode_out(read_exact(chip, out_len * out_bytes), out_len, out_bytes, out_signed)
                expected = [int(v) for v in model.step(x)]
                if got != expected:
                    sys.exit(f'step {done}: chip sent {got} where reference sends {expected}')
                shown = chess_moves[got[0]] if chess_moves and 0 <= got[0] < len(chess_moves) else got
                extra = f' ({label})' if label else ''
                print(f'step {done}: {shown}{extra} ok')
                done += 1
        dt = time.perf_counter() - t0
        print(f'\n[{done} steps in {dt:.2f}s = {done / max(dt, 1e-9):,.1f} steps/s, bit-exact vs ref.py]',
              file=sys.stderr)


if __name__ == '__main__':
    main()
