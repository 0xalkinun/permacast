"""Verify and score a Permacast Golf submission.

python golf.py model.pc [--valid data/stories-valid.txt] [--sim [lanes]]

Checks that model.pc is valid SPEC.md v0, computes its exact ROM/RAM bits and
hardware tier, optionally scores bits per byte on the canonical stories-valid.txt
(verifying bit-exact agreement with ref.py), and optionally compiles and
simulates it bit for bit in Verilator.
"""
import argparse
import hashlib
import math
import subprocess
import sys
import tempfile
from math import prod
from pathlib import Path

import numpy as np

from compile import bits, vector_lanes
from ref import Model

ROOT = Path(__file__).parent
VALID_SHA256 = 'f82fdbcc962645c8866a2e49e07827574d15c529931da2b7c566caaa1a902c23'
TIERS = [
    ('Tiny Tapeout', 16_384),
    ('ECP5', 1_600_000),
    ('GF180', 4_200_000),
    ('K7', 24_000_000),
]


def tier_for(rom_bits):
    for name, limit in TIERS:
        if rom_bits <= limit:
            return name
    return 'Open'


def stored_bits(model, constant):
    return sum(prod(model.shape[n]) * bits(*model.range[n])
               for n in model.shape if n != model.input and (n in model.const) == constant)


def score_valid(text, valid_path):
    raw = valid_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != VALID_SHA256:
        raise ValueError(f'{valid_path}: SHA-256 {sha[:12]} differs from canonical stories-valid.txt ({VALID_SHA256[:12]})')
    import torch
    import torch.nn.functional as F
    import train

    torch.backends.cuda.matmul.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ref = Model(text)
    if 'y' in ref.shape and ref.shape['y'] == (256,):
        eval_text = text.replace(train.CHOOSE, 'out y\n') if train.CHOOSE in text else text
        eval_model = Model(eval_text)
        if eval_model.output != 'y':
            lines = [l for l in text.splitlines() if not l.split('#')[0].strip().startswith('out ')]
            eval_model = Model('\n'.join(lines + ['out y']) + '\n')
    elif ref.shape[ref.output] == (256,):
        eval_model = ref
    else:
        raise ValueError('model must define a 256-element score vector y (or out of size 256)')

    consts = {n: torch.tensor(c, dtype=torch.float, device=device) for n, c in eval_model.const.items()}
    data = np.frombuffer(raw, np.uint8)
    # Verify bit-exact match between PyTorch evaluator and ref.py on 64 steps.
    probe = torch.from_numpy(data[:64].copy()).long()
    with torch.no_grad():
        got = train.run(eval_model, consts, probe[None].to(device))[0].long().cpu().numpy()
    check_ref = Model(text)
    for b, yv in zip(probe.tolist(), got):
        out = check_ref.step(b)
        ref_y = check_ref.values['y'] if 'y' in check_ref.values and len(check_ref.values['y']) == 256 else out
        assert (ref_y == yv).all(), 'PyTorch evaluator differs from ref.py'

    windows = 2048
    x = torch.from_numpy(data[:windows * (train.TIME + 1)].reshape(windows, train.TIME + 1).copy()).long()
    total = 0.0
    with torch.no_grad():
        for batch in x.split(256):
            batch = batch.to(device)
            y = train.run(eval_model, consts, batch[:, :-1])
            total += F.cross_entropy(y.flatten(0, 1) / train.SCALE, batch[:, 1:].flatten(), reduction='sum').item()
    return total / (windows * train.TIME) / math.log(2)


def verify_sim(path, text, lanes):
    model = Model(text)
    data = bytes(i * 7 % min(256, model.range[model.input][1] + 1) for i in range(16))
    expected = ''.join(' '.join(map(str, model.step(x))) + '\n' for x in data)
    vector = vector_lanes(lanes)
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, 'in').write_bytes(data)
        subprocess.run([sys.executable, ROOT / 'compile.py', path.resolve(), '.', str(lanes), str(vector)],
                       cwd=tmp, check=True)
        subprocess.run(['verilator', '--binary', '-Wno-WIDTH', '-j', '0', '-MAKEFLAGS', 'OPT_FAST=-O0 OPT_GLOBAL=-O0',
                        '--top', 'tb', ROOT / 'tb.v', 'permacast.v', '--Mdir', 'obj', '-o', 'sim'],
                       cwd=tmp, check=True, capture_output=True)
        ticks = int(subprocess.run(['./obj/sim', '+in=in', '+out=out'],
                                   cwd=tmp, check=True, text=True, capture_output=True).stdout.split()[0])
        assert Path(tmp, 'out').read_text() == expected, 'compiled Verilog differs from ref.py'
    return ticks, vector


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', type=Path)
    parser.add_argument('--valid', type=Path, help='canonical data/stories-valid.txt')
    parser.add_argument('--sim', type=int, nargs='?', const=256, help='compile and verify in Verilator (default 256 lanes)')
    args = parser.parse_args()

    text = args.model.read_text()
    model = Model(text)
    sha = hashlib.sha256(text.encode()).hexdigest()[:12]
    rom, ram = stored_bits(model, True), stored_bits(model, False)
    tier = tier_for(rom)
    print(f'{args.model.stem}: valid permacast 0  SHA-256={sha}  ROM={rom:,} bits  RAM={ram:,} bits  tier={tier}')

    bpb_str = ''
    if args.valid:
        bpb = score_valid(text, args.valid)
        bpb_str = f'{bpb:.3f}'
        print(f'held-out bits per byte: {bpb:.4f} (bit-exact vs ref.py)')
    if args.sim is not None:
        ticks, vec = verify_sim(args.model, text, args.sim)
        print(f'Verilator ({args.sim}x{vec}): {ticks:,} ticks/step (bit-exact vs ref.py)')
    if bpb_str:
        print(f'| {tier} | `{args.model.stem}` | `{sha}` | {rom:,} | {ram:,} | **{bpb_str}** | |')


if __name__ == '__main__':
    main()
