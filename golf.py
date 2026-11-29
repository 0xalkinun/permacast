"""Verify and score a Permacast Golf submission across all three tasks.

python golf.py model.pc [--task stories|chess|driving] [--valid FILE] [--sim [lanes]] [--tiny]

Checks that model.pc is valid SPEC.md, computes its exact ROM/RAM bits and
hardware tier, optionally scores it on the canonical validation set for its
task (verifying bit-exact agreement with ref.py), and optionally compiles and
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
VALID_SHA256 = {
    'stories': 'f82fdbcc962645c8866a2e49e07827574d15c529931da2b7c566caaa1a902c23',
    'chess':   '3b5e7327a6567a403d681f8731f28de3a07ef70a9e88d267eda905677975cdf1',
    'driving': 'a41933359602149e87f3879278e2403da5879e0e5c98bab3843d68d7bc197edb',
}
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


def infer_task(model):
    in_shape = model.shape[model.input]
    y_shape = model.shape.get('y', model.shape[model.output])
    if in_shape == () and y_shape == (256,):
        return 'stories'
    if in_shape == (780,) and y_shape == (1858,):
        return 'chess'
    if in_shape == (512,) and model.shape[model.output] == (6,):
        return 'driving'
    return None


def check_valid_sha(task, valid_path):
    raw = valid_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    expected = VALID_SHA256[task]
    if sha != expected:
        raise ValueError(f'{valid_path}: SHA-256 {sha[:12]} differs from canonical {task} valid ({expected[:12]})')
    return raw


def score_stories(text, raw):
    import torch
    import torch.nn.functional as F
    import train

    torch.backends.cuda.matmul.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ref = Model(text)
    if 'y' in ref.shape and ref.shape['y'] == (256,):
        eval_model = Model(text)
        stop = next(i for i, op in enumerate(eval_model.code) if op[0] == 'y')
        eval_model.code = eval_model.code[:stop + 1]
        eval_model.output = 'y'
    elif ref.shape[ref.output] == (256,):
        eval_model = ref
    else:
        raise ValueError('stories model must define a 256-element score vector y (or out of size 256)')

    consts = {n: torch.tensor(c, dtype=torch.float, device=device) for n, c in eval_model.const.items()}
    data = np.frombuffer(raw, np.uint8)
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
    bpb = total / (windows * train.TIME) / math.log(2)
    return f'held-out bits per byte: {bpb:.4f} (bit-exact vs ref.py)', f'**{bpb:.3f}**'


def score_chess(text, raw):
    import torch
    import train_chess

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    bpm, top1, top5 = train_chess.evaluate(text, raw, device=device)
    summary = f'held-out chess: {bpm:.4f} bpm | top1={100 * top1:.2f}% | top5={100 * top5:.2f}% (bit-exact vs ref.py)'
    return summary, f'**{100 * top1:.2f}%** | {bpm:.3f}'


def score_driving(text, valid_path):
    import torch
    import train_driving

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    mae, rmse, mae1, mae3 = train_driving.evaluate(text, valid_path, device=device)
    summary = f'held-out driving: MAE={mae:.1f} cm (1s={mae1:.1f} cm, 3s={mae3:.1f} cm) | RMSE={rmse:.1f} cm (bit-exact vs ref.py)'
    return summary, f'**{mae:.1f} cm** | {mae1:.1f} / {mae3:.1f}'


def verify_sim(path, text, lanes, tiny=False):
    model = Model(text)
    vec = model.shape[model.input][0] if model.shape[model.input] else 0
    lo, hi = model.range[model.input]
    span = hi - lo + 1
    steps = 8 if vec else 16
    if vec:
        data = [[lo + ((i * vec + j) * 7 % span) for j in range(vec)] for i in range(steps)]
        payload = ('\n'.join(' '.join(map(str, row)) for row in data) + '\n').encode()
    else:
        data = bytes(lo + (i * 7 % span) for i in range(steps))
        payload = data
    expected = ''.join(' '.join(map(str, model.step(x))) + '\n' for x in data)
    vector = 1 if (tiny and lanes == 1) else vector_lanes(lanes)
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, 'in').write_bytes(payload)
        cmd = [sys.executable, ROOT / 'compile.py', path.resolve(), '.', str(lanes), str(vector)]
        if tiny:
            cmd.append('--tiny')
        subprocess.run(cmd, cwd=tmp, check=True)
        subprocess.run(['verilator', '--binary', '-Wno-WIDTH', '-j', '0', '-MAKEFLAGS', 'OPT_FAST=-O0 OPT_GLOBAL=-O0',
                        '--top', 'tb', ROOT / 'tb.v', 'permacast.v', '--Mdir', 'obj', '-o', 'sim'],
                       cwd=tmp, check=True, capture_output=True)
        sim_cmd = ['./obj/sim', '+in=in', '+out=out', *([f'+vec={vec}'] if vec else [])]
        ticks = int(subprocess.run(sim_cmd, cwd=tmp, check=True, text=True, capture_output=True).stdout.split()[0])
        assert Path(tmp, 'out').read_text() == expected, 'compiled Verilog differs from ref.py'
    return ticks, vector


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', type=Path)
    parser.add_argument('--task', choices=['stories', 'chess', 'driving'], help='task (auto-detected if omitted)')
    parser.add_argument('--valid', type=Path, help='canonical validation file for the task')
    parser.add_argument('--sim', type=int, nargs='?', const=256, help='compile and verify in Verilator (default 256 lanes)')
    parser.add_argument('--tiny', action='store_true', help='compile with --tiny ASIC mode when simulating')
    args = parser.parse_args()

    text = args.model.read_text()
    model = Model(text)
    task = args.task or infer_task(model)
    sha = hashlib.sha256(text.encode()).hexdigest()[:12]
    rom, ram = stored_bits(model, True), stored_bits(model, False)
    tier = tier_for(rom)
    print(f'{args.model.stem}: valid permacast 0  task={task or "custom"}  SHA-256={sha}  '
          f'ROM={rom:,} bits  RAM={ram:,} bits  tier={tier}')

    score_cell = ''
    if args.valid:
        if task not in VALID_SHA256:
            raise ValueError('specify --task stories|chess|driving for --valid scoring')
        raw = check_valid_sha(task, args.valid)
        if task == 'stories':
            summary, score_cell = score_stories(text, raw)
        elif task == 'chess':
            summary, score_cell = score_chess(text, raw)
        else:
            summary, score_cell = score_driving(text, args.valid)
        print(summary)
    if args.sim is not None:
        ticks, vec = verify_sim(args.model, text, args.sim, tiny=args.tiny)
        mode = ' --tiny' if args.tiny else ''
        print(f'Verilator ({args.sim}x{vec}{mode}): {ticks:,} ticks/step (bit-exact vs ref.py)')
    if score_cell:
        print(f'| {tier} | `{args.model.stem}` | `{sha}` | {rom:,} | {ram:,} | {score_cell} | |')


if __name__ == '__main__':
    main()
