"""Train a zero-search Permacast chess model and export it to SPEC.md.

python train_chess.py data/chess-train.bin data/chess-valid.bin model.pc

Takes a normalized 780-bit board vector (in x 780 0 1) and outputs 1,858 UCI
move logits y (in units of 1/SCALE) followed by argmax choice. Every operation
runs on exact integers in float32 (TF32 disabled) and is verified bit for bit
against ref.py before finishing.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import chess_data as cd
from ref import Model
from train import SCALE, export, nmos_penalty, qshr, shift_for, ste


def qweight(p, spec):
    if spec == 'asym3':
        v = p * 3.5 - 0.5
        return ste(v, v.round().clamp(-4, 3))
    if spec == 'asym2':
        v = p * 1.5 - 0.5
        return ste(v, v.round().clamp(-2, 1))
    if spec == 'bin1':
        v = p * 0.5 - 0.5
        return ste(v, v.round().clamp(-1, 0))
    if isinstance(spec, tuple) and spec[0] == 'nonneg':
        return ste(p * spec[1], (p * spec[1]).round())
    return ste(p * spec, (p * spec).round())


def _wspec(bits, *shape):
    r = torch.rand(shape) * 2 - 1
    if bits == 3:
        return 'asym3', (r + 0.5) / 3.5  # zero-mean init in [-1, 1]
    if bits == 2:
        return 'asym2', (r + 0.5) / 1.5  # zero-mean init in [-1, 1]
    if bits == 1:
        return 'bin1', r
    levels = (1 << (bits - 1)) - 1
    return levels, r / levels


def chess_net(units, layers=4, ffn=None, head=None, bits=3, io_bits=None):
    """Feed-forward integer ResGLU network for 1-step zero-search chess."""
    ffn = ffn or units
    head = head or units
    io_bits = io_bits or bits
    k0 = 3 if io_bits >= 2 else 2
    kd = shift_for(units, (1 << (bits - 1)) - 1 if bits > 1 else 1)
    kf = shift_for(ffn, (1 << (bits - 1)) - 1 if bits > 1 else 1)
    ks, ksf = kd + 6, kf + 6
    ky = 6 if (io_bits >= 3 and head >= 64) else (4 if head >= 32 else 1)

    b0_init = torch.full((units,), 15.0 * 64.0 / (127 << k0)) if io_bits == 1 else torch.zeros(units)
    consts = {
        'W0': _wspec(io_bits, units, cd.INPUT_DIM),
        's_W0': (('nonneg', 127), torch.full((units,), 64.0 / 127.0)),
        'b0': (127 << k0, b0_init),
    }
    program = f'''\
in x {cd.INPUT_DIM} 0 1
matmul x0a W0 x
mul x0s x0a s_W0
add x0b x0s b0
shr x0c x0b {k0}
clamp x0 x0c -127 127
'''
    for l in range(1, layers + 1):
        consts.update({
            f'Wg{l}': _wspec(bits, ffn, units),
            f's_Wg{l}': (('nonneg', 127), torch.full((ffn,), 64.0 / 127.0)),
            f'bg{l}': (127 << ks, torch.zeros(ffn)),
            f'Wv{l}': _wspec(bits, ffn, units),
            f's_Wv{l}': (('nonneg', 127), torch.full((ffn,), 64.0 / 127.0)),
            f'bv{l}': (127 << ks, torch.zeros(ffn)),
            f'Wo{l}': _wspec(bits, units, ffn),
            f's_Wo{l}': (('nonneg', 127), torch.full((units,), 64.0 / 127.0)),
            f'bo{l}': (127 << ksf, torch.zeros(units)),
        })
        inp = f'x{l - 1}'
        program += f'''\
matmul g0_{l} Wg{l} {inp}
mul gs_{l} g0_{l} s_Wg{l}
add g1_{l} gs_{l} bg{l}
shr g2_{l} g1_{l} {ks}
clamp g_{l} g2_{l} 0 127
matmul v0_{l} Wv{l} {inp}
mul vs_{l} v0_{l} s_Wv{l}
add v1_{l} vs_{l} bv{l}
shr v2_{l} v1_{l} {ks}
clamp v_{l} v2_{l} -127 127
mul gv_{l} g_{l} v_{l}
shr fm_{l} gv_{l} 7
matmul o0_{l} Wo{l} fm_{l}
mul os_{l} o0_{l} s_Wo{l}
add o1_{l} os_{l} bo{l}
shr o2_{l} o1_{l} {ksf}
add o3_{l} {inp} o2_{l}
clamp x{l} o3_{l} -127 127
'''
    last = f'x{layers}'
    has_head = head != units
    if has_head:
        consts.update({
            'Wh': _wspec(bits, head, units),
            's_Wh': (('nonneg', 127), torch.full((head,), 64.0 / 127.0)),
            'bh': (127 << ks, torch.zeros(head)),
        })
        program += f'''\
matmul h0 Wh {last}
mul hs h0 s_Wh
add h1 hs bh
shr h2 h1 {ks}
clamp xf h2 -127 127
'''
        last = 'xf'
    use_head_scale = head >= 16
    if use_head_scale:
        consts.update({
            'Wy': _wspec(io_bits, cd.NUM_MOVES, head),
            's_Wy': (('nonneg', 127), torch.full((cd.NUM_MOVES,), 64.0 / 127.0)),
            'by': (4096, torch.zeros(cd.NUM_MOVES)),
        })
        program += f'''\
matmul y0 Wy {last}
mul ys y0 s_Wy
shr yq ys {ky}
add y yq by
'''
    else:
        # Ultra-tiny mode (Tiny Tapeout <= 16 Kbit): skip 1,858-element scale & bias ROMs
        # and use free 8x logit amplification (zero extra ROM bits).
        consts['Wy'] = _wspec(io_bits, cd.NUM_MOVES, head)
        program += f'''\
matmul y0 Wy {last}
add y1 y0 y0
add y2 y1 y1
add y y2 y2
'''
    return consts, program, (layers, k0, ks, ksf, ky, has_head, use_head_scale)


def forward_fast(q, x, cfg, dropout=0.0):
    """Exact batched PyTorch execution of chess_net() (optional training-only residual dropout)."""
    layers, k0, ks, ksf, ky, has_head, use_head_scale = cfg
    h = qshr((x @ q['W0'].T) * q['s_W0'] + q['b0'], k0).clamp(-127, 127)
    for l in range(1, layers + 1):
        g = qshr((h @ q[f'Wg{l}'].T) * q[f's_Wg{l}'] + q[f'bg{l}'], ks).clamp(0, 127)
        v = qshr((h @ q[f'Wv{l}'].T) * q[f's_Wv{l}'] + q[f'bv{l}'], ks).clamp(-127, 127)
        fm = qshr(g * v, 7)
        if dropout > 0.0:
            fm = F.dropout(fm, p=dropout, training=True)
        o = qshr((fm @ q[f'Wo{l}'].T) * q[f's_Wo{l}'] + q[f'bo{l}'], ksf)
        h = (h + o).clamp(-127, 127)
    if has_head:
        h = qshr((h @ q['Wh'].T) * q['s_Wh'] + q['bh'], ks).clamp(-127, 127)
    if use_head_scale:
        return qshr((h @ q['Wy'].T) * q['s_Wy'], ky) + q['by']
    y0 = h @ q['Wy'].T
    y1 = y0 + y0
    y2 = y1 + y1
    return y2 + y2


def run_single_step(model, consts, x):
    """Run any 0-state (or single-step) SPEC.md model on a batch x (B, D)."""
    from train import STEP
    state = {h: x.new_zeros(len(x), len(s), dtype=torch.float) for h, s in model.state.items()}
    v = {**consts, **state, model.input: x}
    for name, op, args in model.code:
        if op == 'argmax':
            v[name] = v[args[0]].argmax(-1, keepdim=True)
        else:
            v[name] = STEP[op](v, *args)
    return v[model.output]


def evaluate(text, valid_bytes, device='cuda'):
    """Return (bits_per_move, top1_acc, top5_acc) on canonical chess-valid.bin."""
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Model(text)
    if 'y' in model.shape and model.shape['y'] == (cd.NUM_MOVES,):
        stop = next(i for i, op in enumerate(model.code) if op[0] == 'y')
        model.code = model.code[:stop + 1]
        model.output = 'y'
    else:
        assert model.shape[model.output] == (cd.NUM_MOVES,), 'chess model must produce 1,858 move scores y'
    consts = {n: torch.tensor(c, dtype=torch.float, device=device) for n, c in model.const.items()}
    x_np, y_np = cd.unpack_records(valid_bytes)
    n = len(y_np)
    # Bit-exact check vs ref.py on first 64 positions
    probe = torch.from_numpy(x_np[:64].astype(np.float32)).to(device)
    with torch.no_grad():
        got = run_single_step(model, consts, probe).long().cpu().numpy()
    ref = Model(text)
    for xv, yv in zip(x_np[:64], got):
        out = ref.step(xv.astype(np.int64))
        ref_y = ref.values['y'] if 'y' in ref.values and len(ref.values['y']) == cd.NUM_MOVES else out
        assert (ref_y == yv).all(), 'PyTorch evaluator differs from ref.py'

    loss_sum, top1, top5 = 0.0, 0, 0
    with torch.no_grad():
        for i in range(0, n, 2048):
            xb = torch.from_numpy(x_np[i:i + 2048].astype(np.float32)).to(device)
            yb = torch.from_numpy(y_np[i:i + 2048]).to(device)
            logits = run_single_step(model, consts, xb) / SCALE
            loss_sum += F.cross_entropy(logits, yb, reduction='sum').item()
            top1 += (logits.argmax(-1) == yb).sum().item()
            top5 += (logits.topk(5, dim=-1).indices == yb[:, None]).any(-1).sum().item()
    return loss_sum / n / math.log(2), top1 / n, top5 / n


def decode_batch(records_u8, device):
    """Fast GPU unpack of (B, 68) uint8 chess records into (x_float[B, 780], y_long[B])."""
    t = torch.from_numpy(records_u8).to(device, non_blocking=True)
    B = t.shape[0]
    sq = t[:, :64].long()
    cast = t[:, 64].long()
    ep = t[:, 65].long()
    y = t[:, 66].long() | (t[:, 67].long() << 8)
    x = torch.zeros((B, cd.INPUT_DIM), dtype=torch.float32, device=device)
    # Scatter active pieces into 64*12 = 768 slots
    mask = sq > 0
    r_idx, c_idx = mask.nonzero(as_tuple=True)
    x[r_idx, c_idx * 12 + (sq[r_idx, c_idx] - 1)] = 1.0
    for b in range(4):
        x[:, 768 + b] = ((cast >> b) & 1).float()
    ep_r = (ep > 0).nonzero(as_tuple=True)[0]
    x[ep_r, 772 + (ep[ep_r] - 1)] = 1.0
    return x, y


def main():
    p = argparse.ArgumentParser()
    p.add_argument('train', type=Path)
    p.add_argument('valid', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--units', type=int, default=256)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--ffn', type=int, default=None)
    p.add_argument('--head', type=int, default=None)
    p.add_argument('--bits', type=int, default=3)
    p.add_argument('--io-bits', type=int, default=None)
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--batch', type=int, default=2048)
    p.add_argument('--rate', type=float, default=6e-3)
    p.add_argument('--dropout', type=float, default=0.0, help='training-only residual dropout (zero export cost)')
    p.add_argument('--nmos-reg', type=float, default=0.0,
                   help='1T Mask-ROM Transistor-Deletion QAT penalty weight on expected p0')
    p.add_argument('--wandb', action='store_true')
    p.add_argument('--wandb-project', default='permacast')
    p.add_argument('--wandb-entity', default=None)
    p.add_argument('--wandb-name', default=None)
    args = p.parse_args()

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    tr_buf = np.fromfile(args.train, dtype=np.uint8).reshape(-1, cd.RECORD_BYTES)
    va_raw = args.valid.read_bytes()
    va_buf = np.frombuffer(va_raw, dtype=np.uint8).reshape(-1, cd.RECORD_BYTES).copy()
    print(f'Loaded {len(tr_buf):,} train / {len(va_buf):,} valid chess positions', flush=True)

    consts, program, cfg = chess_net(args.units, args.layers, args.ffn, args.head, args.bits, args.io_bits)
    spec = {name: s for name, (s, _) in consts.items()}
    latent = {name: t.to(device).requires_grad_() for name, (_, t) in consts.items()}

    def quantized():
        return {name: qweight(t, spec[name]) for name, t in latent.items()}

    def to_text():
        c = {name: t.long().cpu().numpy() for name, t in quantized().items()}
        return export(c, program + 'argmax choice y\nout choice\n')

    # Check validity & exact ROM budget before training
    init_model = Model(to_text())
    from compile import bits as sbits
    rom = sum(int(np.prod(init_model.shape[n])) * sbits(*init_model.range[n]) for n in init_model.const)
    print(f'{args.out.stem}: valid SPEC.md  ROM={rom:,} bits ({rom / 8 / 1024:.1f} KB)', flush=True)

    wb = None
    if args.wandb:
        import wandb
        wb = wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                        name=args.wandb_name or args.out.stem, config={**vars(args), 'task': 'chess', 'rom_bits': rom})

    opt = torch.optim.Adam(latent.values(), args.rate)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.rate, total_steps=max(args.steps, 1))
    rng = np.random.default_rng(0)
    best_vbpm, best_state = float('inf'), None

    for step in range(args.steps):
        idx = rng.integers(0, len(tr_buf), size=args.batch)
        xb, yb = decode_batch(tr_buf[idx], device)
        q = quantized()
        logits = forward_fast(q, xb, cfg, dropout=args.dropout) / SCALE
        ce = F.cross_entropy(logits, yb) / math.log(2)
        loss = ce + args.nmos_reg * nmos_penalty(latent, spec, q) if args.nmos_reg > 0 else ce
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(latent.values(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for name, t in latent.items():
                s = spec[name]
                t.clamp_(0 if isinstance(s, tuple) and s[0] == 'nonneg' else -1, 1)
            if step % 1000 == 0 or step == args.steps - 1:
                q = quantized()
                vloss, vtop1, vn = 0.0, 0, len(va_buf)
                for i in range(0, vn, 2048):
                    vx, vy = decode_batch(va_buf[i:i + 2048], device)
                    vl = forward_fast(q, vx, cfg) / SCALE
                    vloss += F.cross_entropy(vl, vy, reduction='sum').item()
                    vtop1 += (vl.argmax(-1) == vy).sum().item()
                vbpm, vacc = vloss / vn / math.log(2), 100.0 * vtop1 / vn
                if vbpm < best_vbpm:
                    best_vbpm = vbpm
                    best_state = {k: v.detach().cpu().clone() for k, v in latent.items()}
                p0_s = f', p0={nmos_penalty(latent, spec, q).item():.3f}' if args.nmos_reg > 0 else ''
                print(f'step {step:5d}: train {ce.item():.3f} bpm | valid {vbpm:.3f} bpm, top1 {vacc:.2f}%{p0_s}', flush=True)
                if wb is not None:
                    wb.log({'train/bpm': loss.item(), 'valid/bpm': vbpm, 'valid/top1': vacc, 'lr': sched.get_last_lr()[0]}, step=step)

    if best_state is not None:
        with torch.no_grad():
            for k, v in best_state.items():
                latent[k].copy_(v.to(device))
    text = to_text()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)

    bpm, top1, top5 = evaluate(text, va_raw, device=device)
    print(f'{args.out}: bit-exact verified vs ref.py! held-out {bpm:.4f} bpm | top1={100*top1:.2f}% | top5={100*top5:.2f}%')
    if wb is not None:
        wb.summary.update({'held_out_bpm': bpm, 'top1_acc': 100 * top1, 'top5_acc': 100 * top5, 'rom_bits': rom})
        wb.finish()


if __name__ == '__main__':
    main()
