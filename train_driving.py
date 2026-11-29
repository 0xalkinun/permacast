"""Train a temporal Vision MinGRU Permacast driving model and export it to SPEC.md.

python train_driving.py data/driving-train.bin data/driving-valid.bin model.pc

Takes a 32x16 signed int8 road camera frame (in x 512 -128 127) at 20 Hz,
updates recurrent temporal state across frames, and outputs 6 signed integers:
the predicted ego-frame future lateral driving path in centimeters at
+0.5s, +1.0s, +1.5s, +2.0s, +2.5s, +3.0s.

Every operation runs on exact integers in float32 (TF32 disabled) and is
verified bit for bit against ref.py before finishing.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import driving_data as dd
from ref import Model
from train import STEP, _IntScan, export, qshr, shift_for, ste, triton


def qweight(p, spec):
    if spec == 'asym3':
        v = p * 3.5 - 0.5
        return ste(v, v.round().clamp(-4, 3))
    if spec == 'asym2':
        v = p * 1.5 - 0.5
        return ste(v, v.round().clamp(-2, 1))
    if isinstance(spec, tuple) and spec[0] == 'nonneg':
        return ste(p * spec[1], (p * spec[1]).round())
    return ste(p * spec, (p * spec).round())


def _wspec(bits, *shape):
    r = torch.rand(shape) * 2 - 1
    if bits == 3:
        return 'asym3', (r + 0.5) / 3.5
    if bits == 2:
        return 'asym2', (r + 0.5) / 1.5
    levels = (1 << (bits - 1)) - 1
    return levels, r / levels


def driving_net(units, layers=4, ffn=None, bits=3, io_bits=None):
    """Temporal Vision MinGRU + 1-frame optical-flow shift + ReLU-GLU for 20 Hz driving."""
    ffn = ffn or units
    io_bits = io_bits or bits
    io_lvl = (1 << (io_bits - 1)) - 1 if io_bits > 1 else 1
    b_lvl = (1 << (bits - 1)) - 1 if bits > 1 else 1
    k0 = shift_for(dd.INPUT_DIM, io_lvl) + 6
    kd = shift_for(units, b_lvl)
    kf = shift_for(ffn, b_lvl)
    ks, ksf = kd + 6, kf + 6
    ky = max(4, kd + 2)

    consts = {
        'W0': _wspec(io_bits, units, dd.INPUT_DIM),
        's_W0': (('nonneg', 127), torch.full((units,), 64.0 / 127.0)),
        'b0': (127 << k0, torch.zeros(units)),
        'Wy': _wspec(bits, dd.NUM_TARGETS, units),
        's_Wy': (('nonneg', 127), torch.full((dd.NUM_TARGETS,), 64.0 / 127.0)),
        'by': (512, torch.zeros(dd.NUM_TARGETS)),
    }
    program = f'in x {dd.INPUT_DIM} -128 127\n'
    for l in range(1, layers + 1):
        program += f'state h{l} {units} -127 127\nstate p{l} {units} -127 127\nstate q{l} {units} -127 127\n'
    program += f'''\
matmul x0a W0 x
mul x0s x0a s_W0
add x0b x0s b0
shr x0c x0b {k0}
clamp x0 x0c -127 127
'''
    for l in range(1, layers + 1):
        consts.update({
            f'mp{l}': (('nonneg', 128), torch.full((units,), 0.5)),
            f'mq{l}': (('nonneg', 128), torch.full((units,), 0.5)),
            f'Wz{l}': _wspec(bits, units, units), f's_Wz{l}': (('nonneg', 127), torch.full((units,), 64.0 / 127.0)),
            f'bz{l}': (127 << ks, torch.linspace(0.05, 0.85, units)),
            f'Wc{l}': _wspec(bits, units, units), f's_Wc{l}': (('nonneg', 127), torch.full((units,), 64.0 / 127.0)),
            f'bc{l}': (127 << ks, torch.zeros(units)),
            f'Wg{l}': _wspec(bits, ffn, units), f's_Wg{l}': (('nonneg', 127), torch.full((ffn,), 64.0 / 127.0)),
            f'bg{l}': (127 << ks, torch.zeros(ffn)),
            f'Wv{l}': _wspec(bits, ffn, units), f's_Wv{l}': (('nonneg', 127), torch.full((ffn,), 64.0 / 127.0)),
            f'bv{l}': (127 << ks, torch.zeros(ffn)),
            f'Wo{l}': _wspec(bits, units, ffn), f's_Wo{l}': (('nonneg', 127), torch.full((units,), 64.0 / 127.0)),
            f'bo{l}': (127 << ksf, torch.zeros(units)),
        })
        inp = f'x{l - 1}'
        program += f'''\
sub pd_{l} p{l} {inp}
mul pm_{l} mp{l} pd_{l}
shr ps_{l} pm_{l} 7
add pt_{l} {inp} ps_{l}
clamp xin_{l} pt_{l} -127 127
next p{l} {inp}
matmul z0_{l} Wz{l} xin_{l}
mul zs_{l} z0_{l} s_Wz{l}
add z1_{l} zs_{l} bz{l}
shr z2_{l} z1_{l} {ks}
clamp z_{l} z2_{l} 0 128
matmul c0_{l} Wc{l} xin_{l}
mul cs_{l} c0_{l} s_Wc{l}
add c1_{l} cs_{l} bc{l}
shr c2_{l} c1_{l} {ks}
clamp c_{l} c2_{l} -127 127
sub d_{l} c_{l} h{l}
mul u_{l} z_{l} d_{l}
shr s_{l} u_{l} 7
add t_{l} h{l} s_{l}
clamp h{l}n t_{l} -127 127
next h{l} h{l}n
add xm0_{l} {inp} h{l}n
clamp xm_{l} xm0_{l} -127 127
sub qd_{l} q{l} xm_{l}
mul qm_{l} mq{l} qd_{l}
shr qs_{l} qm_{l} 7
add qt_{l} xm_{l} qs_{l}
clamp fin_{l} qt_{l} -127 127
next q{l} xm_{l}
matmul g0_{l} Wg{l} fin_{l}
mul gs_{l} g0_{l} s_Wg{l}
add g1_{l} gs_{l} bg{l}
shr g2_{l} g1_{l} {ks}
clamp g_{l} g2_{l} 0 127
matmul v0_{l} Wv{l} fin_{l}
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
add o3_{l} xm_{l} o2_{l}
clamp x{l} o3_{l} -127 127
'''
    program += f'''\
matmul y0 Wy x{layers}
mul ys y0 s_Wy
shr yq ys {ky}
add y yq by
out y
'''
    return consts, program, (layers, k0, ks, ksf, ky)


def forward_fast(q, x, cfg, dropout=0.0):
    """Exact batched temporal execution of driving_net() using Triton IntScan."""
    layers, k0, ks, ksf, ky = cfg
    h = qshr((x @ q['W0'].T) * q['s_W0'] + q['b0'], k0).clamp(-127, 127)
    for l in range(1, layers + 1):
        prev = F.pad(h[:, :-1], (0, 0, 1, 0))
        rin = (h + qshr(q[f'mp{l}'] * (prev - h), 7)).clamp(-127, 127)
        z = qshr((rin @ q[f'Wz{l}'].T) * q[f's_Wz{l}'] + q[f'bz{l}'], ks).clamp(0, 128)
        c = qshr((rin @ q[f'Wc{l}'].T) * q[f's_Wc{l}'] + q[f'bc{l}'], ks).clamp(-127, 127)
        if triton is not None and x.is_cuda:
            s = _IntScan.apply(z, c)
        else:
            st = torch.zeros_like(z[:, 0])
            outs = []
            for t in range(z.shape[1]):
                st = (st + qshr(z[:, t] * (c[:, t] - st), 7)).clamp(-127, 127)
                outs.append(st)
            s = torch.stack(outs, 1)
        xm = (h + s).clamp(-127, 127)
        prev2 = F.pad(xm[:, :-1], (0, 0, 1, 0))
        fin = (xm + qshr(q[f'mq{l}'] * (prev2 - xm), 7)).clamp(-127, 127)
        g = qshr((fin @ q[f'Wg{l}'].T) * q[f's_Wg{l}'] + q[f'bg{l}'], ks).clamp(0, 127)
        v = qshr((fin @ q[f'Wv{l}'].T) * q[f's_Wv{l}'] + q[f'bv{l}'], ks).clamp(-127, 127)
        fm = qshr(g * v, 7)
        if dropout > 0.0:
            fm = F.dropout(fm, p=dropout, training=True)
        o = qshr((fm @ q[f'Wo{l}'].T) * q[f's_Wo{l}'] + q[f'bo{l}'], ksf)
        h = (xm + o).clamp(-127, 127)
    return qshr((h @ q['Wy'].T) * q['s_Wy'], ky) + q['by']


def run_seq(model, consts, x):
    """Run any SPEC.md model step by step on a batch of clips x (B, T, D)."""
    state = {h: x.new_zeros(len(x), len(s), dtype=torch.float) for h, s in model.state.items()}
    outs = []
    for t in range(x.shape[1]):
        v = {**consts, **state, model.input: x[:, t]}
        for name, op, args in model.code:
            v[name] = STEP[op](v, *args)
        state = {h: v[a] for h, a in model.next.items()}
        outs.append(v[model.output])
    return torch.stack(outs, 1)


def evaluate(text, valid_path, device='cuda'):
    """Return (mae_cm, rmse_cm, mae_1s_cm, mae_3s_cm) on canonical driving-valid.bin."""
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Model(text)
    assert model.shape[model.output] == (dd.NUM_TARGETS,), 'driving model must output 6 path waypoints'
    consts = {n: torch.tensor(c, dtype=torch.float, device=device) for n, c in model.const.items()}
    vx, vy = dd.load_clips(valid_path)

    # Bit-exact verification vs ref.py on the first full 100-frame clip
    probe = torch.from_numpy(vx[:1].astype(np.float32)).to(device)
    with torch.no_grad():
        got = run_seq(model, consts, probe)[0].long().cpu().numpy()
    ref = Model(text)
    for t in range(dd.CLIP_LEN):
        out = ref.step(vx[0, t].astype(np.int64))
        assert (out == got[t]).all(), f'PyTorch evaluator differs from ref.py at frame {t}'

    abs_sum = sq_sum = abs_1s = abs_3s = 0.0
    n_clips = len(vx)
    with torch.no_grad():
        for i in range(0, n_clips, 64):
            xb = torch.from_numpy(vx[i:i + 64].astype(np.float32)).to(device)
            yb = torch.from_numpy(vy[i:i + 64].astype(np.float32)).to(device)
            pred = run_seq(model, consts, xb)
            err = pred - yb
            abs_sum += err.abs().sum().item()
            sq_sum += (err * err).sum().item()
            abs_1s += err[:, :, 1].abs().sum().item()
            abs_3s += err[:, :, 5].abs().sum().item()
    total_pts = n_clips * dd.CLIP_LEN * dd.NUM_TARGETS
    total_frames = n_clips * dd.CLIP_LEN
    return (abs_sum / total_pts, math.sqrt(sq_sum / total_pts),
            abs_1s / total_frames, abs_3s / total_frames)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('train', type=Path)
    p.add_argument('valid', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--units', type=int, default=128)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--ffn', type=int, default=None)
    p.add_argument('--bits', type=int, default=3)
    p.add_argument('--io-bits', type=int, default=None)
    p.add_argument('--steps', type=int, default=8000)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--rate', type=float, default=6e-3)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--wandb', action='store_true')
    p.add_argument('--wandb-project', default='permacast')
    p.add_argument('--wandb-entity', default=None)
    p.add_argument('--wandb-name', default=None)
    args = p.parse_args()

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    tx, ty = dd.load_clips(args.train)
    vx, vy = dd.load_clips(args.valid)
    tx_t = torch.from_numpy(tx).to(device)
    ty_t = torch.from_numpy(ty.astype(np.float32)).to(device)
    vx_t = torch.from_numpy(vx.astype(np.float32)).to(device)
    vy_t = torch.from_numpy(vy.astype(np.float32)).to(device)
    zero_mae = float(vy_t.abs().mean().item())
    print(f'Loaded {len(tx):,} train / {len(vx):,} valid driving clips (zero-steer valid MAE={zero_mae:.1f} cm)', flush=True)

    consts, program, cfg = driving_net(args.units, args.layers, args.ffn, args.bits, args.io_bits)
    spec = {name: s for name, (s, _) in consts.items()}
    latent = {name: t.to(device).requires_grad_() for name, (_, t) in consts.items()}

    def quantized():
        return {name: qweight(t, spec[name]) for name, t in latent.items()}

    def to_text():
        c = {name: t.long().cpu().numpy() for name, t in quantized().items()}
        return export(c, program)

    from compile import bits as sbits
    m0 = Model(to_text())
    rom = sum(int(np.prod(m0.shape[n])) * sbits(*m0.range[n]) for n in m0.const)
    print(f'{args.out.stem}: valid SPEC.md  init ROM={rom:,} bits', flush=True)

    wb = None
    if args.wandb:
        import wandb
        wb = wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                        name=args.wandb_name or args.out.stem, config={**vars(args), 'task': 'driving'})

    opt = torch.optim.Adam(latent.values(), args.rate)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.rate, total_steps=max(args.steps, 1))
    best_mae, best_state = float('inf'), None

    for step in range(args.steps):
        idx = torch.randint(0, len(tx_t), (args.batch,), device=device)
        xb = tx_t[idx].float()
        yb = ty_t[idx].clone()
        # Horizontal mirror augmentation (exact left/right driving symmetry)
        flip = torch.rand(args.batch, device=device) < 0.5
        if flip.any():
            xb[flip] = xb[flip].view(-1, dd.CLIP_LEN, dd.IMG_H, dd.IMG_W).flip(-1).reshape(-1, dd.CLIP_LEN, dd.INPUT_DIM)
            yb[flip] = -yb[flip]
        # Mild brightness jitter (+/- 10) for lighting invariance across routes
        jitter = torch.randint(-10, 11, (args.batch, 1, 1), device=device, dtype=torch.float32)
        xb = (xb + jitter).clamp(-128.0, 127.0)

        pred = forward_fast(quantized(), xb, cfg, dropout=args.dropout)
        loss = F.l1_loss(pred, yb)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(latent.values(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for name, t in latent.items():
                s = spec[name]
                t.clamp_(0 if isinstance(s, tuple) and s[0] == 'nonneg' else -1, 1)
            if step % 500 == 0 or step == args.steps - 1:
                q = quantized()
                vabs = 0.0
                for i in range(0, len(vx_t), 64):
                    vp = forward_fast(q, vx_t[i:i + 64], cfg)
                    vabs += (vp - vy_t[i:i + 64]).abs().sum().item()
                vmae = vabs / vy_t.numel()
                if vmae < best_mae:
                    best_mae = vmae
                    best_state = {k: v.detach().cpu().clone() for k, v in latent.items()}
                print(f'step {step:5d}: train {loss.item():.1f} cm | valid {vmae:.1f} cm (best {best_mae:.1f} cm)', flush=True)
                if wb is not None:
                    wb.log({'train/mae_cm': loss.item(), 'valid/mae_cm': vmae, 'lr': sched.get_last_lr()[0]}, step=step)

    if best_state is not None:
        with torch.no_grad():
            for k, v in best_state.items():
                latent[k].copy_(v.to(device))
    text = to_text()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)

    mae, rmse, mae1, mae3 = evaluate(text, args.valid, device=device)
    m_fin = Model(text)
    rom_fin = sum(int(np.prod(m_fin.shape[n])) * sbits(*m_fin.range[n]) for n in m_fin.const)
    print(f'{args.out}: bit-exact verified vs ref.py! ROM={rom_fin:,} bits | '
          f'valid MAE={mae:.1f} cm (1s={mae1:.1f} cm, 3s={mae3:.1f} cm) | RMSE={rmse:.1f} cm')
    if wb is not None:
        wb.summary.update({'held_out_mae_cm': mae, 'rmse_cm': rmse, 'mae_1s_cm': mae1, 'mae_3s_cm': mae3, 'rom_bits': rom_fin})
        wb.finish()


if __name__ == '__main__':
    main()
