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
from train import STEP, _IntScan, export, nmos_penalty, qshr, shift_for, ste, triton


def qweight(p, spec):
    if spec == 'asym3':
        v = p * 3.5 - 0.5
        return ste(v, v.round().clamp(-4, 3))
    if spec == 'asym2':
        v = p * 1.5 - 0.5
        return ste(v, v.round().clamp(-2, 1))
    if isinstance(spec, tuple) and spec[0] == 'asym_k':
        b = spec[1]
        lo, hi = -(1 << (b - 1)), (1 << (b - 1)) - 1
        v = p * ((hi - lo) / 2.0) - 0.5
        return ste(v, v.round().clamp(lo, hi))
    if isinstance(spec, tuple) and spec[0] == 'nonneg':
        return ste(p * spec[1], (p * spec[1]).round())
    return ste(p * spec, (p * spec).round())


def build_spatial_mask(units):
    """Multi-scale 2D spatial receptive-field mask over the 16x32 road ROI:
    25% fine 4x4 patches, 25% local 6x6 patches, 25% medium 8x12 bands, 25% global.
    Exports to a plain SPEC.md matmul W0 with zero extra ROM bits or hardware ops."""
    H, W = dd.IMG_H, dd.IMG_W
    mask = torch.zeros(units, H * W)
    q1, q2, q3 = units // 4, units // 2, (3 * units) // 4
    c4 = [(y, x) for y in range(0, H, 4) for x in range(0, W, 4)]
    c6 = [(y, x) for y in range(-1, H - 4, 4) for x in range(-1, W - 4, 4)]
    c8 = [(y, x) for y in (0, 4, 8) for x in (0, 6, 14, 20)]
    for i in range(q1):
        y0, x0 = c4[i % len(c4)]
        m = torch.zeros(H, W)
        m[y0:y0 + 4, x0:x0 + 4] = 1.0
        mask[i] = m.reshape(-1)
    for i in range(q1, q2):
        y0, x0 = c6[(i - q1) % len(c6)]
        m = torch.zeros(H, W)
        m[max(0, y0):min(H, y0 + 6), max(0, x0):min(W, x0 + 6)] = 1.0
        mask[i] = m.reshape(-1)
    for i in range(q2, q3):
        y0, x0 = c8[(i - q2) % len(c8)]
        m = torch.zeros(H, W)
        m[y0:min(H, y0 + 8), x0:min(W, x0 + 12)] = 1.0
        mask[i] = m.reshape(-1)
    mask[q3:] = 1.0
    return mask


def qweight_w0(p, spec, zero_mean=True, mask=None):
    """Quantize input projection W0 with optional brightness-invariant zero-mean & spatial mask."""
    if spec == 'asym3':
        v, lo, hi = p * 3.5 - 0.5, -4, 3
    elif spec == 'asym2':
        v, lo, hi = p * 1.5 - 0.5, -2, 1
    else:
        return qweight(p, spec)
    if mask is not None:
        if zero_mean:
            cnt = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            v = v - (v * mask).sum(dim=1, keepdim=True) / cnt
        return ste(v, v.round().clamp(lo, hi)) * mask
    if zero_mean:
        v = v - v.mean(dim=1, keepdim=True)
    return ste(v, v.round().clamp(lo, hi))


def _wspec(bits, *shape):
    r = torch.rand(shape) * 2 - 1
    if bits == 3:
        return 'asym3', (r + 0.5) / 3.5
    if bits == 2:
        return 'asym2', (r + 0.5) / 1.5
    levels = (1 << (bits - 1)) - 1
    return levels, r / levels


def driving_net(units, layers=4, ffn=None, bits=3, io_bits=None,
                use_shift=True, use_ffn=True, post_shift=False):
    """Temporal Vision MinGRU + optional 1-frame shift + ReLU-GLU for 20 Hz driving.

    With post_shift=True (compact Tiny Tapeout mode), drops per-channel s_W scales
    and places 8-bit biases after shr, cutting --tiny ASIC area sharply."""
    ffn = ffn or units
    io_bits = io_bits or bits
    io_lvl = (1 << (io_bits - 1)) - 1 if io_bits > 1 else 1
    b_lvl = (1 << (bits - 1)) - 1 if bits > 1 else 1
    if post_shift:
        k0 = 6 if io_bits == 2 else shift_for(dd.INPUT_DIM, io_lvl)
        kd = max(2, int(round(math.log2(math.sqrt(units) * b_lvl * 0.55))))
        kf = max(2, int(round(math.log2(math.sqrt(ffn) * b_lvl * 0.55))))
        ks, ksf, ky = kd, kf, 1
    else:
        k0 = shift_for(dd.INPUT_DIM, io_lvl) + 6
        kd = shift_for(units, b_lvl)
        kf = shift_for(ffn, b_lvl)
        ks, ksf = kd + 6, kf + 6
        ky = max(4, kd + 2)

    consts = {
        'W0': _wspec(io_bits, units, dd.INPUT_DIM),
        'Wy': _wspec(bits, dd.NUM_TARGETS, units),
    }
    if post_shift:
        consts['b0'] = (('asym_k', 8), torch.zeros(units))
        consts['by'] = (('asym_k', 8), torch.zeros(dd.NUM_TARGETS))
    else:
        consts['s_W0'] = (('nonneg', 127), torch.full((units,), 64.0 / 127.0))
        consts['b0'] = (127 << k0, torch.zeros(units))
        consts['s_Wy'] = (('nonneg', 127), torch.full((dd.NUM_TARGETS,), 64.0 / 127.0))
        consts['by'] = (512, torch.zeros(dd.NUM_TARGETS))

    program = f'in x {dd.INPUT_DIM} -128 127\n'
    for l in range(1, layers + 1):
        program += f'state h{l} {units} -127 127\n'
        if use_shift:
            program += f'state p{l} {units} -127 127\n'
            if use_ffn:
                program += f'state q{l} {units} -127 127\n'
    if post_shift:
        program += f'matmul x0a W0 x\nshr x0b x0a {k0}\nadd x0c x0b b0\nclamp x0 x0c -127 127\n'
    else:
        program += f'matmul x0a W0 x\nmul x0s x0a s_W0\nadd x0b x0s b0\nshr x0c x0b {k0}\nclamp x0 x0c -127 127\n'

    def _proj(pfx, w, inp, s_w, b, k, lo, hi, out_nm):
        if post_shift:
            return f'matmul {pfx}0 {w} {inp}\nshr {pfx}1 {pfx}0 {k}\nadd {pfx}2 {pfx}1 {b}\nclamp {out_nm} {pfx}2 {lo} {hi}\n'
        return f'matmul {pfx}0 {w} {inp}\nmul {pfx}s {pfx}0 {s_w}\nadd {pfx}1 {pfx}s {b}\nshr {pfx}2 {pfx}1 {k}\nclamp {out_nm} {pfx}2 {lo} {hi}\n'

    for l in range(1, layers + 1):
        consts.update({
            f'Wz{l}': _wspec(bits, units, units),
            f'bz{l}': (('asym_k', 8) if post_shift else (127 << ks), torch.linspace(0.05, 0.85, units)),
            f'Wc{l}': _wspec(bits, units, units),
            f'bc{l}': (('asym_k', 8) if post_shift else (127 << ks), torch.zeros(units)),
        })
        if not post_shift:
            consts[f's_Wz{l}'] = (('nonneg', 127), torch.full((units,), 64.0 / 127.0))
            consts[f's_Wc{l}'] = (('nonneg', 127), torch.full((units,), 64.0 / 127.0))
        inp = f'x{l - 1}'
        rin = inp
        if use_shift:
            consts[f'mp{l}'] = (('nonneg', 128), torch.full((units,), 0.5))
            program += (
                f'sub pd_{l} p{l} {inp}\nmul pm_{l} mp{l} pd_{l}\nshr ps_{l} pm_{l} 7\n'
                f'add pt_{l} {inp} ps_{l}\nclamp xin_{l} pt_{l} -127 127\nnext p{l} {inp}\n'
            )
            rin = f'xin_{l}'
        xm_nm = f'xm_{l}' if use_ffn else f'x{l}'
        program += _proj(f'z_{l}_', f'Wz{l}', rin, f's_Wz{l}', f'bz{l}', ks, 0, 128, f'z_{l}')
        program += _proj(f'c_{l}_', f'Wc{l}', rin, f's_Wc{l}', f'bc{l}', ks, -127, 127, f'c_{l}')
        program += (
            f'sub d_{l} c_{l} h{l}\nmul u_{l} z_{l} d_{l}\nshr s_{l} u_{l} 7\n'
            f'add t_{l} h{l} s_{l}\nclamp h{l}n t_{l} -127 127\nnext h{l} h{l}n\n'
            f'add xm0_{l} {inp} h{l}n\nclamp {xm_nm} xm0_{l} -127 127\n'
        )
        if use_ffn:
            consts.update({
                f'Wg{l}': _wspec(bits, ffn, units),
                f'bg{l}': (('asym_k', 8) if post_shift else (127 << ks), torch.zeros(ffn)),
                f'Wv{l}': _wspec(bits, ffn, units),
                f'bv{l}': (('asym_k', 8) if post_shift else (127 << ks), torch.zeros(ffn)),
                f'Wo{l}': _wspec(bits, units, ffn),
                f'bo{l}': (('asym_k', 8) if post_shift else (127 << ksf), torch.zeros(units)),
            })
            if not post_shift:
                consts[f's_Wg{l}'] = (('nonneg', 127), torch.full((ffn,), 64.0 / 127.0))
                consts[f's_Wv{l}'] = (('nonneg', 127), torch.full((ffn,), 64.0 / 127.0))
                consts[f's_Wo{l}'] = (('nonneg', 127), torch.full((units,), 64.0 / 127.0))
            fin = f'xm_{l}'
            if use_shift:
                consts[f'mq{l}'] = (('nonneg', 128), torch.full((units,), 0.5))
                program += (
                    f'sub qd_{l} q{l} xm_{l}\nmul qm_{l} mq{l} qd_{l}\nshr qs_{l} qm_{l} 7\n'
                    f'add qt_{l} xm_{l} qs_{l}\nclamp fin_{l} qt_{l} -127 127\nnext q{l} xm_{l}\n'
                )
                fin = f'fin_{l}'
            program += _proj(f'g_{l}_', f'Wg{l}', fin, f's_Wg{l}', f'bg{l}', ks, 0, 127, f'g_{l}')
            program += _proj(f'v_{l}_', f'Wv{l}', fin, f's_Wv{l}', f'bv{l}', ks, -127, 127, f'v_{l}')
            program += f'mul gv_{l} g_{l} v_{l}\nshr fm_{l} gv_{l} 7\n'
            if post_shift:
                program += (
                    f'matmul o0_{l} Wo{l} fm_{l}\nshr o1_{l} o0_{l} {ksf}\n'
                    f'add o2_{l} o1_{l} bo{l}\nadd o3_{l} xm_{l} o2_{l}\nclamp x{l} o3_{l} -127 127\n'
                )
            else:
                program += (
                    f'matmul o0_{l} Wo{l} fm_{l}\nmul os_{l} o0_{l} s_Wo{l}\nadd o1_{l} os_{l} bo{l}\n'
                    f'shr o2_{l} o1_{l} {ksf}\nadd o3_{l} xm_{l} o2_{l}\nclamp x{l} o3_{l} -127 127\n'
                )
    if post_shift:
        program += f'matmul y0 Wy x{layers}\nshr yq y0 {ky}\nadd y yq by\nout y\n'
    else:
        program += f'matmul y0 Wy x{layers}\nmul ys y0 s_Wy\nshr yq ys {ky}\nadd y yq by\nout y\n'
    return consts, program, (layers, k0, ks, ksf, ky, use_shift, use_ffn, post_shift)


def forward_fast(q, x, cfg, dropout=0.0):
    """Exact batched temporal execution of driving_net() using Triton IntScan."""
    layers, k0, ks, ksf, ky, use_shift, use_ffn, post_shift = cfg
    if post_shift:
        h = (qshr(x @ q['W0'].T, k0) + q['b0']).clamp(-127, 127)
    else:
        h = qshr((x @ q['W0'].T) * q['s_W0'] + q['b0'], k0).clamp(-127, 127)
    for l in range(1, layers + 1):
        if use_shift:
            prev = F.pad(h[:, :-1], (0, 0, 1, 0))
            rin = (h + qshr(q[f'mp{l}'] * (prev - h), 7)).clamp(-127, 127)
        else:
            rin = h
        if post_shift:
            z = (qshr(rin @ q[f'Wz{l}'].T, ks) + q[f'bz{l}']).clamp(0, 128)
            c = (qshr(rin @ q[f'Wc{l}'].T, ks) + q[f'bc{l}']).clamp(-127, 127)
        else:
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
        if use_ffn:
            if use_shift:
                prev2 = F.pad(xm[:, :-1], (0, 0, 1, 0))
                fin = (xm + qshr(q[f'mq{l}'] * (prev2 - xm), 7)).clamp(-127, 127)
            else:
                fin = xm
            if post_shift:
                g = (qshr(fin @ q[f'Wg{l}'].T, ks) + q[f'bg{l}']).clamp(0, 127)
                v = (qshr(fin @ q[f'Wv{l}'].T, ks) + q[f'bv{l}']).clamp(-127, 127)
            else:
                g = qshr((fin @ q[f'Wg{l}'].T) * q[f's_Wg{l}'] + q[f'bg{l}'], ks).clamp(0, 127)
                v = qshr((fin @ q[f'Wv{l}'].T) * q[f's_Wv{l}'] + q[f'bv{l}'], ks).clamp(-127, 127)
            fm = qshr(g * v, 7)
            if dropout > 0.0:
                fm = F.dropout(fm, p=dropout, training=True)
            if post_shift:
                o = qshr(fm @ q[f'Wo{l}'].T, ksf) + q[f'bo{l}']
            else:
                o = qshr((fm @ q[f'Wo{l}'].T) * q[f's_Wo{l}'] + q[f'bo{l}'], ksf)
            h = (xm + o).clamp(-127, 127)
        else:
            h = xm
    if post_shift:
        return qshr(h @ q['Wy'].T, ky) + q['by']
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
    p.add_argument('--dropout', type=float, default=0.25)
    p.add_argument('--spatial', action='store_true', help='multi-scale spatial receptive-field mask on W0')
    p.add_argument('--no-zero-mean', action='store_true', help='disable brightness-invariant zero-mean W0')
    p.add_argument('--no-shift', action='store_true', help='omit 1-frame shift states p/q (compact --tiny ASIC)')
    p.add_argument('--no-ffn', action='store_true', help='omit ReLU-GLU FFN (compact --tiny ASIC)')
    p.add_argument('--post-shift', action='store_true', help='post-shift 8-bit biases without s_W scales (--tiny ASIC)')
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

    tx, ty = dd.load_clips(args.train)
    vx, vy = dd.load_clips(args.valid)
    tx_t = torch.from_numpy(tx).to(device)
    ty_t = torch.from_numpy(ty.astype(np.float32)).to(device)
    vx_t = torch.from_numpy(vx.astype(np.float32)).to(device)
    vy_t = torch.from_numpy(vy.astype(np.float32)).to(device)
    zero_mae = float(vy_t.abs().mean().item())
    print(f'Loaded {len(tx):,} train / {len(vx):,} valid driving clips (zero-steer valid MAE={zero_mae:.1f} cm)', flush=True)

    consts, program, cfg = driving_net(
        args.units, args.layers, args.ffn, args.bits, args.io_bits,
        use_shift=not args.no_shift, use_ffn=not args.no_ffn, post_shift=args.post_shift,
    )
    spec = {name: s for name, (s, _) in consts.items()}
    latent = {name: t.to(device).requires_grad_() for name, (_, t) in consts.items()}
    w0_mask = build_spatial_mask(args.units).to(device) if args.spatial else None
    zero_mean = not args.no_zero_mean

    def quantized():
        return {
            name: (qweight_w0(t, spec[name], zero_mean=zero_mean, mask=w0_mask)
                   if name == 'W0' else qweight(t, spec[name]))
            for name, t in latent.items()
        }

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
        # Exposure & contrast augmentation for route invariance across daytime/dusk lighting
        contrast = torch.empty((args.batch, 1, 1), device=device).uniform_(0.60, 1.50)
        bright = torch.empty((args.batch, 1, 1), device=device).uniform_(-35.0, 35.0)
        xb = (xb * contrast + bright).round().clamp(-128.0, 127.0)

        q = quantized()
        pred = forward_fast(q, xb, cfg, dropout=args.dropout)
        mae_l = F.l1_loss(pred, yb)
        loss = mae_l + args.nmos_reg * nmos_penalty(latent, spec, q) if args.nmos_reg > 0 else mae_l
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
                p0_s = f', p0={nmos_penalty(latent, spec, q).item():.3f}' if args.nmos_reg > 0 else ''
                print(f'step {step:5d}: train {mae_l.item():.1f} cm | valid {vmae:.1f} cm (best {best_mae:.1f} cm){p0_s}', flush=True)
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
