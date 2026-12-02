"""Train a Permacast model and export it.

python train.py train.txt valid.txt model.pc

A model is a program in the format of SPEC.md whose constants are learned.
Training runs that program on floats that hold exact integers, so the exported
file computes what was trained. The reference then confirms it, bit for bit.

The program gives every byte a score. The exported model ends by choosing a
byte at random, the likeliest most often.
"""
import argparse
import math

import numpy as np
import torch
import torch.nn.functional as F

from ref import Model

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

SCALE = 256  # the loss reads the scores as logits in units of 1/SCALE
BATCH, TIME, RATE = 128, 256, 1e-2
TEMPERATURE = 0.7  # below 1, the exported model favours the likeliest bytes more

# Adding Gumbel noise to the scores and taking the largest chooses byte i with
# probability proportional to exp(y[i] / (SCALE * TEMPERATURE)).
GUMBEL = np.round(-np.log(-np.log((np.arange(256) + 0.5) / 256)) * SCALE * TEMPERATURE).astype(int)
CHOOSE = '''\
rand roll 256 8
take noise GUMBEL roll
add noisy y noise
argmax choice noisy
out choice
'''


def ste(x, y):
    """The value of y with the gradient of x."""
    return x + (y - x).detach()


def qshr(x, k):
    d = 2**k
    return ste(x / d, (x / d).floor())


def shift_for(fan_in, levels):
    """Right shift that brings a sum of fan_in products back to state scale."""
    return max(4, round(math.log2(math.sqrt(fan_in) * levels * 0.55)))


def quantize_param(p, spec):
    """Quantize a latent parameter in [-1, 1] (or [0, 1]) according to spec."""
    if spec == 'asym3':  # full 3-bit signed range [-4, 3]
        v = p * 3.5 - 0.5
        return ste(v, v.round().clamp(-4, 3))
    if isinstance(spec, tuple) and spec[0] == 'nonneg':
        return ste(p * spec[1], (p * spec[1]).round())
    return ste(p * spec, (p * spec).round())


def nmos_penalty(latent, spec, q):
    """Differentiable expected 1T NOR Mask-ROM NMOS occupancy p0 in [0, 1] for 2D weight matrices."""
    num, den = 0.0, 0
    for name, p in latent.items():
        if p.ndim != 2:
            continue
        s = spec[name]
        if s == 'asym3':
            v = p * 3.5 - 0.5
            qv = q[name]
            exact = qv.clamp(0, 2) + (-qv).clamp(0, 1) + (-qv - 2).clamp(0, 2)
            smooth = (torch.sigmoid((v - 0.5) * 2.0) + torch.sigmoid((v - 1.5) * 2.0)
                      + torch.sigmoid((-v - 0.5) * 2.0) + torch.sigmoid((-v - 2.5) * 2.0)
                      + torch.sigmoid((-v - 3.5) * 2.0))
            num = num + ste(smooth, exact).sum()
            den += 3 * p.numel()
        elif s == 'asym2':
            v = p * 1.5 - 0.5
            qv = q[name]
            exact = qv.clamp(0, 1) + (-qv).clamp(0, 2)
            smooth = (torch.sigmoid((v - 0.5) * 2.0)
                      + torch.sigmoid((-v - 0.5) * 2.0) + torch.sigmoid((-v - 1.5) * 2.0))
            num = num + ste(smooth, exact).sum()
            den += 2 * p.numel()
    return num / den if den else next(iter(latent.values())).new_zeros(())


if triton is not None:
    @triton.jit
    def _scan_fwd(Z, C, H, B, L, D, BLOCK: tl.constexpr):
        b = tl.program_id(0)
        d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = d < D
        h = tl.zeros([BLOCK], dtype=tl.float32)
        base = b * L * D + d
        for t in range(L):
            off = base + t * D
            z = tl.load(Z + off, mask=m, other=0.0)
            c = tl.load(C + off, mask=m, other=0.0)
            s = tl.floor(z * (c - h) * (1.0 / 128.0))
            h = tl.minimum(tl.maximum(h + s, -127.0), 127.0)
            tl.store(H + off, h, mask=m)

    @triton.jit
    def _scan_bwd(Z, C, H, DH, DZ, DC, B, L, D, BLOCK: tl.constexpr):
        b = tl.program_id(0)
        d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = d < D
        dh_next = tl.zeros([BLOCK], dtype=tl.float32)
        base = b * L * D + d
        for ti in range(L):
            t = L - 1 - ti
            off = base + t * D
            z = tl.load(Z + off, mask=m, other=0.0)
            c = tl.load(C + off, mask=m, other=0.0)
            h_prev = tl.load(H + off - D, mask=m & (t > 0), other=0.0)
            h_pre = h_prev + tl.floor(z * (c - h_prev) * (1.0 / 128.0))
            g = tl.load(DH + off, mask=m, other=0.0) + dh_next
            g = tl.where((h_pre >= -127.0) & (h_pre <= 127.0), g, 0.0)
            gs = g * (1.0 / 128.0)
            tl.store(DZ + off, gs * (c - h_prev), mask=m)
            tl.store(DC + off, gs * z, mask=m)
            dh_next = g - gs * z

    class _IntScan(torch.autograd.Function):
        @staticmethod
        def forward(ctx, z, c):
            z, c = z.contiguous(), c.contiguous()
            B, L, D = z.shape
            h = torch.empty_like(z)
            _scan_fwd[(B, triton.cdiv(D, 128))](z, c, h, B, L, D, BLOCK=128)
            ctx.save_for_backward(z, c, h)
            return h

        @staticmethod
        def backward(ctx, dh):
            z, c, h = ctx.saved_tensors
            dh = dh.contiguous()
            B, L, D = z.shape
            dz, dc = torch.empty_like(z), torch.empty_like(c)
            _scan_bwd[(B, triton.cdiv(D, 128))](z, c, h, dh, dz, dc, B, L, D, BLOCK=128)
            return dz, dc


STEP = {  # the operations of ref.py, on batches of vectors
    'row': lambda v, m, x: v[m][v[x]],
    'matmul': lambda v, m, a: v[a] @ v[m].T,
    'add': lambda v, a, b: v[a] + v[b],
    'sub': lambda v, a, b: v[a] - v[b],
    'mul': lambda v, a, b: v[a] * v[b],
    'shr': lambda v, a, k: ste(v[a] / 2**k, (v[a] / 2**k).floor()),
    'clamp': lambda v, a, lo, hi: v[a].clamp(lo, hi),
}


def gru(n, levels=1, loops=1, m=64):
    """A gated recurrent model with n units, whose weights are integers from
    -levels to levels. Its cell runs loops times on each byte, with the same
    weights.

    Returns its constants as {name: (scale, start)} and the program that uses
    them, which leaves the score of every byte in y. A constant is learned as
    a tensor within -1 to 1, beginning at start, and is that tensor times
    scale, rounded. Every weight begins at -1, 0 or 1, whatever the levels.
    """
    def rand(*shape):
        return torch.rand(shape) * 2 - 1

    def weights(*shape):
        return levels, rand(*shape) / levels

    k = 3 + levels.bit_length()  # the shift that brings a sum back to the range of the state
    consts = {
        'E': (127, rand(256, m)),
        'Wz': weights(n, m), 'Uz': weights(n, n), 'bz': (127 << k, torch.full((n,), 0.5)),
        'Wc': weights(n, m), 'Uc': weights(n, n), 'bc': (127 << k, torch.zeros(n)),
        'Wy': weights(256, n),
    }
    program = f'''\
in x 256
state h {n} -127 127
row e E x
matmul zx Wz e       # z: how much of each unit to replace, 0 to 128
matmul cx Wc e       # c: the candidate state
'''
    for i in range(1, loops + 1):  # each run of the cell moves the state from h to h1, h1 to h2, ...
        h = f'h{i - 1}' if i > 1 else 'h'
        program += f'''\
matmul zh{i} Uz {h}
add za{i} zx zh{i}
add zb{i} za{i} bz
shr zc{i} zb{i} {k}
clamp z{i} zc{i} 0 128
matmul ch{i} Uc {h}
add ca{i} cx ch{i}
add cb{i} ca{i} bc
shr cc{i} cb{i} {k}
clamp c{i} cc{i} -127 127
sub d{i} c{i} {h}            # h moves z/128 of the way to c
mul u{i} z{i} d{i}
shr s{i} u{i} 7
add t{i} {h} s{i}
clamp h{i} t{i} -127 127
'''
    program += f'''\
next h h{loops}
matmul y Wy h{loops}
'''
    return consts, program


def mingru(n, levels=3, layers=4, m=32, ffn=None):
    """A multi-layer diagonal gated recurrence (MinGRU) with 1-byte token shift,
    ReLU-GLU channel mixing, full 3-bit signed weights [-4, 3] (when levels=3),
    and learned 8-bit per-channel post-scales. Exports to exact SPEC.md v0."""
    ffn = ffn or n

    def rand(*shape):
        return torch.rand(shape) * 2 - 1

    def weights(*shape):
        if levels == 3:
            return 'asym3', rand(*shape) / 3.5
        return levels, rand(*shape) / levels

    ke, kd, kf = shift_for(m, levels), shift_for(n, levels), shift_for(ffn, levels)
    consts = {
        'E': (127, rand(256, m)),
        'We': weights(n, m), 'be': (127 << ke, torch.zeros(n)),
        'Wy': weights(256, n), 's_Wy': (('nonneg', 127), torch.full((256,), 64.0 / 127.0)),
        'by': (4096, torch.zeros(256)),
    }
    program = 'in x 256\n'
    for l in range(1, layers + 1):
        program += f'state h{l} {n} -127 127\nstate p{l} {n} -127 127\nstate q{l} {n} -127 127\n'
    program += f'''\
row e E x
matmul x0a We e
add x0b x0a be
shr x0c x0b {ke}
clamp x0 x0c -127 127
'''
    for l in range(1, layers + 1):
        ks, ksf = kd + 6, kf + 6
        consts.update({
            f'mp{l}': (('nonneg', 128), torch.full((n,), 0.5)),
            f'mq{l}': (('nonneg', 128), torch.full((n,), 0.5)),
            f'Wz{l}': weights(n, n), f's_Wz{l}': (('nonneg', 127), torch.full((n,), 64.0 / 127.0)),
            f'bz{l}': (127 << ks, torch.linspace(0.03, 0.85, n)),
            f'Wc{l}': weights(n, n), f's_Wc{l}': (('nonneg', 127), torch.full((n,), 64.0 / 127.0)),
            f'bc{l}': (127 << ks, torch.zeros(n)),
            f'Wg{l}': weights(ffn, n), f's_Wg{l}': (('nonneg', 127), torch.full((ffn,), 64.0 / 127.0)),
            f'bg{l}': (127 << ks, torch.zeros(ffn)),
            f'Wv{l}': weights(ffn, n), f's_Wv{l}': (('nonneg', 127), torch.full((ffn,), 64.0 / 127.0)),
            f'bv{l}': (127 << ks, torch.zeros(ffn)),
            f'Wo{l}': weights(n, ffn), f's_Wo{l}': (('nonneg', 127), torch.full((n,), 64.0 / 127.0)),
            f'bo{l}': (127 << ksf, torch.zeros(n)),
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
shr yq ys 6
add y yq by
'''
    return consts, program, (layers, ke, kd, kf)


def run_mingru(consts, x, layers, ke, kd, kf=None):
    """Exact batched execution of mingru() using the Triton IntScan kernel."""
    ks, ksf = kd + 6, (kd if kf is None else kf) + 6
    e = consts['E'][x]
    h = qshr(e @ consts['We'].T + consts['be'], ke).clamp(-127, 127)
    for l in range(1, layers + 1):
        prev = F.pad(h[:, :-1], (0, 0, 1, 0))
        rin = (h + qshr(consts[f'mp{l}'] * (prev - h), 7)).clamp(-127, 127)
        z = qshr((rin @ consts[f'Wz{l}'].T) * consts[f's_Wz{l}'] + consts[f'bz{l}'], ks).clamp(0, 128)
        c = qshr((rin @ consts[f'Wc{l}'].T) * consts[f's_Wc{l}'] + consts[f'bc{l}'], ks).clamp(-127, 127)
        s = _IntScan.apply(z, c)
        xm = (h + s).clamp(-127, 127)
        prev2 = F.pad(xm[:, :-1], (0, 0, 1, 0))
        fin = (xm + qshr(consts[f'mq{l}'] * (prev2 - xm), 7)).clamp(-127, 127)
        g = qshr((fin @ consts[f'Wg{l}'].T) * consts[f's_Wg{l}'] + consts[f'bg{l}'], ks).clamp(0, 127)
        v = qshr((fin @ consts[f'Wv{l}'].T) * consts[f's_Wv{l}'] + consts[f'bv{l}'], ks).clamp(-127, 127)
        fm = qshr(g * v, 7)
        o = qshr((fm @ consts[f'Wo{l}'].T) * consts[f's_Wo{l}'] + consts[f'bo{l}'], ksf)
        h = (xm + o).clamp(-127, 127)
    return qshr((h @ consts['Wy'].T) * consts['s_Wy'], 6) + consts['by']


def export(consts, program):
    """The text of a model, from integer constants and a program."""
    lines = ['permacast 0']
    for name, c in consts.items():
        lines.append(' '.join(map(str, ('const', name, *c.shape))))
        lines += (' '.join(map(str, row)) for row in c.reshape(-1, c.shape[-1]).tolist())
    return '\n'.join(lines) + '\n' + program


def run(model, consts, x):
    """Run a model from zero state on a batch of input sequences.

    x is (batch, time). Returns the outputs, (batch, time, size).
    """
    state = {h: x.new_zeros(len(x), len(s), dtype=torch.float) for h, s in model.state.items()}
    outs = []
    for t in range(x.shape[1]):
        v = {**consts, **state, model.input: x[:, t]}
        for name, op, args in model.code:
            v[name] = STEP[op](v, *args)
        state = {h: v[a] for h, a in model.next.items()}
        outs.append(v[model.output])
    return torch.stack(outs, 1)


def evaluate(text, data, windows=2048, device='cuda'):
    """The bits per byte of an exported model on the first windows of the data,
    each TIME bytes long and begun from zero state."""
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Model(text)
    if 'y' in model.shape and model.shape['y'] == (256,):
        stop = next(i for i, op in enumerate(model.code) if op[0] == 'y')
        model.code = model.code[:stop + 1]
        model.output = 'y'
    consts = {n: torch.tensor(c, dtype=torch.float, device=device) for n, c in model.const.items()}
    x = torch.from_numpy(data[:windows * (TIME + 1)].reshape(windows, TIME + 1).copy()).long()
    total = 0
    with torch.no_grad():
        for batch in x.split(256):
            batch = batch.to(device)
            y = run(model, consts, batch[:, :-1])
            total += F.cross_entropy(y.flatten(0, 1) / SCALE, batch[:, 1:].flatten(), reduction='sum').item()
    return total / (windows * TIME) / math.log(2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('train')
    parser.add_argument('valid')
    parser.add_argument('out')
    parser.add_argument('--arch', choices=['gru', 'mingru'], default='gru')
    parser.add_argument('--steps', type=int, default=20000)
    parser.add_argument('--units', type=int, default=512)
    parser.add_argument('--levels', type=int, default=1, help='weights are integers from -levels to levels')
    parser.add_argument('--loops', type=int, default=1, help='runs of the cell on each byte (gru)')
    parser.add_argument('--layers', type=int, default=4, help='number of layers (mingru)')
    parser.add_argument('--ffn', type=int, default=None, help='FFN width (mingru, defaults to --units)')
    parser.add_argument('--embed', type=int, default=None, help='embedding width')
    parser.add_argument('--batch', type=int, default=BATCH)
    parser.add_argument('--rate', type=float, default=RATE)
    parser.add_argument('--nmos-reg', type=float, default=0.0,
                        help='1T Mask-ROM Transistor-Deletion QAT penalty weight on expected p0')
    parser.add_argument('--wandb', action='store_true', help='log training metrics to Weights & Biases (optional)')
    parser.add_argument('--wandb-project', default='permacast')
    parser.add_argument('--wandb-entity', default=None)
    parser.add_argument('--wandb-name', default=None)
    args = parser.parse_args()

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False  # TF32 would round
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train, valid = (torch.from_numpy(np.fromfile(f, np.uint8)) for f in (args.train, args.valid))
    if args.arch == 'mingru':
        consts, program, fast_cfg = mingru(args.units, args.levels, args.layers, args.embed or 32, args.ffn)
    else:
        consts, program, fast_cfg = *gru(args.units, args.levels, args.loops, args.embed or 64), None
    spec = {name: s for name, (s, _) in consts.items()}
    latent = {name: p.to(device).requires_grad_() for name, (_, p) in consts.items()}

    def quantized():
        return {name: quantize_param(p, spec[name]) for name, p in latent.items()}

    def forward(q, x):
        if fast_cfg and triton is not None and device == 'cuda':
            return run_mingru(q, x, *fast_cfg)
        return run(model, q, x)

    def text(end, **more):
        consts = {name: c.long().cpu().numpy() for name, c in quantized().items()}
        return export({**consts, **more}, program + end)

    def loss(data, q=None):
        """Bits per byte on random windows of the data."""
        i = torch.randint(len(data) - TIME, (args.batch, 1)) + torch.arange(TIME + 1)
        x = data[i].to(device).long()
        y = forward(quantized() if q is None else q, x[:, :-1])
        return F.cross_entropy(y.flatten(0, 1) / SCALE, x[:, 1:].flatten()) / math.log(2)

    model = Model(text('out y\n'))  # checks the program before any training
    wb = None
    if args.wandb:
        import wandb
        from pathlib import Path
        wb = wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                        name=args.wandb_name or Path(args.out).stem, config=vars(args))
    optimizer = torch.optim.Adam(latent.values(), args.rate)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.rate, total_steps=max(args.steps, 1))
    for step in range(args.steps):
        q = quantized()
        bits = loss(train, q)
        total_loss = bits + args.nmos_reg * nmos_penalty(latent, spec, q) if args.nmos_reg > 0 else bits
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(latent.values(), 1.0)
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            for name, p in latent.items():
                s = spec[name]
                p.clamp_(0 if isinstance(s, tuple) and s[0] == 'nonneg' else -1, 1)
            if step % 500 == 0 or step == args.steps - 1:
                qv = quantized()
                held = sum(loss(valid, qv).item() for _ in range(10)) / 10
                p0_s = f', p0={nmos_penalty(latent, spec, qv).item():.3f}' if args.nmos_reg > 0 else ''
                print(f'step {step}: train {bits.item():.3f}, valid {held:.3f} bits per byte{p0_s}', flush=True)
                if wb is not None:
                    wb.log({'train/bpb': bits.item(), 'valid/bpb': held, 'lr': schedule.get_last_lr()[0]}, step=step)

    with open(args.out, 'w') as f:
        f.write(text(CHOOSE, GUMBEL=GUMBEL))

    # The reference must agree with the trainer on every score.
    reference = Model(open(args.out).read())
    x = valid[:1000]
    with torch.no_grad():
        trained = forward(quantized(), x[None].to(device).long())[0].long().cpu().numpy()
    for b, y in zip(x, trained):
        reference.step(int(b))
        assert (reference.values['y'] == y).all(), 'reference differs'
    print(f'{args.out}: the reference matches the trainer on {len(x)} steps')
    bpb = evaluate(open(args.out).read(), valid.numpy(), device=device)
    print(f'{bpb:.4f} bits per byte on held-out text')
    if wb is not None:
        wb.summary['held_out_bpb'] = bpb
        wb.finish()

    # What the chip writes when left alone: each output is its next input.
    reference, x, story = Model(open(args.out).read()), 0, bytearray()
    for _ in range(500):
        x = int(reference.step(x)[0])
        story.append(x)
    print(story.decode(errors='replace'))


if __name__ == '__main__':
    main()
