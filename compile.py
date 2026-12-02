"""Compile a Permacast model to Verilog.

python compile.py model.pc out [matrix lanes [vector lanes [unroll]]] [--tiny]

The circuit packs all constant matrices for matmul into one read-only memory,
packs small-depth constant vectors and (in FPGA mode) small-depth RAM slots that
are never read in the same operation into shared banks so they infer block RAM,
and shares vector memories across vectors whose lifetimes do not overlap, each
as wide as the bounds of its values require. It runs the operations of the model
in order. A vector that only elementwise operations make and read has no memory
or operation of its own: each vector lane computes it in a pipeline of
registers, one operation a tick, and the operation that reads it stores its
results as many ticks later.

With --tiny (ASIC / Tiny Tapeout mode), constants are emitted directly as
combinational logic ROMs inside permacast.v (no .hex files), and at 1x1 lanes
both a qualifying vector-input matmul (accumulated on the fly as input elements
arrive) and any output matmul + sampling + argmax tail are streamed so large
input and output vectors are never materialized in flip-flops.

Its lanes work side by side, in two kinds, each a power of two. Matrix lanes
only multiply and add: each sums a row of a matrix product, a weight a tick,
then goes on to the next while a store engine stores the sums. Vector lanes
do everything else, and are no more in number. A word of a vector holds an
element for each vector lane, and every operation takes a tick per word,
except the output, which takes a tick per element.
"""
import json
import sys
from math import prod
from pathlib import Path

import numpy as np

from ref import Model

SIGN = {'add': '+', 'sub': '-', 'mul': '*'}
ELEMENTWISE = ('add', 'sub', 'mul', 'shr', 'clamp')
VECTOR = 4  # minimum default vector lanes (up to matrix lanes)
BANK = 32   # matrix lanes per replicated control/operand bank


def vector_lanes(matrix):
    """Default vector lanes: at least 4 (up to matrix), and at least matrix // 64
    so the store engine keeps up with 64-column matrices at 512 and 1,024 lanes."""
    return max(min(matrix, VECTOR), matrix // 64)


def bits(lo, hi):
    """The width of a signed number that holds lo to hi."""
    return max(hi, -lo - 1).bit_length() + 1


def out_bytes_for(lo, hi):
    """Little-endian byte width needed to transmit a model output in [lo, hi]."""
    if (0 <= lo and hi <= 255) or (-128 <= lo and hi <= 127):
        return 1
    if (0 <= lo and hi <= 65535) or (-32768 <= lo and hi <= 32767):
        return 2
    return 4


def index(n):
    """The width of an index into n elements."""
    return max(1, (n - 1).bit_length())


def rom_func(name, data, elem_w):
    """Emit a combinational case-based logic ROM function for ASIC synthesis."""
    n_rows, cols = data.shape
    w = cols * elem_w
    ab = index(n_rows)
    mask = (1 << elem_w) - 1
    arms = []
    for idx, row in enumerate(data.tolist()):
        val = sum((v & mask) << (p * elem_w) for p, v in enumerate(row))
        arms.append(f"            {ab}'d{idx}: rom_{name} = {w}'h{val:x};")
    return (
        f'    function [{w - 1}:0] rom_{name}(input [{ab - 1}:0] addr);\n'
        f'        case (addr)\n'
        + '\n'.join(arms)
        + f"\n`ifdef SYNTHESIS\n            default: rom_{name} = {{{w}{{1'bx}}}};\n"
        + f"`else\n            default: rom_{name} = {w}'d0;\n`endif\n"
        + '        endcase\n    endfunction'
    )


def find_stream_argmax(m, size):
    """Detect a matmul -> elementwise/rand/take -> argmax cone that can be
    streamed one element at a time at 1x1 lanes without allocating length-N RAM."""
    producer = {y: (op, args) for y, op, args in m.code}
    readers = {n: set() for n in m.shape}
    for y, _, args in m.code:
        for a in args:
            if isinstance(a, str) and a in readers:
                readers[a].add(y)
    for a in m.next.values():
        readers[a].add('__next__')
    readers[m.output].add('__out__')

    for choice, op, args in m.code:
        if op != 'argmax':
            continue
        target = args[0]
        n = size[target]
        if n <= 1:
            continue
        cone, const_vecs, const_tabs = set(), set(), set()
        mat_info, rand_info = None, None
        stack, ok = [target], True
        while stack and ok:
            u = stack.pop()
            if u in cone or u in m.const:
                continue
            if u in m.state or u == m.input or size[u] != n:
                ok = False
                break
            if u in m.rand:
                if len(m.rand) != 1 or (rand_info is not None and rand_info[0] != u):
                    ok = False
                    break
                rand_info = (u, m.rand[u][1])
                cone.add(u)
                continue
            uop, uargs = producer[u]
            if uop == 'matmul':
                if mat_info is not None or size[uargs[1]] < 2:
                    ok = False
                    break
                mat_info = (u, uargs[0], uargs[1])
                cone.add(u)
            elif uop == 'take':
                tbl, idx_v = uargs
                if tbl not in m.const:
                    ok = False
                    break
                const_tabs.add(tbl)
                cone.add(u)
                stack.append(idx_v)
            elif uop in ELEMENTWISE:
                cone.add(u)
                for a in uargs:
                    if isinstance(a, str):
                        if a in m.const:
                            const_vecs.add(a)
                        else:
                            stack.append(a)
            else:
                ok = False
                break
        if not ok or mat_info is None:
            continue
        # Ensure nothing inside the cone escapes outside {cone | {choice}}.
        allowed = cone | {choice}
        if any(not readers[u].issubset(allowed) for u in cone):
            continue
        cone_ops = [(y, uop, uargs) for y, uop, uargs in m.code if y in cone and y != mat_info[0]]
        return {
            'choice': choice, 'target': target, 'N': n,
            'mat_y': mat_info[0], 'mat_w': mat_info[1], 'mat_x': mat_info[2],
            'nodes': cone, 'ops': cone_ops, 'rand': rand_info,
            'const_vecs': sorted(const_vecs), 'const_tabs': sorted(const_tabs),
        }
    return None


def find_stream_input(m, size, stream):
    """Detect a vector-input matmul y0 = W0 @ x where x has no other readers,
    so --tiny 1x1 can accumulate y0 on the fly as input elements arrive without
    materializing the length-N input vector in flip-flops."""
    x = m.input
    if not m.shape[x] or x == m.output or x in m.next.values():
        return None
    readers = [(y, op, args) for y, op, args in m.code if x in args]
    if len(readers) != 1:
        return None
    y, op, args = readers[0]
    if op != 'matmul' or args[1] != x:
        return None
    w = args[0]
    if stream and y in stream['nodes']:
        return None
    if sum(1 for _, _, uargs in m.code if w in uargs) != 1:
        return None
    R, N = size[y], size[x]
    if R > 32 or R > N:
        return None
    return {'y': y, 'w': w, 'R': R, 'N': N}


def compile(m, matrix=1, vector=None, unroll=1, tiny=False, macros=False):
    """The files of the circuit for a model, with its matrix lanes, vector lanes,
    and column unroll factor U (processing U matmul columns per tick):
    permacast.v and a .hex file per constant (mat.hex / mat0.hex+mat1.hex).
    With tiny=True, constants become combinational logic ROMs inside permacast.v
    and 1x1 models fuse qualifying input/output matmuls to avoid large RAMs.
    With macros=True, large ROMs and single-port 1RW SRAMs are emitted as clean
    external macro instances alongside permacast_macros.v and macros.json."""
    L, V, U = matrix, vector or vector_lanes(matrix), unroll
    lv = V.bit_length() - 1
    lu = U.bit_length() - 1
    assert L == 1 << L.bit_length() - 1 and V == 1 << lv and U == 1 << lu, 'lanes and unroll must be powers of two'
    assert V <= L and U <= V, 'must satisfy unroll <= vector lanes <= matrix lanes'
    assert not (tiny and U > 1), '--tiny mode requires unroll == 1'
    assert not (tiny and macros), '--tiny and --macros are mutually exclusive'
    assert not (macros and U > 1), '--macros mode requires unroll == 1'
    lvu = lv - lu
    S = L // V  # the words of a vector that the sums of the matrix lanes fill
    vec_in = bool(m.shape[m.input])
    size = {n: prod(s) for n, s in m.shape.items()}
    stream = find_stream_argmax(m, size) if (tiny and L == 1 and V == 1) else None
    sin = find_stream_input(m, size, stream) if (tiny and L == 1 and V == 1 and vec_in) else None
    in_vec = sin['y'] if sin else (m.input if vec_in else None)
    code = [(y, op, args) for y, op, args in m.code
            if not (stream and y in stream['nodes']) and not (sin and y == sin['y'])]
    active_rand = {y: v for y, v in m.rand.items() if not (stream and stream['rand'] and y == stream['rand'][0])}

    # Fuse matmul -> [mul const] -> ([shr] -> [add const] | [add const] -> [shr]) -> [clamp]
    # into the store engine: shrinks matmul destination RAM slots from accumulator width
    # (~14-19b) to output width (~8b) and eliminates separate epilogue ops/multipliers.
    mat_ep = {}  # y_final -> {'mul', 'pre_shr', 'add', 'shr', 'clamp', 'nodes'}
    c_uses = {}
    for _, op, args in code:
        for a in args:
            if isinstance(a, str):
                c_uses[a] = c_uses.get(a, 0) + 1
    c_uses[m.output] = c_uses.get(m.output, 0) + 1
    for a in m.next.values():
        c_uses[a] = c_uses.get(a, 0) + 1
    dead_idx = set()
    fused_code = []
    i_c = 0
    while i_c < len(code):
        if i_c in dead_idx:
            i_c += 1
            continue
        y, op, args = code[i_c]
        if op == 'matmul':
            cur, stage = y, 0
            ep = {'mul': None, 'pre_shr': 0, 'add': None, 'shr': 0, 'clamp': None, 'nodes': [y]}
            j_c = i_c + 1
            while j_c < len(code) and c_uses.get(cur, 0) == 1:
                if j_c in dead_idx:
                    j_c += 1
                    continue
                ny, nop, nargs = code[j_c]
                if stage <= 0 and nop == 'mul' and (
                    (nargs[0] == cur and nargs[1] in m.const) or (nargs[1] == cur and nargs[0] in m.const)
                ):
                    ep['mul'] = nargs[1] if nargs[0] == cur else nargs[0]
                    cur, stage = ny, 1
                    ep['nodes'].append(ny)
                    dead_idx.add(j_c)
                elif stage <= 1 and nop == 'shr' and nargs[0] == cur:
                    ep['pre_shr'] = min(nargs[1], 31)
                    cur, stage = ny, 2
                    ep['nodes'].append(ny)
                    dead_idx.add(j_c)
                elif stage <= 2 and nop == 'add' and (
                    (nargs[0] == cur and nargs[1] in m.const) or (nargs[1] == cur and nargs[0] in m.const)
                ):
                    ep['add'] = nargs[1] if nargs[0] == cur else nargs[0]
                    cur, stage = ny, 3
                    ep['nodes'].append(ny)
                    dead_idx.add(j_c)
                elif stage <= 3 and ep['pre_shr'] == 0 and nop == 'shr' and nargs[0] == cur:
                    ep['shr'] = min(nargs[1], 31)
                    cur, stage = ny, 4
                    ep['nodes'].append(ny)
                    dead_idx.add(j_c)
                elif stage <= 4 and nop == 'clamp' and nargs[0] == cur:
                    ep['clamp'] = (nargs[1], nargs[2])
                    cur, stage = ny, 5
                    ep['nodes'].append(ny)
                    dead_idx.add(j_c)
                else:
                    break
                j_c += 1
            if cur != y:
                mat_ep[cur] = ep
            fused_code.append((cur, 'matmul', args))
            i_c += 1
        else:
            fused_code.append((y, op, args))
            i_c += 1
    code = fused_code

    # At V == 1 (when not already using --tiny's 1x1 stream_argmax), fuse any
    # matmul[_ep] -> [add(take(const, rand))] -> argmax tail directly into the
    # store engine so large logit/sampling buffers never allocate RAM.
    mat_am, mat_am_y, mat_am_gumbel = {}, {}, None
    if V == 1 and stream is None:
        code_idx = {cy: (idx_c, cop, cargs) for idx_c, (cy, cop, cargs) in enumerate(code)}
        am_by_src = {}
        for idx_c, (cy, cop, cargs) in enumerate(code):
            if cop != 'argmax' or size[cargs[0]] <= 1 or c_uses.get(cargs[0], 0) != 1:
                continue
            src = cargs[0]
            if src in code_idx and code_idx[src][1] == 'matmul':
                am_by_src[src] = (idx_c, cy, None, set())
            elif src in code_idx and code_idx[src][1] == 'add' and len(active_rand) == 1 and mat_am_gumbel is None:
                add_idx, _, (a0, a1) = code_idx[src]
                for y_cand, n_cand in ((a0, a1), (a1, a0)):
                    if (y_cand in code_idx and code_idx[y_cand][1] == 'matmul' and c_uses.get(y_cand, 0) == 1
                            and n_cand in code_idx and code_idx[n_cand][1] == 'take' and c_uses.get(n_cand, 0) == 1):
                        tk_idx, _, (tbl, rn) = code_idx[n_cand]
                        if (tbl in m.const and rn in active_rand and c_uses.get(rn, 0) == 1
                                and size[rn] == size[src]):
                            am_by_src[y_cand] = (idx_c, cy, (rn, active_rand[rn][1], tbl, bits(*m.range[src])), {add_idx, tk_idx})
                            break
        drop_am = set()
        new_code = []
        for idx_c, (cy, cop, cargs) in enumerate(code):
            if idx_c in drop_am:
                continue
            if cop == 'matmul' and cy in am_by_src:
                am_idx, choice, ginfo, extra_drop = am_by_src[cy]
                if ginfo is not None and len(am_by_src) > 1:
                    new_code.append((cy, cop, cargs))
                    continue
                mat_am[choice] = size[cy]
                mat_am_y[choice] = cy
                if cy in mat_ep:
                    mat_ep[choice] = mat_ep.pop(cy)
                if ginfo is not None:
                    mat_am_gumbel = ginfo
                    active_rand.pop(ginfo[0])
                drop_am.add(am_idx)
                drop_am |= extra_drop
                new_code.append((choice, 'matmul', cargs))
            else:
                new_code.append((cy, cop, cargs))
        code = new_code

    def words(n, per=V):
        return -(-n // per)

    # A vector that an elementwise operation makes, and only elementwise
    # operations read, has no memory: each lane computes it where it is read.
    inline = {y for y, op, _ in code if op in ELEMENTWISE} - {*m.state, *m.next.values(), m.output}
    for y, op, args in code:
        if stream and y == stream['choice']:
            inline -= {stream['mat_x']}
        elif op not in ELEMENTWISE:
            inline -= set(args)

    # How each memory is laid out. A vector holds its elements i*V to i*V + V - 1
    # in word i. A matrix for matmul holds column j of rows g*L to g*L + L - 1 in
    # word g*cols + j. A matrix for row holds each row in words of its own. A
    # table for take holds one element per word.
    layout = {}

    def use(name, how):
        if layout.setdefault(name, how) != how:
            raise NotImplementedError(f'{name} is used in two ways')

    for y, op, args in code:
        if stream and y == stream['choice']:
            use(stream['mat_w'], 'matmul')
            use(stream['mat_x'], 'vector')
            use(y, 'vector')
            continue
        names = [a for a in args if isinstance(a, str) and (vec_in or a != m.input)]
        if op in ('row', 'matmul', 'take'):
            use(names.pop(0), {'row': 'row', 'matmul': 'matmul', 'take': 'table'}[op])
        for n in names + [y]:
            if n not in inline:
                use(n, 'vector')
    for n in [*m.state, *m.next.values(), *active_rand, m.output, *([in_vec] if in_vec else [])]:
        use(n, 'vector')

    def contents(n):
        """The words of a constant, as rows of elements."""
        c, how = m.const[n], layout[n]
        if how == 'table':
            return c.reshape(-1, 1)
        if how == 'vector':
            return np.pad(c, (0, words(len(c)) * V - len(c))).reshape(-1, V)
        rows, cols = c.shape
        if how == 'row':
            return np.pad(c, ((0, 0), (0, words(cols) * V - cols))).reshape(-1, V)
        c = np.pad(c, ((0, words(rows, L) * L - rows), (0, words(cols, U) * U - cols)))
        return c.reshape(-1, L, words(cols, U), U).transpose(0, 2, 1, 3).reshape(-1, L * U)

    const = {n: contents(n) for n in layout if n in m.const}
    depth = {n: len(const[n]) if n in const else words(size[n]) for n in layout}
    depth.update({y: words(size[y], L) * S for y, op, _ in code if op == 'matmul' and y not in mat_am})  # whole rows of sums
    width = {n: bits(*m.range[n]) for n in m.range}
    mat_ys = [mat_ep[y]['nodes'][0] if y in mat_ep else mat_am_y.get(y, y) for y, op, _ in code if op == 'matmul']
    if stream is not None:
        mat_ys.append(stream['mat_y'])
    A = max([width[y] for y in mat_ys] + [1])  # the widest sum computed in permacast_bank
    mats = [n for n in layout if layout[n] == 'matmul']
    M = max([width[n] for n in mats] + [1])  # every matrix for matmul is stored this wide
    width.update({n: M for n in mats})
    mat_offset, mat_rows = {}, 0
    for n in mats:
        mat_offset[n] = mat_rows
        mat_rows += len(const[n])
    mat_data = np.concatenate([const[n] for n in mats]) if mats else None
    mat_hex = 'mat.hex' if 'mat' not in const or layout['mat'] == 'matmul' else '0_mat.hex'
    # Split mat_m into power-of-two main bank + small tail bank when mat_rows
    # barely exceeds a power-of-two BRAM depth (avoids 2x BRAM rounding waste).
    mat_split = None
    if not tiny and not macros and mat_rows > 512:
        half = 1 << ((mat_rows - 1).bit_length() - 1)
        if 0 < mat_rows - half <= half // 4:
            mat_split = (half, mat_rows - half)

    # Pack fused store-engine epilogue constants into dedicated ROMs so draining
    # never contends with vector-lane constant banks.
    has_ep = bool(mat_ep)
    ep_mul_off, ep_add_off = {}, {}
    ep_mul_chunks, ep_add_chunks = [], []
    ep_mul_rows = ep_add_rows = 0
    EM = EA = 1
    EW = A
    if has_ep:
        for y_ep, ep in mat_ep.items():
            for nd in ep['nodes']:
                EW = max(EW, bits(*m.range[nd]))
            groups_ep = words(mat_am.get(y_ep, size[y_ep]), L)
            pad_elems = groups_ep * L
            if ep['mul'] is not None:
                c = m.const[ep['mul']]
                EM = max(EM, bits(*m.range[ep['mul']]))
                ep_mul_off[y_ep] = ep_mul_rows
                arr = np.pad(c, (0, pad_elems - len(c))).reshape(-1, V)
                ep_mul_chunks.append(arr)
                ep_mul_rows += len(arr)
            if ep['add'] is not None:
                c = m.const[ep['add']]
                EA = max(EA, bits(*m.range[ep['add']]))
                ep_add_off[y_ep] = ep_add_rows
                arr = np.pad(c, (0, pad_elems - len(c))).reshape(-1, V)
                ep_add_chunks.append(arr)
                ep_add_rows += len(arr)
    ep_mul_data = np.concatenate(ep_mul_chunks) if ep_mul_chunks else None
    ep_add_data = np.concatenate(ep_add_chunks) if ep_add_chunks else None
    EW = max(EW, A, EM, EA)
    ep_pipe = 1 if (has_ep and tiny and ep_mul_data is None) else (2 if has_ep else 0)
    has_unfused_mat = any(op == 'matmul' and y not in mat_ep for y, op, _ in code)
    ep_pshr_vals = sorted(({ep['pre_shr'] for ep in mat_ep.values()} | ({0} if has_unfused_mat else set()))) if has_ep else [0]
    ep_shr_vals = sorted(({ep['shr'] for ep in mat_ep.values()} | ({0} if has_unfused_mat else set()))) if has_ep else [0]
    ew_lo, ew_hi = -(1 << (EW - 1)), (1 << (EW - 1)) - 1
    ep_clamp_map = {}
    ep_clamp_pairs = []
    if has_ep:
        for y_ep, ep in mat_ep.items():
            if ep['clamp'] is not None:
                pair = (max(ep['clamp'][0], ew_lo), min(ep['clamp'][1], ew_hi))
                if pair not in ep_clamp_map:
                    ep_clamp_pairs.append(pair)
                    ep_clamp_map[pair] = len(ep_clamp_pairs)
                ep['cl_idx'] = ep_clamp_map[pair]
            else:
                ep['cl_idx'] = 0
    EPM_K = index(max(ep_mul_rows, 1))
    EPA_K = index(max(ep_add_rows, 1))
    EP_PS_B = index(len(ep_pshr_vals))
    EP_SH_B = index(len(ep_shr_vals))
    EP_CL_B = index(len(ep_clamp_pairs) + 1)

    # Pack non-constant vectors whose lifetimes do not overlap into shared RAM
    # slots, alias a state's next value onto the state when safe to update in
    # place, and schedule remaining next copies right after each state's last read.
    sources = {}
    for y, op, args in code:
        if stream and y == stream['choice']:
            sources[y] = {stream['mat_w'], stream['mat_x']}
            continue
        direct = {a for a in args if isinstance(a, str) and (vec_in or a != m.input)}
        sources[y] = set().union(*(sources[a] if a in inline else {a} for a in direct)) if op in ELEMENTWISE else direct
    code_by_y = {y: (op, args) for y, op, args in code}
    base_ops = [('rand', y, set()) for y in active_rand]
    base_ops += [('stream_argmax' if (stream and y == stream['choice']) else op, y, sources[y])
                 for y, op, _ in code if y not in inline]
    base_ops.append(('out', None, {m.output}))
    born = {y: i for i, (op, y, _) in enumerate(base_ops) if y is not None}
    uses = {n: [i for i, (_, _, r) in enumerate(base_ops) if n in r] for n in layout}
    op_kind = {y: op for op, y, _ in base_ops if y is not None}
    next_srcs = set(m.next.values())

    # States updated in place: h is never read after a is computed, and if a
    # reads h it does so one aligned word at a time.
    in_place, claimed = {}, set()
    for h, a in m.next.items():
        if a in m.state or a in m.const or a == in_vec or a in claimed or h in next_srcs:
            continue
        k = born[a]
        if any(u > k for u in uses[h]):
            continue
        if h in base_ops[k][2] and (macros or op_kind[a] not in (*ELEMENTWISE, 'take')):
            continue
        in_place[h] = a
        claimed.add(a)

    # Insert remaining next copies right after both h and a finish their last
    # non-next read (keeping any state read by another next at the tail). This
    # keeps h reusable while a is still needed and frees a immediately after.
    # In --tiny mode, compare early-next vs tail-next and keep fewer RAM bits.
    def _schedule_and_color(tail_all):
        insert_after, tail_nexts = {}, []
        for h, a in m.next.items():
            if h in in_place:
                continue
            if tail_all or h in next_srcs:
                tail_nexts.append(('next', h, {a}))
            else:
                pos = max([born.get(a, -1)] + uses[h] + uses[a])
                insert_after.setdefault(pos, []).append(('next', h, {a}))
        act = list(insert_after.get(-1, []))
        for i, item in enumerate(base_ops):
            act.append(item)
            act.extend(insert_after.get(i, []))
        act.extend(tail_nexts)

        P = len(act)
        b_map = {y: i for i, (op, y, _) in enumerate(act) if y is not None and op != 'next'}
        u_map = {n: [i for i, (_, _, r) in enumerate(act) if n in r] for n in layout}
        n_at = {h: i for i, (op, h, _) in enumerate(act) if op == 'next'}
        ivs = {}  # vector -> list of (start, end, is_matmul, in_place_writer)
        for h in m.state:
            segs = [(-1, max(u_map[h], default=-1), False, False)]
            if h in n_at:
                segs.append((n_at[h], P, False, False))
            ivs[h] = segs
        if in_vec:
            ivs[in_vec] = [(-1, max(u_map[in_vec], default=-1), False, False)]
        for n in [n for n, how in layout.items() if how == 'vector' and n not in m.const and n not in m.state and n != in_vec]:
            end = P if n in claimed else max(u_map[n], default=b_map[n])
            ivs[n] = [(b_map[n], end, op_kind[n] == 'matmul', op_kind[n] in (*ELEMENTWISE, 'take'))]

        def compatible(segs_a, segs_b):
            for b1, d1, mm1, ip1 in segs_a:
                for b2, d2, mm2, ip2 in segs_b:
                    if d1 < b2 or d2 < b1:
                        continue
                    if not macros and d1 == b2 and ip2 and (not mm1 or tiny):
                        continue
                    if not macros and d2 == b1 and ip1 and (not mm2 or tiny):
                        continue
                    return False
            return True

        sl_list, sl_map, sl_segs, sl_d, sl_w = [], {}, {}, {}, {}

        def assign(n, s):
            if s not in sl_segs:
                sl_list.append(s)
                sl_segs[s], sl_d[s], sl_w[s] = [], 0, 0
            sl_map[n] = s
            sl_segs[s].extend(ivs[n])
            sl_d[s] = max(sl_d[s], depth[n])
            sl_w[s] = max(sl_w[s], width[n])

        for h in m.state:
            assign(h, h)
        for h, a in in_place.items():
            assign(a, h)
        temps = [n for n in ivs if n not in sl_map]
        for n in sorted(temps, key=lambda n: (width[n], depth[n]), reverse=True):
            best, best_cost = None, depth[n] * width[n]
            for s in sl_list:
                if tiny and depth[n] == 1 and sl_d[s] > 1:
                    continue
                if macros and ((sl_w[s] <= 8) != (width[n] <= 8) or (sl_w[s] <= 4) != (width[n] <= 4)):
                    continue
                if not compatible(ivs[n], sl_segs[s]):
                    continue
                cost = max(sl_d[s], depth[n]) * max(sl_w[s], width[n]) - sl_d[s] * sl_w[s]
                if cost < best_cost:
                    best, best_cost = s, cost
            assign(n, best or n)
        return act, sl_list, sl_map, sl_d, sl_w

    if tiny and any(h not in in_place and h not in next_srcs for h in m.next):
        cand_a = _schedule_and_color(True)
        cand_b = _schedule_and_color(False)
        cost_fn = lambda c: (sum(c[3][s] * c[4][s] for s in c[1]), len(c[1]))
        active, slots, slot, s_depth, s_width = cand_b if cost_fn(cand_b) < cost_fn(cand_a) else cand_a
    else:
        active, slots, slot, s_depth, s_width = _schedule_and_color(False)

    def pack_banks(items, item_w, item_d, read_sets, byte_bucket=False):
        """Color items that are never read in the same op into depth-concatenated banks."""
        bucket = lambda w: (0 if w <= 4 else (w + 7) // 8)
        conf = {x: set() for x in items}
        for rs in read_sets:
            for x in rs:
                conf[x] |= rs - {x}
        banks, bank_w, bank_d, color = [], [], [], {}
        for x in sorted(items, key=lambda x: (item_w[x], len(conf[x]), item_d[x]), reverse=True):
            used = {color[o] for o in conf[x] if o in color}
            cands = [b for b in range(len(banks))
                     if b not in used and (not byte_bucket or bucket(bank_w[b]) == bucket(item_w[x]))]
            if cands:
                b = min(cands, key=lambda b: (bank_d[b] + item_d[x] > 512,
                                              abs(bank_w[b] - item_w[x]),
                                              bank_d[b]))
                banks[b].append(x)
                bank_w[b] = max(bank_w[b], item_w[x])
                bank_d[b] += item_d[x]
            else:
                b = len(banks)
                banks.append([x])
                bank_w.append(item_w[x])
                bank_d.append(item_d[x])
            color[x] = b
        return banks

    # Pack small-depth (<= 64 words) constant vectors never read in the same op
    # into shared ROM banks, and (in FPGA mode) pack small-depth RAM slots into
    # shared RAM banks so they infer BRAMs instead of LUTRAM/FFs without adding
    # address adders or 512-word BRAM spills to already-large memories.
    cvecs = [n for n, how in layout.items() if how == 'vector' and n in m.const]
    small_c = [n for n in cvecs if tiny or macros or depth[n] <= 64]
    big_c = [n for n in cvecs if n not in small_c]
    small_c_set = set(small_c)
    cbanks = (pack_banks(small_c, width, depth, [r & small_c_set for _, _, r in active]) if small_c else []) + [[n] for n in big_c]
    c_bank, c_off, cb_width, cb_depth = {}, {}, {}, {}
    for b, members in enumerate(cbanks):
        off = 0
        for n in members:
            c_bank[n], c_off[n] = b, off
            off += depth[n]
        cb_width[b] = max(width[n] for n in members)
        cb_depth[b] = off

    if tiny:
        rbanks = [[s] for s in slots]
    else:
        # Keep a matmul destination and the next op's destination (and in 1RW
        # --macros mode, any next-op read source) in separate RAM banks so the
        # store engine drains without write-port or 1RW port conflicts.
        small_s = [s for s in slots if macros or s_depth[s] <= 64]
        big_s = [s for s in slots if s not in small_s]
        small_s_set = set(small_s)
        r_confs = [{slot[n] for n in r if n in slot and slot[n] in small_s_set} for _, _, r in active]
        for idx, (kind, y, r) in enumerate(active):
            if macros and y in slot and slot[y] in small_s_set:
                for n in r:
                    if n in slot and slot[n] in small_s_set and slot[n] != slot[y]:
                        r_confs.append({slot[n], slot[y]})
            if kind == 'matmul' and y in slot and idx + 1 < len(active):
                ny = active[idx + 1][1]
                if ny in slot and slot[ny] != slot[y] and slot[y] in small_s_set and slot[ny] in small_s_set:
                    r_confs.append({slot[y], slot[ny]})
                if macros and slot[y] in small_s_set:
                    for nr in active[idx + 1][2]:
                        if nr in slot and slot[nr] in small_s_set and slot[nr] != slot[y]:
                            r_confs.append({slot[y], slot[nr]})
        rbanks = (pack_banks(small_s, s_width, s_depth, r_confs, byte_bucket=macros) if small_s else []) + [[s] for s in big_s]
    s_bank, s_off, rb_width, rb_depth = {}, {}, {}, {}
    for b, members in enumerate(rbanks):
        off = 0
        for s in members:
            s_bank[s], s_off[s] = b, off
            off += s_depth[s]
        rb_width[b] = max(s_width[s] for s in members)
        rb_depth[b] = off

    bid = {b: b + 1 for b in range(len(rbanks))}
    S_BITS = index(len(rbanks) + 1)
    has_multi_rbank = any(len(members) > 1 for members in rbanks)

    W = max(width[n] for n in layout)  # the widest value in memory
    TA = max([width[args[1]] for _, op, args in code if op == 'matmul'] + [1])  # widest matmul input
    X = 1 if vec_in else index(m.range[m.input][1] + 1)
    K = index(max([mat_rows] + [depth[n] for n in layout if layout[n] == 'row'] + [1]))
    RD = 1 if tiny else 2  # memory read pipeline stages (1 for tiny FF/logic ROM, 2 for FPGA BRAM)
    J_RD = f'j{RD}[{lv - 1}:0]' if lv else '0'  # the vector lane of column j at read stage
    LV = max(lv, 1)  # the width of an index into a word of a vector

    def mem(n):
        if n in slot:
            return f'r{s_bank[slot[n]]}'
        if n in c_bank:
            return f'c{c_bank[n]}'
        return n

    def stride(n):
        if n in slot:
            return rb_width[s_bank[slot[n]]]
        if n in c_bank:
            return cb_width[c_bank[n]]
        return width[n]

    def lane(n, p):
        """Element p of word d from memory n, or of the vector n the lane computes."""
        w = width[n]
        if n in mul_slot:
            return f'$signed(mp_{mul_slot[n]}[{w - 1}:0])'
        return f'v_{n}' if n in inline else f'$signed(d_{mem(n)}[{p}*{stride(n)} +: {w}])'

    # Share pipelined vector-lane multipliers across inline muls that never run
    # in the same op (each op executes exclusively while its pipeline drains).
    inline_muls = {}
    for y, op, args in code:
        if y in inline:
            ms = {y} if op == 'mul' else set()
            for a in args:
                if isinstance(a, str) and a in inline_muls:
                    ms |= inline_muls[a]
            inline_muls[y] = ms
    first = len(m.state)
    op_muls, mul_users = {}, {}
    for idx, (kind, y, _) in enumerate(active):
        if kind not in ('rand', 'out', 'next') and y in code_by_y:
            _, args = code_by_y[y]
            ms = set().union(*(inline_muls[a] for a in args if isinstance(a, str) and a in inline_muls))
            if ms:
                op_i = first + idx
                op_muls[op_i] = ms
                for name in ms:
                    mul_users.setdefault(name, []).append(op_i)
    conflicts = {y: set() for y in mul_users}
    for ms in op_muls.values():
        for y in ms:
            conflicts[y] |= ms - {y}
    mul_slot, mul_slots = {}, []
    for y in mul_users:
        used = {mul_slot[c] for c in conflicts[y] if c in mul_slot}
        s = next((i for i in range(len(mul_slots)) if i not in used), len(mul_slots))
        if s == len(mul_slots):
            mul_slots.append([])
        mul_slot[y] = s
        mul_slots[s].append(y)
    slot_cases = [[] for _ in mul_slots]
    comb_muls = []

    # Each operation of the circuit: (comment, destination, rows, columns, what it
    # reads, the result of vector lane p, the column of the last product of a
    # matrix, the ticks by which its results lag, and the elements less one in
    # the last word of a vector it draws or reads). It reads its columns one tick
    # each, then stores a word of results, or for a matrix gives its row of sums
    # to the store engine.
    ops = []

    def operation(comment, y, rows, cols, read='', result='0', end=None, late=0, tail=0):
        ops.append((comment, y, rows, cols, read, result, end, late, tail))

    # The vectors each vector lane computes, each in a register some ticks behind
    # the reads from memory, and the registers that delay a vector to meet one
    # that is later.
    computed, late, delayed = [], {}, set()
    lookups = {}  # for each table, how each take reads it

    def at(n, k):
        """Vector n in vector lane p, k ticks behind the reads from memory."""
        if k == late.get(n, 0):
            return lane(n, 'p')
        if (n, k) not in delayed:
            delayed.add((n, k))
            computed.append(f'        reg signed [{width[n] - 1}:0] l{k}_{n}; '
                            f'always @(posedge clk) l{k}_{n} <= {at(n, k - 1)};')
        return f'l{k}_{n}'

    # Build inline vector-lane expressions in dependency order first.
    for y, op, (a, *rest) in code:
        if y not in inline:
            continue
        k = max(late.get(n, 0) for n in [a, *rest])
        if op == 'mul':
            ea, eb = (a, rest[0]) if width[a] >= width[rest[0]] else (rest[0], a)
            late[y] = k if tiny else (k + 1)
            if y in mul_slot:
                slot_cases[mul_slot[y]].append((mul_users[y], at(ea, k), at(eb, k),
                                                width[ea], width[eb], width[y]))
            continue
        if op == 'shr':
            result = f'{at(a, k)} >>> {rest[0]}'
        elif op == 'clamp':
            w, e = width[a], at(a, k)
            lo, hi = (f"{w}'sh{v & (1 << w) - 1:x}"
                      for v in (max(rest[0], m.range[a][0]), min(rest[1], m.range[a][1])))
            result = f'{e} < {lo} ? {lo} : {e} > {hi} ? {hi} : {e}'
        else:
            result = f'{at(a, k)} {SIGN[op]} {at(rest[0], k)}'
        if tiny or op == 'shr':  # shr is pure wire slicing; tiny keeps all inline ops combinational
            late[y] = k
            computed.append(f'        wire signed [{width[y] - 1}:0] v_{y} = {result};')
        else:
            late[y] = k + 1
            computed.append(f'        reg signed [{width[y] - 1}:0] v_{y}; '
                            f'always @(posedge clk) v_{y} <= {result};')

    for h in m.state:
        operation(f'clear {h}', h, words(size[h]), 1)
    assert len(ops) == first
    rand_ops, stored, stream_op, emit = [], {}, None, None
    for kind, y, r in active:
        if kind == 'rand':
            n, b = active_rand[y]
            rand_ops.append(len(ops))
            operation(f'rand {y} {n} {b}', y, words(n), 1, '', f'gs[p*32 + {32 - b} +: {b}]',
                      tail=n - (words(n) - 1) * V - 1)
        elif kind == 'out':
            emit = len(ops)
            operation(f'out {m.output}', None, 1, size[m.output], f'a = j >> {lv}; t = {lane(m.output, J_RD)}; ', late=1)
        elif kind == 'next':
            a, = r
            operation(f'next {y} {a}', y, words(size[y]), 1, '', lane(a, 'p'))
        elif kind == 'stream_argmax':
            b, cols = stream['mat_x'], size[stream['mat_x']]
            read = f"base = {K}'d{mat_offset[stream['mat_w']]}; a = j >> {lv}; t = {lane(b, J_RD)}; "
            stream_op = len(ops)
            operation(f"stream_argmax {y} {stream['mat_w']} {b}", y, stream['N'], max(cols, S),
                      read, end=cols - 1, late=2)
        else:
            op, (a, *rest) = code_by_y[y]
            comment, rows = ' '.join(map(str, (op, y, a, *rest))), words(size[y])
            if op == 'row':
                operation(comment, y, rows, 1, f"base = x[{X - 1}:0] * {K}'d{rows}; ", lane(a, 'p'))
            elif op == 'matmul':  # a row of the matrix lanes takes at least the S ticks the store engine needs
                b, cols, groups = rest[0], size[rest[0]], words(mat_am.get(y, size[y]), L)
                cols_u = words(cols, U)
                if U == 1:
                    read = f"base = {K}'d{mat_offset[a]}; a = j >> {lv}; t = {lane(b, J_RD)}; "
                else:
                    addr_e = f'j >> {lvu}' if lvu else 'j'
                    grp_e = f'j2[{lvu - 1}:0] * {U}' if lvu else '0'
                    wb, st_b, mb = width[b], stride(b), mem(b)
                    t_assigns = []
                    for u in range(U):
                        p_e = f'({grp_e} + {u})' if lvu else str(u)
                        raw = f'd_{mb}[{p_e}*{st_b} +: {wb}]'
                        if TA > wb:
                            sgn = f'd_{mb}[{p_e}*{st_b} + {wb - 1}]'
                            val = f'{{{{{TA - wb}{{{sgn}}}}}, {raw}}}'
                        else:
                            val = raw
                        t_assigns.append(f'tu[{u * TA} +: {TA}] = {val};')
                    read = f"base = {K}'d{mat_offset[a]}; a = {addr_e}; {' '.join(t_assigns)} "
                stored[y] = len(ops)
                operation(comment, y, groups, max(cols_u, S), read, end=cols_u - 1, late=2 if U > 1 else 1)
            elif op == 'take':  # each vector lane reads its own copy of the table
                b, i = rest[0], min(width[rest[0]], index(size[a]))  # the index, from the low bits of an element of b
                lookups.setdefault(a, []).append(f'{len(ops)}: q_{a} <= m_{a}[d_{mem(b)}[p*{stride(b)} +: {i}]];')
                operation(comment, y, rows, 1, '', f'q_{a}', late=1)
            elif op == 'argmax':  # a word a tick, against best, the largest element so far, in ix
                n = size[a]
                read = 'a = j; ' + ''.join(f'u[{p * W} +: {W}] = {lane(a, p)}; ' for p in range(V))
                operation(comment, y, 1, words(n), read, f'better ? at{2 * V - 2} : ix', late=1 + lv,
                          tail=n - (words(n) - 1) * V - 1)
            else:  # on vectors as late as the latest it reads
                k = max(late.get(n, 0) for n in [a, *rest])
                if op == 'mul':
                    ea, eb = (a, rest[0]) if width[a] >= width[rest[0]] else (rest[0], a)
                    comb_muls.append((len(ops), at(ea, k), at(eb, k), width[ea], width[eb], width[y]))
                    operation(comment, y, rows, 1, '', 'cmp', late=k)
                elif op == 'shr':
                    operation(comment, y, rows, 1, '', f'{at(a, k)} >>> {rest[0]}', late=k)
                elif op == 'clamp':  # limits outside the bounds of a never apply
                    w, e = width[a], at(a, k)
                    lo, hi = (f"{w}'sh{v & (1 << w) - 1:x}"
                              for v in (max(rest[0], m.range[a][0]), min(rest[1], m.range[a][1])))
                    operation(comment, y, rows, 1, '', f'{e} < {lo} ? {lo} : {e} > {hi} ? {hi} : {e}', late=k)
                else:
                    operation(comment, y, rows, 1, '', f'{at(a, k)} {SIGN[op]} {at(rest[0], k)}', late=k)
    draws = ' || '.join(f'op == {i}' for i in rand_ops) or '0'
    share_tiny_mul = tiny and ep_pipe == 2 and ep_mul_data is not None and len(slot_cases) == 1
    mul_decls, mul_logic = [], []
    for s, sc in enumerate(slot_cases):
        wa, wb, wy = max(c[3] for c in sc), max(c[4] for c in sc), max(c[5] for c in sc)
        arms = [f'                {", ".join(map(str, ois))}: begin ma_{s} = {ea}; mb_{s} = {eb}; end'
                for ois, ea, eb, _, _, _ in sc]
        if share_tiny_mul and s == 0:
            swa, swb, swy = max(wa, A), max(wb, EM), max(wy, EW)
            mul_decls.append(f'        wire signed [{wy - 1}:0] mp_{s};')
            mul_logic.append(
                f'        reg signed [{wa - 1}:0] ma_{s}; reg signed [{wb - 1}:0] mb_{s};\n'
                f'        always @* begin ma_{s} = 0; mb_{s} = 0; case (op)\n'
                + '\n'.join(arms) + f'\n            endcase end\n'
                f'        wire signed [{swa - 1}:0] sm_a = (left != 0 && ep_hm) ? $signed(outs_w[{A - 1}:0]) : ma_{s};\n'
                f'        wire signed [{swb - 1}:0] sm_b = (left != 0 && ep_hm) ? $signed(ep_mul_q[{EM - 1}:0]) : mb_{s};\n'
                f'        wire signed [{swy - 1}:0] sm_p = sm_a * sm_b;\n'
                f'        assign mp_{s} = sm_p[{wy - 1}:0];\n'
                f'        assign ep_shared_p = sm_p[{EW - 1}:0];'
            )
        elif tiny:
            mul_decls.append(f'        wire signed [{wy - 1}:0] mp_{s};')
            mul_logic.append(f'        reg signed [{wa - 1}:0] ma_{s}; reg signed [{wb - 1}:0] mb_{s};\n'
                             f'        always @* begin ma_{s} = 0; mb_{s} = 0; case (op)\n'
                             + '\n'.join(arms) + f'\n            endcase end\n'
                             f'        assign mp_{s} = ma_{s} * mb_{s};')
        else:
            mul_decls.append(f'        reg signed [{wy - 1}:0] mp_{s};')
            mul_logic.append(f'        reg signed [{wa - 1}:0] ma_{s}; reg signed [{wb - 1}:0] mb_{s};\n'
                             f'        always @* begin ma_{s} = 0; mb_{s} = 0; case (op)\n'
                             + '\n'.join(arms) + f'\n            endcase end\n'
                             f'        always @(posedge clk) mp_{s} <= ma_{s} * mb_{s};')
    if comb_muls:
        wa = max(c[3] for c in comb_muls)
        wb = max(c[4] for c in comb_muls)
        wy = max(c[5] for c in comb_muls)
        arms = [f'                {oi}: begin cma = {ea}; cmb = {eb}; end'
                for oi, ea, eb, _, _, _ in comb_muls]
        mul_logic.append(f'        reg signed [{wa - 1}:0] cma; reg signed [{wb - 1}:0] cmb;\n'
                         f'        always @* begin cma = 0; cmb = 0; case (op)\n'
                         + '\n'.join(arms) + f'\n            endcase end\n'
                         f'        wire signed [{wy - 1}:0] cmp = cma * cmb;')
    computed = mul_decls + computed + mul_logic
    I_N = index(max([o[2] for o in ops] + [1]))
    J_N = index(max([o[3] for o in ops] + [V, 1]))
    O_N = index(max(list(rb_depth.values()) + [words(n, L) * S for n in mat_am.values()] + [S + 1, 1]))
    A_N = index(max(list(rb_depth.values()) + list(cb_depth.values()) + [1]))
    TW = max([TA, width[m.output]] + ([width[stream['mat_x']]] if stream is not None else []))
    D_BITS = index(max(o[7] for o in ops) + 1)
    has_rand = bool(active_rand) or bool(stream and stream['rand']) or bool(mat_am_gumbel)
    has_argmax = any(kind == 'argmax' for kind, _, _ in active)
    has_mat_am = bool(mat_am)
    need_i4 = U > 1 or (stream is not None and RD == 2)
    need_i3 = RD == 2 or (stream is not None)
    need_j2 = RD == 2 or has_argmax

    memories, reads, wires, packs, tables, fixed, wslots, cases, results = [], [], [], [], [], [], [], [], []
    macro_insts, rom_specs, sram_specs = [], [], []
    emitted_roms = set()
    mat_w = L * U * M
    if mats:
        if tiny:
            memories.append(rom_func('mat', mat_data, M))
            memories.append(f'    reg [{mat_w - 1}:0] mat_d;')
            reads.append(f'        mat_d <= rom_mat(k[{index(mat_rows) - 1}:0]);')
        elif macros:
            kb = index(mat_rows)
            memories.append(f'    wire [{mat_w - 1}:0] mat_d;')
            macro_insts.append(
                f'    permacast_rom_mat u_rom_mat (.clk(clk), .cen(!(run && mat)), .addr(k[{kb - 1}:0]), .q(mat_d));'
            )
            rom_specs.append({'name': 'permacast_rom_mat', 'hex': mat_hex, 'depth': mat_rows, 'width': mat_w, 'elem_bits': M})
        elif mat_split is not None:
            m_half, m_rem = mat_split
            kb0, kb1 = index(m_half), index(m_rem)
            h0, h1 = mat_hex.replace('.hex', '0.hex'), mat_hex.replace('.hex', '1.hex')
            memories.append(f'    reg [{mat_w - 1}:0] mat_m0 [0:{m_half - 1}], mat_q0;')
            memories.append(f'    reg [{mat_w - 1}:0] mat_m1 [0:{m_rem - 1}], mat_q1;')
            memories.append('    reg mat_hi;')
            memories.append(f'    reg [{mat_w - 1}:0] mat_d;')
            memories.append(f'    initial begin $readmemh("{h0}", mat_m0); $readmemh("{h1}", mat_m1); end')
            reads.append(
                f'        mat_q0 <= mat_m0[k[{kb0 - 1}:0]]; '
                f'mat_q1 <= mat_m1[k[{kb0}] ? k[{kb1 - 1}:0] : {kb1}\'d0]; '
                f'mat_hi <= k[{kb0}]; mat_d <= mat_hi ? mat_q1 : mat_q0;'
            )
        else:
            memories.append(f'    reg [{mat_w - 1}:0] mat_m [0:{mat_rows - 1}], mat_q, mat_d;')
            memories.append(f'    initial $readmemh("{mat_hex}", mat_m);')
            reads.append(f'        mat_q <= mat_m[k[{index(mat_rows) - 1}:0]]; mat_d <= mat_q;')
    for n, how in layout.items():
        if how == 'matmul' or n in slot or n in c_bank:
            continue
        w = width[n]
        if how == 'table':  # a copy in each vector lane (or shared logic ROM in tiny/macros mode)
            if tiny or macros:
                memories.append(rom_func(n, const[n], w))
                emitted_roms.add(n)
                lk = ' '.join(l.replace(f'm_{n}[', f'rom_{n}(').replace('];', ');') for l in lookups[n])
                tables.append(f'        reg signed [{w - 1}:0] q_{n};\n'
                              f'        always @(posedge clk) case (op) {lk} endcase')
            else:
                tables.append(f'        reg signed [{w - 1}:0] m_{n} [0:{depth[n] - 1}], q_{n};\n'
                              f'        initial $readmemh("{n}.hex", m_{n});\n'
                              f'        always @(posedge clk) case (op) {" ".join(lookups[n])} endcase')
            continue
        # 'row' constants
        if tiny:
            memories.append(rom_func(n, const[n], w))
            emitted_roms.add(n)
            memories.append(f'    reg [{V * w - 1}:0] d_{n};')
            reads.append(f'        d_{n} <= rom_{n}(k[{index(depth[n]) - 1}:0]);')
        elif macros and depth[n] * V * w <= 256:
            memories.append(rom_func(n, const[n], w))
            emitted_roms.add(n)
            memories.append(f'    reg [{V * w - 1}:0] q_{n}, d_{n};')
            reads.append(f'        q_{n} <= rom_{n}(k[{index(depth[n]) - 1}:0]); d_{n} <= q_{n};')
        elif macros:
            memories.append(f'    wire [{V * w - 1}:0] d_{n};')
            macro_insts.append(
                f'    permacast_rom_{n} u_rom_{n} (.clk(clk), .cen(!run), .addr(k[{index(depth[n]) - 1}:0]), .q(d_{n}));'
            )
            rom_specs.append({'name': f'permacast_rom_{n}', 'hex': f'{n}.hex', 'depth': depth[n], 'width': V * w, 'elem_bits': w})
        else:
            memories.append(f'    reg [{V * w - 1}:0] m_{n} [0:{depth[n] - 1}], q_{n}, d_{n};')
            memories.append(f'    initial $readmemh("{n}.hex", m_{n});')
            reads.append(f'        q_{n} <= m_{n}[k[{index(depth[n]) - 1}:0]]; d_{n} <= q_{n};')

    cb_hex = {}
    bank_base_decls, bank_base_zeros = [], []
    op_rbase = {}  # op_i -> list of base register assignments
    for b, members in enumerate(cbanks):
        bw, bd, ab = cb_width[b], cb_depth[b], index(cb_depth[b])
        bdata = np.concatenate([const[n] for n in members])
        if len(members) > 1:
            bank_base_decls.append(f'    reg [{ab - 1}:0] crb_{b};')
            bank_base_zeros.append(f'crb_{b} <= 0;')
            for idx, (_, _, r) in enumerate(active):
                for n in r:
                    if n in c_bank and c_bank[n] == b:
                        op_rbase.setdefault(first + idx, []).append(f"crb_{b} <= {ab}'d{c_off[n]};")
            addr_expr = f'crb_{b} + a[{ab - 1}:0]'
        else:
            addr_expr = f'a[{ab - 1}:0]'
        if tiny:
            memories.append(rom_func(f'c{b}', bdata, bw))
            memories.append(f'    reg [{V * bw - 1}:0] d_c{b};')
            reads.append(f'        d_c{b} <= rom_c{b}({addr_expr});')
        elif macros and bd * V * bw <= 256:
            memories.append(rom_func(f'c{b}', bdata, bw))
            memories.append(f'    reg [{V * bw - 1}:0] q_c{b}, d_c{b};')
            reads.append(f'        q_c{b} <= rom_c{b}({addr_expr}); d_c{b} <= q_c{b};')
        elif macros:
            hname = f'0_c{b}.hex'
            cb_hex[hname] = (bdata, bw)
            memories.append(f'    wire [{V * bw - 1}:0] d_c{b};')
            macro_insts.append(
                f'    permacast_rom_c{b} u_rom_c{b} (.clk(clk), .cen(!run), .addr({addr_expr}), .q(d_c{b}));'
            )
            rom_specs.append({'name': f'permacast_rom_c{b}', 'hex': hname, 'depth': bd, 'width': V * bw, 'elem_bits': bw})
        else:
            hname = f'0_c{b}.hex'
            cb_hex[hname] = (bdata, bw)
            memories.append(f'    reg [{V * bw - 1}:0] m_c{b} [0:{bd - 1}], q_c{b}, d_c{b};')
            memories.append(f'    initial $readmemh("{hname}", m_c{b});')
            reads.append(f'        q_c{b} <= m_c{b}[{addr_expr}]; d_c{b} <= q_c{b};')

    stream_block = ''
    stream_g_update = ''
    if stream is not None:
        for cn in [*stream['const_vecs'], *stream['const_tabs']]:
            if cn not in emitted_roms:
                memories.append(rom_func(cn, m.const[cn].reshape(-1, 1), width[cn]))
                emitted_roms.add(cn)
        s_ib = index(stream['N'])
        s_tw = width[stream['target']]
        s_i = f'i{RD + 2}'
        s_exprs = [f"    wire signed [{width[stream['mat_y']] - 1}:0] s_{stream['mat_y']} = $signed(outs_w[{width[stream['mat_y']] - 1}:0]);"]
        for cn in stream['const_vecs']:
            cw = width[cn]
            cab = index(len(m.const[cn]))
            s_exprs.append(f"    wire signed [{cw - 1}:0] s_{cn} = $signed(rom_{cn}({s_i}[{cab - 1}:0]));")
        if stream['rand']:
            rn, rb = stream['rand']
            rw = width[rn]
            s_exprs.append(f"    wire signed [{rw - 1}:0] s_{rn} = $signed({{{rw - rb}'d0, g1[31:{32 - rb}]}});")
            stream_g_update = f'        if (put[{RD + 2}] && op == {stream_op}) g <= g1;\n'
        for y, uop, uargs in stream['ops']:
            yw = width[y]
            if uop == 'take':
                tbl, idx_v = uargs
                ti = min(width[idx_v], index(size[tbl]))
                s_exprs.append(f"    wire signed [{yw - 1}:0] s_{y} = $signed(rom_{tbl}(s_{idx_v}[{ti - 1}:0]));")
            elif uop == 'shr':
                s_exprs.append(f"    wire signed [{yw - 1}:0] s_{y} = s_{uargs[0]} >>> {uargs[1]};")
            elif uop == 'clamp':
                aw, e = width[uargs[0]], f's_{uargs[0]}'
                lo, hi = (f"{aw}'sh{v & (1 << aw) - 1:x}"
                          for v in (max(uargs[1], m.range[uargs[0]][0]), min(uargs[2], m.range[uargs[0]][1])))
                s_exprs.append(f"    wire signed [{yw - 1}:0] s_{y} = {e} < {lo} ? {lo} : {e} > {hi} ? {hi} : {e};")
            else:
                s_exprs.append(f"    wire signed [{yw - 1}:0] s_{y} = s_{uargs[0]} {SIGN[uop]} s_{uargs[1]};")
        stream_block = (
            '    // Fused streaming argmax head (zero length-N output/sampling RAM).\n'
            + '\n'.join(s_exprs) + '\n'
            + f'    reg signed [{s_tw - 1}:0] s_best;\n'
            + f'    reg [{s_ib - 1}:0] s_ix;\n'
            + f'    wire [{s_ib - 1}:0] s_idx = {s_i}[{s_ib - 1}:0];\n'
            + f'    wire s_better = (s_idx == 0) || (s_{stream["target"]} > s_best);\n'
            + f'    wire [{s_ib - 1}:0] s_win = s_better ? s_idx : s_ix;\n'
            + '    always @(posedge clk) begin\n'
            + f'        if (put[{RD + 2}] && op == {stream_op}) begin s_best <= s_better ? s_{stream["target"]} : s_best; s_ix <= s_win; end\n'
            + '    end\n'
        )
    in_block = ''
    in_slot = slot[in_vec] if vec_in else None
    in_bank = s_bank[in_slot] if vec_in else None
    sin_writes = []
    # Check whether in_bank (when driven by sin) qualifies for circular shift-register RAM.
    in_sin_sr = False
    if vec_in and sin is not None and tiny and L == 1 and V == 1 and len(rbanks[in_bank]) == 1 and rb_depth[in_bank] > 1:
        in_mset = set(rbanks[in_bank])
        in_has_stream = stream is not None and slot[stream['choice']] in in_mset
        in_wlist = [i for i, o in enumerate(ops)
                    if o[1] in slot and slot[o[1]] in in_mset and i != stored.get(o[1]) and i != stream_op]
        in_rlist = [first + idx for idx, (_, _, r) in enumerate(active)
                    if any(n in slot and slot[n] in in_mset for n in r)]
        in_ip = [i for i in in_wlist if i in in_rlist]
        in_rd = {}
        for idx, (_, _, r) in enumerate(active):
            ds = {depth[n] for n in r if n in slot and slot[n] in in_mset}
            if len(ds) == 1:
                in_rd[first + idx] = next(iter(ds))
            elif len(ds) > 1:
                in_rd[first + idx] = -1
        in_ip_lags = {RD + ops[i][7] for i in in_ip}
        in_bd = rb_depth[in_bank]
        in_sin_sr = (
            not in_has_stream
            and all(in_rd.get(i, -1) > 0 for i in in_rlist)
            and len(in_ip_lags) <= 1
            and all(in_rd.get(i) == in_bd and (RD + ops[i][7]) in (1, 2) and in_bd > RD + ops[i][7] for i in in_ip)
        )
    if vec_in and sin is not None:
        in_n, in_r, in_w = sin['N'], sin['R'], width[m.input]
        wm = bits(*m.range[sin['w']])
        acc_w, in_sw = width[sin['y']], rb_width[in_bank]
        in_bits, in_jb = index(in_n + 1), index(in_n)
        sin_base = (rb_depth[in_bank] - in_r) if in_sin_sr else 0
        memories.append(rom_func('stream_in', m.const[sin['w']].T, wm))
        sin_lines = [
            f'    // Streaming input projection ({in_r} x {in_n}, {wm}-bit weights): accumulates directly into m_r{in_bank}.',
            f'    reg [{in_bits - 1}:0] in_idx;',
            f"    wire in_done = in_idx == {in_bits}'d{in_n};",
            '    wire in_take = ready && start;',
            f'    wire [{in_r * wm - 1}:0] sin_col = rom_stream_in(in_idx[{in_jb - 1}:0]);',
        ]
        bin_in = m.range[m.input] == (0, 1)
        if not bin_in:
            sin_lines.append(f'    wire signed [{acc_w - 1}:0] sin_x = $signed(x[{in_w - 1}:0]);')
            if wm == 3:
                sin_lines.append(f'    wire signed [{acc_w - 1}:0] sin_x3 = sin_x + (sin_x <<< 1);')
        for r_i in range(in_r):
            dst_i = sin_base + r_i
            prev_e = f"(in_idx == 0 ? {acc_w}'d0 : m_r{in_bank}[{dst_i}][{acc_w - 1}:0])"
            if bin_in:
                sin_lines.append(f'    wire signed [{acc_w - 1}:0] sin_w{r_i} = $signed(sin_col[{r_i * wm} +: {wm}]);')
                sin_lines.append(f"    wire [{acc_w - 1}:0] sin_n{r_i} = $signed({prev_e}) + (x[0] ? sin_w{r_i} : {acc_w}'sd0);")
            elif wm <= 3:
                sin_lines.append(f'    wire [{wm - 1}:0] sin_w{r_i} = sin_col[{r_i * wm} +: {wm}];')
                if wm == 1:
                    sin_lines.append(f"    wire [{acc_w - 1}:0] sin_t{r_i} = sin_w{r_i}[0] ? ~sin_x : {acc_w}'d0;")
                    sub_b = f'sin_w{r_i}[0]'
                elif wm == 2:
                    sin_lines.append(f"    wire signed [{acc_w - 1}:0] sin_m{r_i} = sin_w{r_i}[0] ? sin_x : (sin_w{r_i}[1] ? (sin_x <<< 1) : {acc_w}'sd0);")
                    sin_lines.append(f'    wire [{acc_w - 1}:0] sin_t{r_i} = sin_w{r_i}[1] ? ~sin_m{r_i} : sin_m{r_i};')
                    sub_b = f'sin_w{r_i}[1]'
                else:
                    sin_lines.append(
                        f"    wire signed [{acc_w - 1}:0] sin_m{r_i} = sin_w{r_i}[1:0] == 2'd0 ? (sin_w{r_i}[2] ? (sin_x <<< 2) : {acc_w}'sd0) : "
                        f"sin_w{r_i}[1:0] == (sin_w{r_i}[2] ? 2'd3 : 2'd1) ? sin_x : sin_w{r_i}[1:0] == 2'd2 ? (sin_x <<< 1) : sin_x3;"
                    )
                    sin_lines.append(f'    wire [{acc_w - 1}:0] sin_t{r_i} = sin_w{r_i}[2] ? ~sin_m{r_i} : sin_m{r_i};')
                    sub_b = f'sin_w{r_i}[2]'
                sin_lines.append(f'    wire [{acc_w}:0] sin_s{r_i} = {{{prev_e}, {sub_b}}} + {{sin_t{r_i}, {sub_b}}};')
                sin_lines.append(f'    wire [{acc_w - 1}:0] sin_n{r_i} = sin_s{r_i}[{acc_w}:1];')
            else:
                sin_lines.append(
                    f'    wire [{acc_w - 1}:0] sin_n{r_i} = $signed({prev_e}) + $signed(sin_col[{r_i * wm} +: {wm}]) * sin_x;'
                )
            val_e = f"{{{{{in_sw - acc_w}{{sin_n{r_i}[{acc_w - 1}]}}}}, sin_n{r_i}}}" if in_sw > acc_w else f'sin_n{r_i}'
            sin_writes.append(f'm_r{in_bank}[{dst_i}] <= {val_e};')
        sin_lines += [
            '    always @(posedge clk) begin',
            '        if (rst) in_idx <= 0;',
            '        else if (in_take) in_idx <= in_idx + 1;',
            f'        else if (v == 0 && op1 == op && op == {first} && in_done && !store_wbusy) in_idx <= 0;',
            '    end',
        ]
        in_block = '\n'.join(sin_lines) + '\n'
    elif vec_in:
        in_n, in_w, in_sw, in_sd = size[m.input], width[m.input], rb_width[in_bank], rb_depth[in_bank]
        in_off = s_off[in_slot]
        in_bits, in_ab = index(in_n + 1), index(in_sd)
        in_val = (f'{{{{{in_sw - in_w}{{x[{in_w - 1}]}}}}, x[{in_w - 1}:0]}}'
                  if in_sw > in_w else f'x[{in_sw - 1}:0]')
        def _in_addr(src):
            base = f'{{{{{in_ab - in_bits}{{1\'b0}}}}, {src}}}' if in_ab > in_bits else f'{src}[{in_ab - 1}:0]'
            return f"{base} + {in_ab}'d{in_off}" if in_off else base
        if V == 1:
            in_pack = (
                f'    wire [{in_sw - 1}:0] in_word = {in_val};\n'
                f'    wire in_we = in_take;\n'
                f'    wire [{in_ab - 1}:0] in_wa = {_in_addr("in_idx")};\n'
                f'    always @(posedge clk) begin\n'
                f'        if (rst) in_idx <= 0;\n'
                f'        else if (in_take) in_idx <= in_idx + 1;\n'
                f'        else if (v == 0 && op1 == op && op == {first} && in_done && !store_wbusy) in_idx <= 0;\n'
                f'    end\n'
            )
        else:
            lanes_in = ', '.join(
                f"(in_idx[{lv - 1}:0] == {lv}'d{p} ? in_val : in_buf[{p * in_sw} +: {in_sw}])"
                for p in reversed(range(V))
            )
            in_pack = (
                f'    wire [{in_sw - 1}:0] in_val = {in_val};\n'
                f'    reg [{V * in_sw - 1}:0] in_buf;\n'
                f'    wire [{V * in_sw - 1}:0] in_word = {{{lanes_in}}};\n'
                f"    wire in_we = in_take && (in_idx[{lv - 1}:0] == {lv}'d{V - 1} || in_last);\n"
                f'    wire [{in_bits - 1}:0] in_widx = in_idx >> {lv};\n'
                f'    wire [{in_ab - 1}:0] in_wa = {_in_addr("in_widx")};\n'
                f'    always @(posedge clk) begin\n'
                f'        if (rst) begin in_idx <= 0; in_buf <= 0; end\n'
                f'        else if (in_take) begin in_idx <= in_idx + 1; in_buf <= in_word; end\n'
                f'        else if (v == 0 && op1 == op && op == {first} && in_done && !store_wbusy) in_idx <= 0;\n'
                f'    end\n'
            )
        in_block = (
            f'    // Serial loader for vector input ({in_n} elements, 1 per cycle while ready && start).\n'
            f'    reg [{in_bits - 1}:0] in_idx;\n'
            f"    wire in_done = in_idx == {in_bits}'d{in_n};\n"
            f"    wire in_last = in_idx == {in_bits}'d{in_n - 1};\n"
            f'    wire in_take = ready && start;\n'
            + in_pack
        )
    if has_multi_rbank:
        bank_base_decls.append(f'    reg [{O_N - 1}:0] wbase;')
        bank_base_zeros.append('wbase <= 0;')
    slot_depths = {}
    for n, s in slot.items():
        slot_depths.setdefault(s, set()).add(depth[n])
    sr_decls = []
    for b, members in enumerate(rbanks):
        bw, bd, ab = rb_width[b], rb_depth[b], index(rb_depth[b])
        mset = set(members)
        has_mat = any(slot[y] in mset for y in stored)
        has_stream = stream is not None and slot[stream['choice']] in mset
        writers_list = [i for i, o in enumerate(ops)
                        if o[1] in slot and slot[o[1]] in mset and i != stored.get(o[1]) and i != stream_op]
        readers_list = [first + idx for idx, (_, _, r) in enumerate(active)
                        if any(n in slot and slot[n] in mset for n in r)]
        ip_ops = [i for i in writers_list if i in readers_list]
        non_ip_writers = [i for i in writers_list if i not in readers_list]
        # For --tiny sequential RAMs (L=1, V=1), support both uniform depth D and
        # sub-length vectors d <= D (written at tail, read/rotated from tap D - d).
        op_read_depth = {}
        for idx, (_, _, r) in enumerate(active):
            ds = {depth[n] for n in r if n in slot and slot[n] in mset}
            if len(ds) == 1:
                op_read_depth[first + idx] = next(iter(ds))
            elif len(ds) > 1:
                op_read_depth[first + idx] = -1  # conflict: two different depths in same op
        ip_lags = {RD + ops[i][7] for i in ip_ops}
        ip_ok = all(
            op_read_depth.get(i) == bd and (RD + ops[i][7]) in (1, 2) and bd > RD + ops[i][7]
            for i in ip_ops
        )
        is_sr = (
            tiny and L == 1 and V == 1 and len(members) == 1 and bd > 1
            and (b != in_bank or in_sin_sr) and not has_stream
            and all(op_read_depth.get(i, -1) > 0 for i in readers_list)
            and len(ip_lags) <= 1 and ip_ok
        )
        if is_sr:
            sr_mat_ip = has_mat and any(
                i in readers_list and ops[i][1] in slot and slot[ops[i][1]] in mset and stored.get(ops[i][1]) == i
                for i in range(len(ops))
            )
            sr_alias_d = (not ip_ops) and (not sr_mat_ip) and (not (has_mat and ep_pipe == 2 and any(
                i in readers_list and i > 0 and ops[i - 1][1] in slot and slot[ops[i - 1][1]] in mset
                for i in range(len(ops))
            )))
            distinct_rds = sorted({op_read_depth[i] for i in readers_list}) if readers_list else [bd]
            if len(distinct_rds) == 1:
                tap_expr = f'm_r{b}[{bd - distinct_rds[0]}]'
            else:
                tap_arms = []
                for rd_len in distinct_rds[1:]:
                    ops_for_len = ' || '.join(f'op == {i}' for i in readers_list if op_read_depth[i] == rd_len)
                    tap_arms.append(f'({ops_for_len}) ? m_r{b}[{bd - rd_len}] : ')
                tap_expr = ''.join(tap_arms) + f'm_r{b}[{bd - distinct_rds[0]}]'
            sr_decls.append(f'    wire [{bw - 1}:0] sr_hd_{b} = {tap_expr};')
            if sr_alias_d:
                memories.append(f'    reg [{bw - 1}:0] m_r{b} [0:{bd - 1}];')
                sr_decls.append(f'    wire [{bw - 1}:0] d_r{b} = m_r{b}[{bd - 1}];')
            else:
                memories.append(f'    reg [{bw - 1}:0] m_r{b} [0:{bd - 1}], d_r{b};')
                reads.append(f'        d_r{b} <= sr_hd_{b};')
            if writers_list:
                sr_decls.append(f'    wire [{bw - 1}:0] r_r{b};')
                packs.append(f'        assign r_r{b} = r[{bw - 1}:0];')
            r_cond = ' || '.join(f'op == {i}' for i in readers_list)
            sr_r = f'run && ({r_cond})' if r_cond else '1\'b0'
            mat_we_cond, mat_wval = '1\'b0', f"{bw}'d0"
            if has_mat:
                if ep_pipe == 2:
                    mat_we_cond = f'e1_v && e1_dest == {bid[b]}'
                    mat_wval = f'e2_out[{bw - 1}:0]' if bw <= EW else f'{{{{{bw - EW}{{e2_out[{EW - 1}]}}}}, e2_out[{EW - 1}:0]}}'
                elif ep_pipe == 1:
                    mat_we_cond = f'left != 0 && dest == {bid[b]}'
                    mat_wval = f'e2_out[{bw - 1}:0]' if bw <= EW else f'{{{{{bw - EW}{{e2_out[{EW - 1}]}}}}, e2_out[{EW - 1}:0]}}'
                else:
                    mat_we_cond = f'left != 0 && dest == {bid[b]}'
                    mat_wval = f'outs_w[{bw - 1}:0]' if bw <= A else f"{{{bw - A}'d0, outs_w[{A - 1}:0]}}"
            non_ip_cond = ' || '.join(f'op == {i}' for i in non_ip_writers)
            sr_nw = f'put[{RD} + deep] && ({non_ip_cond})' if non_ip_cond else '1\'b0'
            sr_decls.append(f'    wire sr_r_{b} = {sr_r};')
            sr_decls.append(f'    wire sr_mw_{b} = {mat_we_cond};')
            sr_decls.append(f'    wire sr_nw_{b} = {sr_nw};')
            sr_decls.append(f'    wire sr_sh_{b} = sr_r_{b} || sr_mw_{b} || sr_nw_{b};')
            sr_decls.append(f'    wire [{bw - 1}:0] sr_in_{b} = sr_mw_{b} ? {mat_wval} : (sr_nw_{b} ? {"r_r" + str(b) if non_ip_writers else f"{bw}\x27d0"} : sr_hd_{b});')
            shift_lines = []
            if b == in_bank and in_sin_sr:
                shift_lines.append(f'        if (in_take) begin {" ".join(sin_writes)} end else if (sr_sh_{b}) begin')
            else:
                shift_lines.append(f'        if (sr_sh_{b}) begin')
            shift_lines += [
                f'            for (sr_k = 0; sr_k < {bd - 1}; sr_k = sr_k + 1) m_r{b}[sr_k] <= m_r{b}[sr_k + 1];',
                f'            m_r{b}[{bd - 1}] <= sr_in_{b};',
                '        end',
            ]
            if ip_ops:
                ip_cond = ' || '.join(f'op == {i}' for i in ip_ops)
                lg = next(iter(ip_lags))
                sr_decls.append(f'    wire sr_ip_{b} = put[{RD} + deep] && ({ip_cond});')
                if lg == 1:
                    shift_lines.append(f'        if (sr_ip_{b}) begin if (sr_r_{b}) m_r{b}[{bd - 2}] <= r_r{b}; else m_r{b}[{bd - 1}] <= r_r{b}; end')
                else:
                    shift_lines.append(f'        if (sr_ip_{b}) begin if (sr_r_{b}) m_r{b}[{bd - 3}] <= r_r{b}; else if (v[1]) m_r{b}[{bd - 2}] <= r_r{b}; else m_r{b}[{bd - 1}] <= r_r{b}; end')
            reads.extend(shift_lines)
            continue
        if len(members) > 1:
            bank_base_decls.append(f'    reg [{ab - 1}:0] rrb_{b};')
            bank_base_zeros.append(f'rrb_{b} <= 0;')
            for idx, (_, _, r) in enumerate(active):
                for n in r:
                    if n in slot and slot[n] in mset:
                        op_rbase.setdefault(first + idx, []).append(f"rrb_{b} <= {ab}'d{s_off[slot[n]]};")
            addr_expr = f'rrb_{b} + a[{ab - 1}:0]'
        else:
            addr_expr = f'a[{ab - 1}:0]'
        if tiny:
            memories.append(f'    reg [{V * bw - 1}:0] m_r{b} [0:{bd - 1}], d_r{b};')
            reads.append(f'        d_r{b} <= m_r{b}[{addr_expr}];')
        elif macros and bd * V * bw > 64:
            memories.append(f'    wire [{V * bw - 1}:0] q_r{b};')
            memories.append(f'    reg [{V * bw - 1}:0] d_r{b};')
            reads.append(f'        d_r{b} <= q_r{b};')
        else:
            memories.append(f'    reg [{V * bw - 1}:0] m_r{b} [0:{bd - 1}], q_r{b}, d_r{b};')
            reads.append(f'        q_r{b} <= m_r{b}[{addr_expr}]; d_r{b} <= q_r{b};')
        writers = ' || '.join(f'op == {i}' for i in writers_list)
        has_mat_norm = any(slot[y] in mset and y not in mat_am for y in stored)
        has_mat_am_b = any(slot[y] in mset and y in mat_am for y in stored)
        use_sram_macro = macros and bd * V * bw > 64
        if writers:
            wires.append(f'    wire [{V * bw - 1}:0] r_r{b};')
            packs.append(f'        assign r_r{b}[p*{bw} +: {bw}] = r[{bw - 1}:0];')
        if use_sram_macro:
            we_terms, wa_expr, wd_expr = [], f"{ab}'d0", f"{V * bw}'d0"
            if has_mat_norm:
                if ep_pipe == 2:
                    elem = lambda p: f'e2_out[{p * EW} +: {bw}]' if bw <= EW else f'{{{{{bw - EW}{{e2_out[{p * EW + EW - 1}]}}}}, e2_out[{p * EW} +: {EW}]}}'
                    packed = '{' + ', '.join(elem(p) for p in reversed(range(V))) + '}'
                    c_m = f'(e1_v && e1_dest == {bid[b]}' + (' && !e1_am)' if has_mat_am else ')')
                    we_terms.append((c_m, f'e1_oa[{ab - 1}:0]', packed))
                elif ep_pipe == 1:
                    elem = lambda p: f'e2_out[{p * EW} +: {bw}]' if bw <= EW else f'{{{{{bw - EW}{{e2_out[{p * EW + EW - 1}]}}}}, e2_out[{p * EW} +: {EW}]}}'
                    packed = '{' + ', '.join(elem(p) for p in reversed(range(V))) + '}'
                    c_m = f'(left != 0 && dest == {bid[b]}' + (' && !ep_am)' if has_mat_am else ')')
                    we_terms.append((c_m, f'oa[{ab - 1}:0]', packed))
                else:
                    elem = lambda p: f'outs_w[{p * A} +: {bw}]' if bw <= A else f"{{{bw - A}'d0, outs_w[{p * A} +: {A}]}}"
                    packed = '{' + ', '.join(elem(p) for p in reversed(range(V))) + '}'
                    c_m = f'(left != 0 && dest == {bid[b]}' + (' && !ep_am)' if has_mat_am else ')')
                    we_terms.append((c_m, f'oa[{ab - 1}:0]', packed))
            if has_mat_am_b:
                am_d_c = f'am_ok && {"e1_dest" if ep_pipe == 2 else "dest"} == {bid[b]}'
                am_val_b = f"{{{bw - O_N}'d0, am_win}}" if bw > O_N else f'am_win[{bw - 1}:0]'
                am_wa_b = f'{"e1_am_wa" if ep_pipe == 2 else "ep_am_wa"}[{ab - 1}:0]' if has_multi_rbank else f"{ab}'d0"
                we_terms.append((f'({am_d_c})', am_wa_b, am_val_b))
            if writers:
                we_terms.append((f'(put[{RD} + deep] && ({writers}))', f'o[{ab - 1}:0]', f'r_r{b}'))
            if b == in_bank:
                we_terms.append(('in_we', 'in_wa', 'in_word'))
            we_expr = ' || '.join(c for c, _, _ in we_terms) if we_terms else "1'b0"
            for c, wa, wd in reversed(we_terms):
                wa_expr = f'({c}) ? ({wa}) : ({wa_expr})'
                wd_expr = f'({c}) ? ({wd}) : ({wd_expr})'
            r_cond_b = ' || '.join(f'op == {i}' for i in readers_list)
            re_expr = f'run && ({r_cond_b})' if r_cond_b else "1'b0"
            macro_insts.append(
                f'    wire ram_we_{b} = {we_expr};\n'
                f'    wire ram_re_{b} = {re_expr};\n'
                f'    wire [{ab - 1}:0] ram_addr_{b} = ram_we_{b} ? ({wa_expr}) : ({addr_expr});\n'
                f'    wire [{V * bw - 1}:0] ram_d_{b} = {wd_expr};\n'
                f'    permacast_sram #(.DEPTH({bd}), .WIDTH({V * bw}), .ID({b})) u_ram_r{b} (\n'
                f'        .clk(clk), .rst(rst), .cen(rst || !(ram_re_{b} || ram_we_{b})), .we(ram_we_{b}),\n'
                f'        .addr(ram_addr_{b}), .d(ram_d_{b}), .q(q_r{b})\n'
                f'    );'
            )
            sram_specs.append({'name': f'u_ram_r{b}', 'id': b, 'depth': bd, 'width': V * bw})
        else:
            did_w = False
            if has_mat_norm:
                if ep_pipe == 2:
                    elem = lambda p: f'e2_out[{p * EW} +: {bw}]' if bw <= EW else f'{{{{{bw - EW}{{e2_out[{p * EW + EW - 1}]}}}}, e2_out[{p * EW} +: {EW}]}}'
                    packed = ', '.join(elem(p) for p in reversed(range(V)))
                    am_g = ' && !e1_am' if has_mat_am else ''
                    reads.append(f'        if (e1_v && e1_dest == {bid[b]}{am_g}) m_r{b}[e1_oa[{ab - 1}:0]] <= {{{packed}}};')
                elif ep_pipe == 1:
                    elem = lambda p: f'e2_out[{p * EW} +: {bw}]' if bw <= EW else f'{{{{{bw - EW}{{e2_out[{p * EW + EW - 1}]}}}}, e2_out[{p * EW} +: {EW}]}}'
                    packed = ', '.join(elem(p) for p in reversed(range(V)))
                    am_g = ' && !ep_am' if has_mat_am else ''
                    reads.append(f'        if (left != 0 && dest == {bid[b]}{am_g}) m_r{b}[oa[{ab - 1}:0]] <= {{{packed}}};')
                else:
                    elem = lambda p: f'outs_w[{p * A} +: {bw}]' if bw <= A else f"{{{bw - A}'d0, outs_w[{p * A} +: {A}]}}"
                    packed = ', '.join(elem(p) for p in reversed(range(V)))
                    am_g = ' && !ep_am' if has_mat_am else ''
                    reads.append(f'        if (left != 0 && dest == {bid[b]}{am_g}) m_r{b}[oa[{ab - 1}:0]] <= {{{packed}}};')
                did_w = True
            if has_mat_am_b:
                prefix = 'else ' if did_w else ''
                am_d_c = f'am_ok && {"e1_dest" if ep_pipe == 2 else "dest"} == {bid[b]}'
                am_val_b = f"{{{bw - O_N}'d0, am_win}}" if bw > O_N else f'am_win[{bw - 1}:0]'
                am_wa_b = f'{"e1_am_wa" if ep_pipe == 2 else "ep_am_wa"}[{ab - 1}:0]' if has_multi_rbank else f"{ab}'d0"
                reads.append(f'        {prefix}if ({am_d_c}) m_r{b}[{am_wa_b}] <= {am_val_b};')
                did_w = True
            if has_stream:
                prefix = 'else ' if did_w else ''
                s_ib = index(stream['N'])
                pad = f"{bw - s_ib}'d0, " if bw > s_ib else ''
                val_expr = f'{{{pad}s_win}}' if bw > s_ib else f's_win[{bw - 1}:0]'
                st_off = s_off[slot[stream['choice']]]
                reads.append(f'        {prefix}if (put[{RD + 2}] && op == {stream_op}) m_r{b}[{ab}\'d{st_off}] <= {val_expr};')
                did_w = True
            if writers:
                prefix = 'else ' if did_w else ''
                reads.append(f'        {prefix}if (put[{RD} + deep] && ({writers})) m_r{b}[o[{ab - 1}:0]] <= r_r{b};')
                did_w = True
            if b == in_bank:
                prefix = 'else ' if did_w else ''
                if sin is not None:
                    reads.append(f'        {prefix}if (in_take) begin {" ".join(sin_writes)} end')
                else:
                    reads.append(f'        {prefix}if (in_we) m_r{b}[in_wa] <= in_word;')
    T = RD + max(o[7] for o in ops)  # the stage of the latest result
    for i, (comment, y, rows, cols, read, result, end, lag, tail) in enumerate(ops):
        extra = (' '.join(op_rbase[i]) + ' ') if i in op_rbase else ''
        if has_ep and y in mat_ep and i == stored.get(y):
            ep = mat_ep[y]
            ep_bits = []
            if ep['mul'] is not None:
                ep_bits.append(f"op_ep_hm <= 1; op_ep_mb <= {EPM_K}'d{ep_mul_off[y]};")
            if ep['add'] is not None:
                ep_bits.append(f"op_ep_ha <= 1; op_ep_ab <= {EPA_K}'d{ep_add_off[y]};")
            if len(ep_pshr_vals) > 1:
                ep_bits.append(f"op_ep_ps <= {EP_PS_B}'d{ep_pshr_vals.index(ep['pre_shr'])};")
            if len(ep_shr_vals) > 1:
                ep_bits.append(f"op_ep_sh <= {EP_SH_B}'d{ep_shr_vals.index(ep['shr'])};")
            if ep['cl_idx']:
                ep_bits.append(f"op_ep_cl <= {EP_CL_B}'d{ep['cl_idx']};")
            extra += ' '.join(ep_bits) + (' ' if ep_bits else '')
        elif has_ep and i in stored.values():
            ep_bits = []
            if len(ep_pshr_vals) > 1 and ep_pshr_vals[0] != 0:
                ep_bits.append(f"op_ep_ps <= {EP_PS_B}'d{ep_pshr_vals.index(0)};")
            if len(ep_shr_vals) > 1 and ep_shr_vals[0] != 0:
                ep_bits.append(f"op_ep_sh <= {EP_SH_B}'d{ep_shr_vals.index(0)};")
            extra += ' '.join(ep_bits) + (' ' if ep_bits else '')
        if has_mat_am and y in mat_am and i == stored.get(y):
            extra += f"op_ep_am <= 1; op_am_n <= {O_N}'d{mat_am[y]}; "
        fixed.append(f"            {i}: begin imax <= {I_N}'d{rows - 1}; jmax <= {J_N}'d{cols - 1}; "
                     + ('' if end is None else f"jend <= {J_N}'d{end}; mat <= 1; ")
                     + (f"deep <= {D_BITS}'d{lag}; " if lag else '') + (f"tail <= {LV}'d{tail}; " if tail else '')
                     + extra + f'end  // {comment}')
        if y in slot:
            wb_asgn = f" wbase <= {O_N}'d{s_off[slot[y]]};" if (has_multi_rbank and s_off[slot[y]]) else ''
            wslots.append(f"            {i}: begin wslot <= {S_BITS}'d{bid[s_bank[slot[y]]]};{wb_asgn} end")
        if read:
            cases.append(f'            {i}: begin {read}end')
        if result != '0':
            results.append(f'                {i}: r = {result};')
    # Matrix lanes are grouped into banks of B lanes in a keep_hierarchy
    # submodule so replicated operand/control registers stay unmerged and
    # fanout stays O(1) at 512 and 1,024 lanes.
    B = min(L, BANK)
    G = L // B
    P_PROD = min(32, TA + M)
    P_SUM = min(32, P_PROD + lu)
    if U == 1:
        TA_MAT = max([TA] + ([width[stream['mat_x']]] if stream is not None else []))
        BT_W = min(A, TA_MAT)
        BT3_W = min(A, TA_MAT + 2)
        bt_ext = f'{{{{{A - BT_W}{{bt3[{BT_W - 1}]}}}}, bt3}}' if A > BT_W else 'bt3'
        bt3x_ext = f'{{{{{A - BT3_W}{{bt3x[{BT3_W - 1}]}}}}, bt3x}}' if A > BT3_W else 'bt3x'
        if M <= 3:
            if M == 1:
                mag_line = f"        wire [{A - 1}:0] term = w[0] ? ~({bt_ext}) : {A}'d0;"
                sub = 'w[0]'
            elif M == 2:
                mag_line = (f"        wire signed [{A - 1}:0] mag = w[0] ? $signed(bt3) : (w[1] ? ($signed({bt_ext}) <<< 1) : {A}'sd0);\n"
                            f'        wire [{A - 1}:0] term = w[1] ? ~mag : mag;')
                sub = 'w[1]'
            else:
                mag_line = (f"        wire signed [{A - 1}:0] mag = w[1:0] == 2'd0 ? (w[2] ? ($signed({bt_ext}) <<< 2) : {A}'sd0) : "
                            f"w[1:0] == (w[2] ? 2'd3 : 2'd1) ? $signed(bt3) : w[1:0] == 2'd2 ? ($signed({bt_ext}) <<< 1) : $signed({bt3x_ext});\n"
                            f'        wire [{A - 1}:0] term = w[2] ? ~mag : mag;')
                sub = 'w[2]'
            mac_body = (f'{mag_line}\n'
                        f"        wire [{A - 1}:0] acc = bzero3 ? {A}'d0 : b_accs[p*{A} +: {A}];\n"
                        f'        wire [{A}:0] sum = {{acc, {sub}}} + {{term, {sub}}};\n'
                        f'        assign b_sums[p*{A} +: {A}] = sum[{A}:1];')
        else:
            acc_expr = f"(bzero3 ? {A}'sd0 : $signed(b_accs[p*{A} +: {A}]))"
            mac_body = f'        assign b_sums[p*{A} +: {A}] = {acc_expr} + $signed(w) * bt3;'
        ta3_wire = f'    wire signed [{BT3_W - 1}:0] ta3 = ta + (ta <<< 1);\n' if M == 3 else ''
        ta3_port = f'    input signed [{BT3_W - 1}:0] ta3,\n' if M == 3 else ''
        ta3_arg = ' ta3,' if M == 3 else ''
        bt3x_decl = f'    reg signed [{BT3_W - 1}:0] bt3x;\n' if M == 3 else ''
        bt3x_assign = ' bt3x <= ta3;' if M == 3 else ''
        if S == 1:
            bank_module = f'''(* keep_hierarchy *)
module permacast_bank (
    input clk, rst, zero2, keep2, v2, put2, shift_next,
    input signed [{BT_W - 1}:0] ta,
{ta3_port}    input [{B * M - 1}:0] bw3,
    input [{B * A - 1}:0] shift_in,
    output [{B * A - 1}:0] b_outs
);
    reg signed [{BT_W - 1}:0] bt3;
{bt3x_decl}    reg bzero3, bkeep3, bv3;
    reg [{B * A - 1}:0] b_accs;
    wire [{B * A - 1}:0] b_sums;
    wire [{B * A - 1}:0] b_full = bkeep3 ? b_accs : b_sums;
    assign b_outs = b_accs;
    genvar p;
    generate for (p = 0; p < {B}; p = p + 1) begin : mac
        wire [{M - 1}:0] w = bw3[p*{M} +: {M}];
{mac_body}
    end endgenerate
    always @(posedge clk) begin
        bt3 <= ta;{bt3x_assign}
        bzero3 <= zero2; bkeep3 <= keep2; bv3 <= v2;
        if (bv3) b_accs <= b_full;
        if (rst) bv3 <= 0;
    end
endmodule'''
        else:
            bank_module = f'''(* keep_hierarchy *)
module permacast_bank (
    input clk, rst, zero2, keep2, v2, put2, shift_next,
    input signed [{BT_W - 1}:0] ta,
{ta3_port}    input [{B * M - 1}:0] bw3,
    input [{B * A - 1}:0] shift_in,
    output reg [{B * A - 1}:0] b_outs
);
    reg signed [{BT_W - 1}:0] bt3;
{bt3x_decl}    reg bzero3, bkeep3, bv3, bput3, bshift;
    reg [{B * A - 1}:0] b_accs;
    wire [{B * A - 1}:0] b_sums;
    wire [{B * A - 1}:0] b_full = bkeep3 ? b_accs : b_sums;
    genvar p;
    generate for (p = 0; p < {B}; p = p + 1) begin : mac
        wire [{M - 1}:0] w = bw3[p*{M} +: {M}];
{mac_body}
    end endgenerate
    always @(posedge clk) begin
        bt3 <= ta;{bt3x_assign}
        bzero3 <= zero2; bkeep3 <= keep2; bv3 <= v2; bput3 <= put2; bshift <= shift_next;
        if (bv3) b_accs <= b_full;
        if (bshift) b_outs <= shift_in;
        if (bput3) b_outs <= b_full;
        if (rst) begin bv3 <= 0; bput3 <= 0; bshift <= 0; end
    end
endmodule'''
        bank_inst = f'''    wire signed [{BT_W - 1}:0] ta = t[{BT_W - 1}:0];
{ta3_wire}    wire zero2 = j{RD} == 0, keep2 = j{RD} > jend;
    wire v2 = {RD + 1} <= {RD} + deep && v[{RD}], put2 = v2 && put[{RD}] && mat;
    wire shift_next = {"(put[" + str(RD + 1) + "] && mat) ? 1'b1 : (left > 1)" if S > 1 else "1'b0"};
    genvar b, p;
    generate for (b = 0; b < {G}; b = b + 1) begin : bank
        permacast_bank u (
            clk, rst, zero2, keep2, v2, put2, shift_next,
            ta,{ta3_arg} w3[b*{B * M} +: {B * M}],
            outs_next[b*{B * A} +: {B * A}], outs_w[b*{B * A} +: {B * A}]
        );
    end endgenerate'''
        mat_put_s, mat_i_s = RD + 1, f'i{RD + 1}'
        tu_decl, tu_zero = '', ''
    else:
        # U > 1: K-unrolled bank with shared 3x operands, sign-magnitude + absorbed
        # carry-in binary adder tree in stage 3 (for M <= 3), and pipelined stage 4 acc.
        use_sm = M <= 3 and TA + M + lu <= 32
        mat_min = min((m.range[n][0] for n in mats), default=0)
        bank_pre, lane_prods = [], []
        for u in range(U):
            bank_pre.append(f'    wire signed [{P_PROD - 1}:0] bt_{u} = $signed(btu[{u * TA} +: {TA}]);')
            if use_sm and M == 3:
                bank_pre.append(f'    wire signed [{P_PROD - 1}:0] btx_{u} = bt_{u} + (bt_{u} <<< 1);')
            lane_prods.append(f'        wire [{M - 1}:0] wu_{u} = bw3[(p * {U} + {u}) * {M} +: {M}];')
            if use_sm:
                if M == 1:
                    lane_prods.append(f"        wire [{P_PROD - 1}:0] tm_{u} = wu_{u}[0] ? ~bt_{u} : {P_PROD}'d0;")
                elif M == 2:
                    lane_prods.append(
                        f"        wire signed [{P_PROD - 1}:0] mg_{u} = wu_{u}[0] ? bt_{u} : (wu_{u}[1] ? (bt_{u} <<< 1) : {P_PROD}'sd0);\n"
                        f'        wire [{P_PROD - 1}:0] tm_{u} = wu_{u}[1] ? ~mg_{u} : mg_{u};'
                    )
                elif mat_min >= -3:
                    lane_prods.append(
                        f"        wire [1:0] ms_{u} = wu_{u}[2] ? (2'd0 - wu_{u}[1:0]) : wu_{u}[1:0];\n"
                        f"        wire signed [{P_PROD - 1}:0] mg_{u} = ms_{u} == 2'd0 ? {P_PROD}'sd0 : ms_{u} == 2'd1 ? bt_{u} : ms_{u} == 2'd2 ? (bt_{u} <<< 1) : btx_{u};\n"
                        f'        wire [{P_PROD - 1}:0] tm_{u} = wu_{u}[2] ? ~mg_{u} : mg_{u};'
                    )
                else:
                    lane_prods.append(
                        f"        wire signed [{P_PROD - 1}:0] mg_{u} = wu_{u}[1:0] == 2'd0 ? (wu_{u}[2] ? (bt_{u} <<< 2) : {P_PROD}'sd0) : "
                        f"wu_{u}[1:0] == (wu_{u}[2] ? 2'd3 : 2'd1) ? bt_{u} : wu_{u}[1:0] == 2'd2 ? (bt_{u} <<< 1) : btx_{u};\n"
                        f'        wire [{P_PROD - 1}:0] tm_{u} = wu_{u}[2] ? ~mg_{u} : mg_{u};'
                    )
            else:
                lane_prods.append(f'        wire signed [{P_PROD - 1}:0] pr_{u} = $signed(wu_{u}) * bt_{u};')
        # Balanced binary adder tree over tm_0..tm_{U-1} (absorbing U-1 sign carry-ins,
        # leaving 1 carry-in for the stage-4 accumulator) or pr_0..pr_{U-1}.
        cur_nodes = [(f'tm_{u}' if use_sm else f'pr_{u}', P_PROD) for u in range(U)]
        carry_q = [f'wu_{u}[{M - 1}]' for u in range(U)] if use_sm else []
        lvl = 0
        while len(cur_nodes) > 1:
            nxt_nodes = []
            for idx_n in range(0, len(cur_nodes), 2):
                (na, wa), (nb, wb) = cur_nodes[idx_n], cur_nodes[idx_n + 1]
                wn = min(32, max(wa, wb) + 1)
                nm = f'tr_{lvl}_{idx_n // 2}'
                if use_sm:
                    ci = carry_q.pop(0)
                    lane_prods.append(
                        f'        wire [{wn}:0] s_{lvl}_{idx_n // 2} = {{{na}[{wa - 1}], {na}, {ci}}} + {{{nb}[{wb - 1}], {nb}, {ci}}};\n'
                        f'        wire [{wn - 1}:0] {nm} = s_{lvl}_{idx_n // 2}[{wn}:1];'
                    )
                else:
                    lane_prods.append(f'        wire signed [{wn - 1}:0] {nm} = {na} + {nb};')
                nxt_nodes.append((nm, wn))
            cur_nodes = nxt_nodes
            lvl += 1
        tree_root, tree_w = cur_nodes[0]
        assert tree_w == P_SUM
        lane_prods.append(f'        assign b_pt3[p*{P_SUM} +: {P_SUM}] = {tree_root};')
        if use_sm:
            assert len(carry_q) == 1
            lane_prods.append(f'        assign b_c3[p] = {carry_q[0]};')
            p4e = (f'{{{{{A - P_SUM}{{b_p4[p*{P_SUM} + {P_SUM - 1}]}}}}, b_p4[p*{P_SUM} +: {P_SUM}]}}'
                   if A > P_SUM else f'b_p4[p*{P_SUM} +: {A}]')
            lane_prods.append(
                f"        wire [{A - 1}:0] acc4 = bzero4 ? {A}'d0 : b_accs[p*{A} +: {A}];\n"
                f'        wire [{A}:0] s4 = {{acc4, b_c4[p]}} + {{{p4e}, b_c4[p]}};\n'
                f'        assign b_sums[p*{A} +: {A}] = s4[{A}:1];'
            )
            bc_decl = f'    reg [{B - 1}:0] b_c4;\n    wire [{B - 1}:0] b_c3;\n'
            bc_pipe = ' b_c4 <= b_c3;'
        else:
            lane_prods.append(
                f"        wire signed [{A - 1}:0] acc4 = bzero4 ? {A}'sd0 : $signed(b_accs[p*{A} +: {A}]);\n"
                f'        assign b_sums[p*{A} +: {A}] = acc4 + $signed(b_p4[p*{P_SUM} +: {P_SUM}]);'
            )
            bc_decl, bc_pipe = '', ''
        bank_module = f'''(* keep_hierarchy *)
module permacast_bank (
    input clk, rst, zero2, keep2, v2, put2, shift_next,
    input [{U * TA - 1}:0] tu_in,
    input [{B * U * M - 1}:0] bw3,
    input [{B * A - 1}:0] shift_in,
    output reg [{B * A - 1}:0] b_outs
);
    reg [{U * TA - 1}:0] btu;
    reg bzero3, bkeep3, bv3, bput3, bzero4, bkeep4, bv4, bput4, bshift;
    reg [{B * P_SUM - 1}:0] b_p4;
{bc_decl}    reg [{B * A - 1}:0] b_accs;
    wire [{B * P_SUM - 1}:0] b_pt3;
    wire [{B * A - 1}:0] b_sums;
    wire [{B * A - 1}:0] b_full = bkeep4 ? b_accs : b_sums;
{chr(10).join(bank_pre)}
    genvar p;
    generate for (p = 0; p < {B}; p = p + 1) begin : mac
{chr(10).join(lane_prods)}
    end endgenerate
    always @(posedge clk) begin
        btu <= tu_in;
        bzero3 <= zero2; bkeep3 <= keep2; bv3 <= v2; bput3 <= put2;
        bzero4 <= bzero3; bkeep4 <= bkeep3; bv4 <= bv3; bput4 <= bput3;
        b_p4 <= b_pt3;{bc_pipe}
        bshift <= shift_next;
        if (bv4) b_accs <= b_full;
        if (bshift) b_outs <= shift_in;
        if (bput4) b_outs <= b_full;
        if (rst) begin bv3 <= 0; bput3 <= 0; bv4 <= 0; bput4 <= 0; bshift <= 0; end
    end
endmodule'''
        bank_inst = f'''    wire zero2 = j2 == 0, keep2 = j2 > jend;
    wire v2 = 3 <= 2 + deep && v[2], put2 = v2 && put[2] && mat;
    wire shift_next = {"(put[4] && mat) ? 1'b1 : (left > 1)" if S > 1 else "1'b0"};
    genvar b, p;
    generate for (b = 0; b < {G}; b = b + 1) begin : bank
        permacast_bank u (
            clk, rst, zero2, keep2, v2, put2, shift_next,
            tu, w3[b*{B * U * M} +: {B * U * M}],
            outs_next[b*{B * A} +: {B * A}], outs_w[b*{B * A} +: {B * A}]
        );
    end endgenerate'''
        mat_put_s, mat_i_s = 4, 'i4'
        tu_decl = f'    reg [{U * TA - 1}:0] tu;\n'
        tu_zero = ' tu = 0;'
    # For argmax, a tournament between the lanes of u3, a round a tick, in which
    # the first of equal elements wins and lanes past the end of the last word
    # come last. Each entrant carries the index of its element, and whether it
    # is from the first word.
    IX, MIN, rounds = J_N + lv, f"{W}'sh{1 << W - 1:x}", []
    if has_argmax:
        for p in range(V):
            value = f"v[{RD}] || {p} <= tail3 ? $signed(u3[{p * W} +: {W}]) : {MIN}" if p else f'u3[{W - 1}:0]'
            rounds.append(f'    wire signed [{W - 1}:0] max{p} = {value};\n'
                          f'    wire [{IX - 1}:0] at{p} = j{RD + 1} * {V} + {p};\n'
                          f'    wire first{p} = zero3;')
        entrants = list(range(V))
        while len(entrants) > 1:
            pairs, entrants = entrants, []
            for a, b in zip(pairs[::2], pairs[1::2]):
                n = len(rounds)
                rounds.append(f'    reg signed [{W - 1}:0] max{n}; reg [{IX - 1}:0] at{n}; reg first{n};\n'
                              f'    always @(posedge clk) {{max{n}, at{n}, first{n}}} <= '
                              f'max{b} > max{a} ? {{max{b}, at{b}, first{b}}} : {{max{a}, at{a}, first{a}}};')
                entrants.append(n)
        assert entrants == [2 * V - 2]  # the winner, as argmax expects
    put_mat_expr = f"put[{mat_put_s}] && mat{'' if stream_op is None else f' && op != {stream_op}'}"
    ep_decls, ep_op_zeros, ep_store_block = '', '', ''
    am_decls, am_zero_parts, am_put_parts, am_e1_parts, am_block = [], [], [], [], ''
    if has_mat_am:
        two_st_am = (ep_pipe == 2)
        am_val_w = max(EW if has_ep else A, mat_am_gumbel[3] if mat_am_gumbel else 1)
        am_decls.append('    reg op_ep_am, ep_am' + (', e1_am;' if two_st_am else ';'))
        am_decls.append(f'    reg [{O_N - 1}:0] op_am_n, ep_am_n' + (', e1_am_n;' if two_st_am else ';'))
        if has_multi_rbank:
            am_decls.append(f'    reg [{O_N - 1}:0] ep_am_wa' + (', e1_am_wa;' if two_st_am else ';'))
        am_zero_parts += ['op_ep_am <= 0;', 'op_am_n <= 0;']
        am_put_parts += ['ep_am <= op_ep_am;', 'ep_am_n <= op_am_n;']
        if has_multi_rbank:
            am_put_parts.append('ep_am_wa <= wbase;')
        if two_st_am:
            am_e1_parts += ['e1_am <= ep_am;', 'e1_am_n <= ep_am_n;']
            if has_multi_rbank:
                am_e1_parts.append('e1_am_wa <= ep_am_wa;')
        am_v_e = 'e1_v && e1_am' if two_st_am else 'left != 0 && ep_am'
        am_idx_e = 'e1_oa' if two_st_am else 'oa'
        am_lim_e = 'e1_am_n' if two_st_am else 'ep_am_n'
        am_val_e = f'$signed(e2_out[{EW - 1}:0])' if has_ep else f'$signed(outs_w[{A - 1}:0])'
        if mat_am_gumbel is not None:
            _, g_rb, g_tbl, _ = mat_am_gumbel
            if g_tbl not in emitted_roms:
                memories.append(rom_func(g_tbl, m.const[g_tbl].reshape(-1, 1), width[g_tbl]))
                emitted_roms.add(g_tbl)
            ti = min(g_rb, index(size[g_tbl]))
            am_val_e = f'({am_val_e} + $signed(rom_{g_tbl}(g1[31:{32 - ti}])))'
            stream_g_update = '        if (am_ok) g <= g1;\n'
        am_block = (
            f'    // Fused store-engine argmax (zero length-N logit buffer RAM).\n'
            f'    reg signed [{am_val_w - 1}:0] am_best;\n'
            f'    reg [{O_N - 1}:0] am_ix;\n'
            f'    wire am_ok = ({am_v_e}) && ({am_idx_e} < {am_lim_e});\n'
            f'    wire signed [{am_val_w - 1}:0] am_val = {am_val_e};\n'
            f'    wire am_better = ({am_idx_e} == 0) || (am_val > am_best);\n'
            f'    wire [{O_N - 1}:0] am_win = am_better ? {am_idx_e} : am_ix;\n'
            f'    always @(posedge clk) begin\n'
            f'        if (am_ok) begin am_best <= am_better ? am_val : am_best; am_ix <= am_win; end\n'
            f'    end\n'
        )
    if has_ep:
        if ep_mul_data is not None:
            if tiny:
                memories.append(rom_func('ep_mul', ep_mul_data, EM))
                memories.append(f'    reg [{V * EM - 1}:0] ep_mul_q;')
            elif macros and ep_mul_rows * V * EM <= 256:
                memories.append(rom_func('ep_mul', ep_mul_data, EM))
                memories.append(f'    reg [{V * EM - 1}:0] ep_mul_q1, ep_mul_q;')
            elif macros:
                memories.append(f'    wire [{V * EM - 1}:0] ep_mul_q;')
                rom_specs.append({'name': 'permacast_rom_ep_mul', 'hex': '0_ep_mul.hex',
                                  'depth': ep_mul_rows, 'width': V * EM, 'elem_bits': EM})
            else:
                memories.append(f'    reg [{V * EM - 1}:0] ep_mul_m [0:{ep_mul_rows - 1}], ep_mul_q;')
                memories.append('    initial $readmemh("0_ep_mul.hex", ep_mul_m);')
        if ep_add_data is not None:
            if tiny:
                memories.append(rom_func('ep_add', ep_add_data, EA))
                memories.append(f'    reg [{V * EA - 1}:0] ep_add_q;')
            elif macros and ep_add_rows * V * EA <= 256:
                memories.append(rom_func('ep_add', ep_add_data, EA))
                memories.append(f'    reg [{V * EA - 1}:0] ep_add_q1, ep_add_q;')
            elif macros:
                memories.append(f'    wire [{V * EA - 1}:0] ep_add_q;')
                rom_specs.append({'name': 'permacast_rom_ep_add', 'hex': '0_ep_add.hex',
                                  'depth': ep_add_rows, 'width': V * EA, 'elem_bits': EA})
            else:
                memories.append(f'    reg [{V * EA - 1}:0] ep_add_m [0:{ep_add_rows - 1}], ep_add_q;')
                memories.append('    initial $readmemh("0_ep_add.hex", ep_add_m);')
        two_st = (ep_pipe == 2)
        ep_decl_lines = [f'    wire [{V * EW - 1}:0] e2_out;'] + am_decls
        if share_tiny_mul:
            ep_decl_lines.append(f'    wire signed [{EW - 1}:0] ep_shared_p;')
        ep_zero_parts, ep_put_parts, ep_e1_parts = list(am_zero_parts), list(am_put_parts), list(am_e1_parts)
        if ep_mul_data is not None:
            ep_decl_lines.append('    reg op_ep_hm, ep_hm;')
            ep_zero_parts.append('op_ep_hm <= 0;')
            ep_put_parts.append('ep_hm <= op_ep_hm;')
        if ep_add_data is not None:
            ep_decl_lines.append('    reg op_ep_ha, ep_ha' + (', e1_ha;' if two_st else ';'))
            ep_zero_parts.append('op_ep_ha <= 0;')
            ep_put_parts.append('ep_ha <= op_ep_ha;')
            if two_st:
                ep_e1_parts.append('e1_ha <= ep_ha;')
        if len(ep_pshr_vals) > 1:
            ep_decl_lines.append(f'    reg [{EP_PS_B - 1}:0] op_ep_ps, ep_ps' + (', e1_ps;' if two_st else ';'))
            ep_zero_parts.append('op_ep_ps <= 0;')
            ep_put_parts.append('ep_ps <= op_ep_ps;')
            if two_st:
                ep_e1_parts.append('e1_ps <= ep_ps;')
        if len(ep_shr_vals) > 1:
            ep_decl_lines.append(f'    reg [{EP_SH_B - 1}:0] op_ep_sh, ep_sh' + (', e1_sh;' if two_st else ';'))
            ep_zero_parts.append('op_ep_sh <= 0;')
            ep_put_parts.append('ep_sh <= op_ep_sh;')
            if two_st:
                ep_e1_parts.append('e1_sh <= ep_sh;')
        if ep_clamp_pairs:
            ep_decl_lines.append(f'    reg [{EP_CL_B - 1}:0] op_ep_cl, ep_cl' + (', e1_cl;' if two_st else ';'))
            ep_zero_parts.append('op_ep_cl <= 0;')
            ep_put_parts.append('ep_cl <= op_ep_cl;')
            if two_st:
                ep_e1_parts.append('e1_cl <= ep_cl;')
        if two_st:
            ep_decl_lines.append(f'    reg e1_v;\n    reg [{O_N - 1}:0] e1_oa;\n    reg [{S_BITS - 1}:0] e1_dest;')
        ep_rom_wires, ep_rom_put, ep_rom_adv, ep_rom_rd, ep_pre_ctrl = [], [], [], [], []
        if macros and (ep_mul_data is not None or ep_add_data is not None):
            # Prefetch RD=2 epilogue ROMs 1 cycle early on put[2] && mat so ep_mul_q/ep_add_q
            # align with outs_w on the first draining cycle (left == S).
            ep_rom_wires.append(f'    wire put_mat_pre = put[2] && mat{"" if stream_op is None else f" && op != {stream_op}"};')
            if S > 1:
                ep_decl_lines.append(f'    reg [{index(S) - 1}:0] ep_rd_left;')
                if ep_mul_data is not None:
                    ep_decl_lines.append('    reg ep_hm_r;')
                if ep_add_data is not None:
                    ep_decl_lines.append('    reg ep_ha_r;')
                ep_pre_ctrl.append('        if (ep_rd_left != 0) ep_rd_left <= ep_rd_left - 1;')
                hm_set = ' ep_hm_r <= op_ep_hm;' if ep_mul_data is not None else ''
                ha_set = ' ep_ha_r <= op_ep_ha;' if ep_add_data is not None else ''
                ep_pre_ctrl.append(f'        if (put_mat_pre) begin ep_rd_left <= {index(S)}\'d{S - 1};{hm_set}{ha_set} end')
                hm_rst = ' ep_hm_r <= 0;' if ep_mul_data is not None else ''
                ha_rst = ' ep_ha_r <= 0;' if ep_add_data is not None else ''
                ep_pre_ctrl.append(f'        if (rst) begin ep_rd_left <= 0;{hm_rst}{ha_rst} end')
            if ep_mul_data is not None:
                ep_decl_lines.append(f'    reg [{EPM_K - 1}:0] op_ep_mb' + (', ep_ma;' if S > 1 else ';'))
                ep_zero_parts.append('op_ep_mb <= 0;')
                ep_rom_wires.append(f'    wire [{EPM_K - 1}:0] ep_m_start = op_ep_mb + (i2 * {S});')
                if S > 1:
                    ep_rom_wires.append(f'    wire [{EPM_K - 1}:0] ep_m_raddr = put_mat_pre ? ep_m_start : ep_ma;')
                    ep_rom_wires.append('    wire ep_m_cen = !((put_mat_pre && op_ep_hm) || (ep_rd_left != 0 && ep_hm_r));')
                    ep_pre_ctrl.append('        if (put_mat_pre) ep_ma <= ep_m_start + 1; else if (ep_rd_left != 0) ep_ma <= ep_ma + 1;')
                else:
                    ep_rom_wires.append(f'    wire [{EPM_K - 1}:0] ep_m_raddr = ep_m_start;')
                    ep_rom_wires.append('    wire ep_m_cen = !(put_mat_pre && op_ep_hm);')
                if ep_mul_rows * V * EM <= 256:
                    ep_rom_rd.append('        if (!ep_m_cen) ep_mul_q1 <= rom_ep_mul(ep_m_raddr); ep_mul_q <= ep_mul_q1;')
                else:
                    macro_insts.append(
                        '    permacast_rom_ep_mul u_rom_ep_mul (.clk(clk), .cen(ep_m_cen), .addr(ep_m_raddr), .q(ep_mul_q));'
                    )
            if ep_add_data is not None:
                ep_decl_lines.append(f'    reg [{EPA_K - 1}:0] op_ep_ab' + (', ep_aa;' if S > 1 else ';'))
                ep_zero_parts.append('op_ep_ab <= 0;')
                ep_rom_wires.append(f'    wire [{EPA_K - 1}:0] ep_a_start = op_ep_ab + (i2 * {S});')
                if S > 1:
                    ep_rom_wires.append(f'    wire [{EPA_K - 1}:0] ep_a_raddr = put_mat_pre ? ep_a_start : ep_aa;')
                    ep_rom_wires.append('    wire ep_a_cen = !((put_mat_pre && op_ep_ha) || (ep_rd_left != 0 && ep_ha_r));')
                    ep_pre_ctrl.append('        if (put_mat_pre) ep_aa <= ep_a_start + 1; else if (ep_rd_left != 0) ep_aa <= ep_aa + 1;')
                else:
                    ep_rom_wires.append(f'    wire [{EPA_K - 1}:0] ep_a_raddr = ep_a_start;')
                    ep_rom_wires.append('    wire ep_a_cen = !(put_mat_pre && op_ep_ha);')
                if ep_add_rows * V * EA <= 256:
                    ep_rom_rd.append('        if (!ep_a_cen) ep_add_q1 <= rom_ep_add(ep_a_raddr); ep_add_q <= ep_add_q1;')
                else:
                    macro_insts.append(
                        '    permacast_rom_ep_add u_rom_ep_add (.clk(clk), .cen(ep_a_cen), .addr(ep_a_raddr), .q(ep_add_q));'
                    )
        else:
            if ep_mul_data is not None:
                ep_decl_lines.append(f'    reg [{EPM_K - 1}:0] op_ep_mb' + (', ep_ma;' if S > 1 else ';'))
                ep_zero_parts.append('op_ep_mb <= 0;')
                ep_rom_wires.append(f'    wire [{EPM_K - 1}:0] ep_m_start = op_ep_mb + ({mat_i_s} * {S});')
                rd_m = lambda addr: f'rom_ep_mul({addr})' if tiny else f'ep_mul_m[{addr}]'
                if S > 1:
                    ep_rom_wires.append(f'    wire [{EPM_K - 1}:0] ep_m_raddr = put_mat ? ep_m_start : ep_ma;')
                    ep_rom_put.append('ep_ma <= ep_m_start + 1;')
                    ep_rom_adv.append('ep_ma <= ep_ma + 1;')
                    ep_rom_rd.append(f'        if ((put_mat && op_ep_hm) || (left > 1 && ep_hm)) ep_mul_q <= {rd_m("ep_m_raddr")};')
                else:
                    ep_rom_rd.append(f'        if (put_mat && op_ep_hm) ep_mul_q <= {rd_m("ep_m_start")};')
            if ep_add_data is not None:
                ep_decl_lines.append(f'    reg [{EPA_K - 1}:0] op_ep_ab' + (', ep_aa;' if S > 1 else ';'))
                ep_zero_parts.append('op_ep_ab <= 0;')
                ep_rom_wires.append(f'    wire [{EPA_K - 1}:0] ep_a_start = op_ep_ab + ({mat_i_s} * {S});')
                rd_a = lambda addr: f'rom_ep_add({addr})' if tiny else f'ep_add_m[{addr}]'
                if S > 1:
                    ep_rom_wires.append(f'    wire [{EPA_K - 1}:0] ep_a_raddr = put_mat ? ep_a_start : ep_aa;')
                    ep_rom_put.append('ep_aa <= ep_a_start + 1;')
                    ep_rom_adv.append('ep_aa <= ep_aa + 1;')
                    ep_rom_rd.append(f'        if ((put_mat && op_ep_ha) || (left > 1 && ep_ha)) ep_add_q <= {rd_a("ep_a_raddr")};')
                else:
                    ep_rom_rd.append(f'        if (put_mat && op_ep_ha) ep_add_q <= {rd_a("ep_a_start")};')
        ep_decls = '\n'.join(ep_decl_lines) + '\n'
        ep_op_zeros = (' ' + ' '.join(ep_zero_parts)) if ep_zero_parts else ''

        def _shr_block(out_nm, in_nm, vals, sel_nm):
            if vals == [0]:
                return f'        wire signed [{EW - 1}:0] {out_nm} = {in_nm};\n'
            if len(vals) == 1:
                return f'        wire signed [{EW - 1}:0] {out_nm} = {in_nm} >>> {vals[0]};\n'
            arms = ' '.join(f"{index(len(vals))}'d{k}: {out_nm} = {in_nm} >>> {sv};" for k, sv in enumerate(vals))
            return f'        reg signed [{EW - 1}:0] {out_nm};\n        always @* case ({sel_nm}) {arms} default: {out_nm} = {in_nm}; endcase\n'

        def _clamp_block(out_nm, in_nm, pairs, sel_nm):
            if not pairs:
                return f'        wire signed [{EW - 1}:0] {out_nm} = {in_nm};\n'
            arms = []
            for k, (lo_v, hi_v) in enumerate(pairs, 1):
                lo_s = f"{EW}'sh{lo_v & ((1 << EW) - 1):x}"
                hi_s = f"{EW}'sh{hi_v & ((1 << EW) - 1):x}"
                arms.append(f"{EP_CL_B}'d{k}: {out_nm} = {in_nm} < {lo_s} ? {lo_s} : {in_nm} > {hi_s} ? {hi_s} : {in_nm};")
            return f'        reg signed [{EW - 1}:0] {out_nm};\n        always @* case ({sel_nm}) {" ".join(arms)} default: {out_nm} = {in_nm}; endcase\n'

        ha_s = 'e1_ha' if two_st else 'ep_ha'
        ps_s = 'e1_ps' if two_st else 'ep_ps'
        sh_s = 'e1_sh' if two_st else 'ep_sh'
        cl_s = 'e1_cl' if two_st else 'ep_cl'
        if two_st:
            if share_tiny_mul:
                mul_stage = f'        wire signed [{EW - 1}:0] ep_in_ext = ep_in;\n'
                mul_assign = 'ep_hm ? ep_shared_p : ep_in_ext'
            else:
                mul_stage = (
                    f'        wire signed [{EM - 1}:0] ep_mval = $signed(ep_mul_q[p*{EM} +: {EM}]);\n'
                    f'        wire signed [{EW - 1}:0] ep_mul_p = ep_in * ep_mval;\n'
                    f'        wire signed [{EW - 1}:0] ep_in_ext = ep_in;\n'
                    if ep_mul_data is not None else f'        wire signed [{EW - 1}:0] ep_in_ext = ep_in;\n'
                )
                mul_assign = 'ep_hm ? ep_mul_p : ep_in_ext' if ep_mul_data is not None else 'ep_in_ext'
            add_decl = f'        reg signed [{EA - 1}:0] e1_add;\n' if ep_add_data is not None else ''
            add_latch = f' e1_add <= $signed(ep_add_q[p*{EA} +: {EA}]);' if ep_add_data is not None else ''
            e1_gen = (
                mul_stage
                + f'        reg signed [{EW - 1}:0] e1_prod;\n'
                + add_decl
                + f'        always @(posedge clk) if (left != 0) begin e1_prod <= {mul_assign};{add_latch} end\n'
            )
            e2_src, add_val = 'e1_prod', 'e1_add'
            am_rst_e = ' ep_am <= 0; e1_am <= 0;' if has_mat_am else ''
            e1_ctrl = (
                '        e1_v <= left != 0;\n'
                '        if (left != 0) begin\n'
                f'            e1_oa <= oa; e1_dest <= dest;{" " + " ".join(ep_e1_parts) if ep_e1_parts else ""}\n'
                '        end\n'
                f'        if (rst) begin left <= 0; oa <= 0; dest <= 0; e1_v <= 0; e1_dest <= 0;{am_rst_e} end\n'
            )
        else:
            e1_gen = f'        wire signed [{EW - 1}:0] ep_in_ext = ep_in;\n'
            if ep_add_data is not None:
                e1_gen += f'        wire signed [{EA - 1}:0] ep_aval = $signed(ep_add_q[p*{EA} +: {EA}]);\n'
            e2_src, add_val = 'ep_in_ext', 'ep_aval'
            am_rst_e = ' ep_am <= 0;' if has_mat_am else ''
            e1_ctrl = f'        if (rst) begin left <= 0; oa <= 0; dest <= 0;{am_rst_e} end\n'
        pre_blk = _shr_block('e2_pre', e2_src, ep_pshr_vals, ps_s)
        add_expr = f"e2_pre + ({ha_s} ? {add_val} : {EW}'sd0)" if ep_add_data is not None else 'e2_pre'
        post_blk = _shr_block('e2_sh', 'e2_sum', ep_shr_vals, sh_s)
        cl_blk = _clamp_block('e2_res', 'e2_sh', ep_clamp_pairs, cl_s)
        oa_load = (
            f"((op_ep_am ? {O_N}'d0 : wbase) + {mat_i_s} * {S})" if (has_multi_rbank and has_mat_am) else
            f"wbase + {mat_i_s} * {S}" if has_multi_rbank else f"{mat_i_s} * {S}"
        )
        ep_store_block = (
            f'    wire put_mat = {put_mat_expr};\n'
            + ('\n'.join(ep_rom_wires) + '\n' if ep_rom_wires else '')
            + '    always @(posedge clk) begin\n'
            + '        if (left != 0) begin oa <= oa + 1; left <= left - 1; end\n'
            + '        if (put_mat) begin\n'
            + f'            oa <= {oa_load}; left <= {S}; dest <= wslot;\n'
            + (f'            {" ".join(ep_put_parts)}\n' if ep_put_parts else '')
            + (f'            {" ".join(ep_rom_put)}\n' if ep_rom_put else '')
            + '        end'
            + (f' else if (left > 1) begin {" ".join(ep_rom_adv)} end\n' if ep_rom_adv else '\n')
            + ('\n'.join(ep_pre_ctrl) + '\n' if ep_pre_ctrl else '')
            + ('\n'.join(ep_rom_rd) + '\n' if ep_rom_rd else '')
            + e1_ctrl
            + '    end\n'
            + f'    generate for (p = 0; p < {V}; p = p + 1) begin : ep\n'
            + f'        wire signed [{A - 1}:0] ep_in = $signed(outs_w[p*{A} +: {A}]);\n'
            + e1_gen
            + pre_blk
            + f'        wire signed [{EW - 1}:0] e2_sum = {add_expr};\n'
            + post_blk
            + cl_blk
            + f'        assign e2_out[p*{EW} +: {EW}] = e2_res;\n'
            + '    end endgenerate'
            + ('\n' + am_block if am_block else '')
        )
    else:
        if has_mat_am:
            ep_decls = '\n'.join(am_decls) + '\n'
            ep_op_zeros = ' ' + ' '.join(am_zero_parts)
        oa_load = (
            f"((op_ep_am ? {O_N}'d0 : wbase) + {mat_i_s} * {S})" if (has_multi_rbank and has_mat_am) else
            f"wbase + {mat_i_s} * {S}" if has_multi_rbank else f"{mat_i_s} * {S}"
        )
        ep_store_block = (
            '    always @(posedge clk) begin\n'
            '        if (left != 0) begin oa <= oa + 1; left <= left - 1; end\n'
            f'        if ({put_mat_expr}) begin oa <= {oa_load}; left <= {S}; dest <= wslot;'
            + (f' {" ".join(am_put_parts)}' if am_put_parts else '') + ' end\n'
            + f'        if (rst) begin left <= 0; oa <= 0; dest <= 0;{" ep_am <= 0;" if has_mat_am else ""} end\n'
            '    end'
            + ('\n' + am_block if am_block else '')
        )
    store_wbusy_expr = (
        ('left != 0 || e1_v' if ep_pipe == 2 else 'left != 0') if macros else
        '(left != 0) || (e1_v && e1_dest == wslot)' if share_tiny_mul else
        '(left != 0 && dest == wslot) || (e1_v && e1_dest == wslot)' if ep_pipe == 2 else
        'left != 0 && dest == wslot'
    )
    ready_drain_expr = 'left == 0 && !e1_v' if ep_pipe == 2 else 'left == 0'
    rand_block = ''
    rand_aligned = bool(active_rand) and all(n % V == 0 for n, _ in active_rand.values())
    if has_rand:
        if V <= 4:
            rand_block = (
                '    reg [31:0] g;\n'
                '    function [31:0] xorshift(input [31:0] g0);\n'
                '        reg [31:0] z;\n'
                '        begin z = g0 ^ (g0 << 13); z = z ^ (z >> 17); xorshift = z ^ (z << 5); end\n'
                '    endfunction\n'
                f'    wire [31:0] {", ".join(f"g{n + 1} = xorshift(g{n or chr(0)[:0]})" for n in range(V))};\n'
                f'    wire [{32 * V - 1}:0] gs = {{{", ".join(f"g{n}" for n in range(V, 0, -1))}}};\n'
            )
        else:
            # Parallel GF(2) matrix powers M^1..M^V of xorshift32: O(1) depth (~3 LUT6s) instead of O(V).
            m1 = [0] * 32
            for j in range(32):
                s0 = 1 << j
                s0 ^= (s0 << 13) & 0xffffffff
                s0 ^= s0 >> 17
                s0 ^= (s0 << 5) & 0xffffffff
                for bi in range(32):
                    if (s0 >> bi) & 1:
                        m1[bi] |= 1 << j
            mk = m1
            glines = ['    reg [31:0] g;']
            for k_i in range(1, V + 1):
                bits_e = ', '.join(f"^(g & 32'h{mk[bi]:08x})" for bi in range(31, -1, -1))
                glines.append(f'    wire [31:0] g{k_i} = {{{bits_e}}};')
                if k_i < V:
                    nxt = [0] * 32
                    for bi in range(32):
                        acc, row = 0, m1[bi]
                        for c_i in range(32):
                            if (row >> c_i) & 1:
                                acc ^= mk[c_i]
                        nxt[bi] = acc
                    mk = nxt
            glines.append(f'    wire [{32 * V - 1}:0] gs = {{{", ".join(f"g{n}" for n in range(V, 0, -1))}}};')
            rand_block = '\n'.join(glines) + '\n'
    argmax_block = ''
    if has_argmax:
        argmax_block = (
            '    // For argmax: the largest element of each word, from the tournament, and\n'
            '    // better: it is the largest so far, which is best, at ix.\n'
            + '\n'.join(rounds) + '\n'
            + f'    reg signed [{W - 1}:0] best;\n'
            + f'    reg [{IX - 1}:0] ix;\n'
            + f'    wire better = first{2 * V - 2} || max{2 * V - 2} > best;\n'
        )
    nl = '\n'
    out_b = out_bytes_for(*m.range[m.output])
    verilog = f'''\
// Generated by compile.py, with {L} matrix lanes, {V} vector lanes, and {U}x K-unroll.
// I/O: IN_LEN={size[m.input]} OUT_LEN={size[m.output]} OUT_BYTES={out_b}
// Hold seed while rst is high. Then, for each step, hold x and raise start for
// one cycle while ready. The elements of the output arrive on y, in order,
// one in each cycle that valid is high.
module permacast (
    input clk, rst, start,
    input [31:0] seed, x,
    output ready, valid,
    output signed [31:0] y
);
    // A memory m for every vector and every constant but the tables, its read
    // register q, and d, which holds what q held a tick before.
{nl.join(memories)}

    // op: the operation in progress. i, j: the row and column being read.
    // k: the position in a matrix. run: a column is being read. v[s]: what was
    // read s ticks ago is on its way: in q at stage 1, in d at stage 2, and in
    // t3, w3, u3 and tail3 at stage 3. put[s]: it is to be stored, or for a
    // matrix that its row of sums is done. i1 to i3, j1 to j3: its row and
    // column, at stages 1 to 3. zero3: column 0 is at stage 3. keep3: it is past
    // the matrix, so the sums stay as they are. o: the words stored so far. g:
    // the random generator, and gs its next values, one for each vector lane.
    reg [{index(len(ops)) - 1}:0] op;
    reg [{I_N - 1}:0] i, i1, i2{', i3' if need_i3 else ''}{', i4' if need_i4 else ''};
    reg [{J_N - 1}:0] j, j1{', j2' if need_j2 else ''}{', j3' if (has_argmax and RD == 2) else ''};
    reg [{O_N - 1}:0] o;
    reg [{K - 1}:0] k;
    reg [{T}:1] v, put;
    reg run{', zero3' if has_argmax else ''};
    wire [{T}:0] v_ext = {{v, run}};
    integer s{', sr_k' if sr_decls else ''};
    reg signed [{width[m.output] - 1}:0] t3;
    reg [{mat_w - 1}:0] w3;
{f'    reg [{V * W - 1}:0] u3;{nl}' if has_argmax else ''}{f'    reg [{LV - 1}:0] tail3;{nl}' if has_argmax else ''}{rand_block}
    // The store engine: left words of outs_w, the sums of a row of the matrix
    // lanes, to store at word oa of RAM slot dest.
    wire [{L * A - 1}:0] outs_w;
    wire [{L * A - 1}:0] outs_next = outs_w >> {V * A};
    reg [{index(S + 1) - 1}:0] left;
    reg [{O_N - 1}:0] oa;
    reg [{S_BITS - 1}:0] dest;
{ep_decls}
    // The constants of each operation, from op1, a copy of op that feeds them
    // alone, two ticks after the operation is reached and before it begins: its
    // last row and column, the column jend of the last product of a matrix, mat:
    // it is a matrix product, the ticks deep by which its results lag stage 2,
    // the elements less one in the last word, tail, and the RAM slot wslot it
    // writes.
    reg [{I_N - 1}:0] imax;
    reg [{J_N - 1}:0] jmax, jend;
    reg [{D_BITS - 1}:0] deep;
    reg [{LV - 1}:0] tail;
    reg [{S_BITS - 1}:0] wslot;
    wire store_wbusy = {store_wbusy_expr};
{nl.join(bank_base_decls) + (nl if bank_base_decls else '')}    reg [{index(len(ops)) - 1}:0] op1;
    reg mat;
    always @(posedge clk) begin
        op1 <= rst ? ~{index(len(ops))}'d0 : op;
        imax <= 0; jmax <= 0; jend <= ~{J_N}'d0; mat <= 0; deep <= 0; tail <= 0;{ep_op_zeros}{" " + " ".join(z for z in bank_base_zeros if not z.startswith("wbase")) if any(not z.startswith("wbase") for z in bank_base_zeros) else ""}
        case (op1)
{nl.join(fixed)}
        endcase
        wslot <= 0;{" wbase <= 0;" if has_multi_rbank else ""}  // from op, so valid on the cycle op1 == op
        case (op)
{nl.join(wslots)}
        endcase
    end

    // What each operation reads: the word a, the first word base of its matrix,
    // and from d, t, an element, and u, the word for argmax.
    reg [{A_N - 1}:0] a;
    reg [{K - 1}:0] base;
    reg signed [{TW - 1}:0] t;
{tu_decl}{f'    reg [{V * W - 1}:0] u;{nl}' if has_argmax else ''}    always @* begin
        a = i; base = 0; t = 0;{tu_zero}{' u = 0;' if has_argmax else ''}
        case (op)
{nl.join(cases)}
        endcase
    end
{in_block}{nl.join(wires) + (nl if wires else '')}{nl.join(sr_decls) + (nl if sr_decls else '')}{stream_block}    always @(posedge clk) begin
{nl.join(reads)}
    end

    // The matrix lanes, split into banks of {B} in keep_hierarchy submodules so
    // broadcast operand and control fanout stays O(1) at 512 and 1,024 lanes.
{bank_inst}
{ep_store_block}
{nl.join(macro_insts) + (nl if macro_insts else '')}{argmax_block}
    // Each vector lane: its result r, the vectors it computes where they are
    // read, with the registers that delay them, and its copy of each table.
    generate for (p = 0; p < {V}; p = p + 1) begin : lane
        {'reg' if results else 'wire'} signed [{W - 1}:0] r{'' if results else ' = 0'};
{"".join(f"{c}{nl}" for c in computed + tables)}{f'''        always @* begin
            r = 0;
            case (op)
{nl.join(results)}
            endcase
        end{nl}''' if results else ''}{nl.join(packs)}
    end endgenerate

    always @(posedge clk) begin
        v[1] <= run; put[1] <= run && j == jmax;
        for (s = 2; s <= {T}; s = s + 1) begin  // only as far as the stage of the results of op
            v[s] <= s <= {RD} + deep && v[s - 1]; put[s] <= s <= {RD} + deep && put[s - 1];
        end
        i1 <= i; i2 <= i1;{' i3 <= i2;' if need_i3 else ''}{' i4 <= i3;' if need_i4 else ''} j1 <= j;{' j2 <= j1;' if need_j2 else ''}{' j3 <= j2;' if (has_argmax and RD == 2) else ''}{f' zero3 <= j{RD} == 0;' if has_argmax else ''}
        t3 <= t[{width[m.output] - 1}:0]; w3 <= {'mat_d' if mats else '0'};{' u3 <= u; tail3 <= tail;' if has_argmax else ''}
        if (put[{RD} + deep]) o <= o + 1;
{f'        if (better) begin best <= max{2 * V - 2}; ix <= at{2 * V - 2}; end{nl}' if has_argmax else ''}{f'        if (v[{RD}] && ({draws})) g <= {f"g{V}" if rand_aligned else f"gs[32 * (v_ext[{RD - 1}] ? {V - 1} : tail) +: 32]"};{nl}' if active_rand else ''}{stream_g_update}        if (rst) begin
            op <= 0; run <= 0; v <= 0; put <= 0; i <= 0; j <= 0; k <= 0; o <= 0;{' g <= seed;' if has_rand else ''}
        end else if (run) begin  // read a column
            if (j <= jend) k <= k + 1;
            j <= j == jmax ? 0 : j + 1;
            if (j == jmax) begin i <= i + 1; run <= i != imax; end
        end else if (v_ext[{RD} + deep] && !v_ext[{RD - 1} + deep])  // the last result is being stored
            op <= op == {len(ops) - 1} ? {first} : op + 1;
        else if (v == 0 && op1 == op && (op != {first} || {'in_done' if vec_in else 'start'}) && !store_wbusy) begin  // begin
            i <= 0; j <= 0; k <= base; o <= {'wbase' if has_multi_rbank else '0'}; run <= 1;
        end
    end

    assign ready = op == {first} && !run && v == 0 && {ready_drain_expr}{' && !rst && op1 == op && !in_done' if vec_in else (' && !rst && op1 == op' if not m.state else '')};
    assign valid = v[{RD + 1}] && op == {emit};
    assign y = t3;
endmodule

{bank_module}
'''
    files = {'permacast.v': verilog}
    if not tiny:
        if mat_data is not None:
            def _fmt_hex(arr):
                mask = (1 << M) - 1
                return '\n'.join(f'{sum((v & mask) << p * M for p, v in enumerate(row)):x}'
                                 for row in arr.tolist()) + '\n'
            if mat_split is not None:
                m_half, _ = mat_split
                files[mat_hex.replace('.hex', '0.hex')] = _fmt_hex(mat_data[:m_half])
                files[mat_hex.replace('.hex', '1.hex')] = _fmt_hex(mat_data[m_half:])
            else:
                files[mat_hex] = _fmt_hex(mat_data)
        for n, c in const.items():
            if layout[n] == 'matmul' or n in c_bank:
                continue
            w = width[n]
            files[f'{n}.hex'] = '\n'.join(f'{sum((v & (1 << w) - 1) << p * w for p, v in enumerate(row)):x}'
                                          for row in c.tolist()) + '\n'
        for hname, (bdata, bw) in cb_hex.items():
            files[hname] = '\n'.join(f'{sum((v & (1 << bw) - 1) << p * bw for p, v in enumerate(row)):x}'
                                     for row in bdata.tolist()) + '\n'
        if ep_mul_data is not None:
            files['0_ep_mul.hex'] = '\n'.join(f'{sum((v & (1 << EM) - 1) << p * EM for p, v in enumerate(row)):x}'
                                              for row in ep_mul_data.tolist()) + '\n'
        if ep_add_data is not None:
            files['0_ep_add.hex'] = '\n'.join(f'{sum((v & (1 << EA) - 1) << p * EA for p, v in enumerate(row)):x}'
                                              for row in ep_add_data.tolist()) + '\n'
    if macros:
        m_lines = [
            '// Behavioral simulation models for --macros external ROMs (RD=2) and 1RW SRAMs (RD=1).',
            '// Replace this file with PDK-specific wrappers (e.g. boards/gf180_rom.py + foundry SRAM) for silicon.',
        ]
        for rs in rom_specs:
            ab = index(rs['depth'])
            m_lines += [
                f"module {rs['name']} (",
                '    input  wire clk,',
                '    input  wire cen,',
                f"    input  wire [{ab - 1}:0] addr,",
                f"    output reg  [{rs['width'] - 1}:0] q",
                ');',
                f"    reg [{rs['width'] - 1}:0] mem [0:{rs['depth'] - 1}];",
                f'    initial $readmemh("{rs["hex"]}", mem);',
                '    reg cen_q;',
                f'    reg [{ab - 1}:0] addr_q;',
                '    always @(posedge clk) begin',
                '        cen_q <= cen;',
                '        if (!cen) addr_q <= addr;',
                '        if (!cen_q) q <= mem[addr_q];',
                '    end',
                'endmodule',
                '',
            ]
        if sram_specs:
            m_lines += [
                'module permacast_sram #(',
                '    parameter DEPTH = 256,',
                '    parameter WIDTH = 8,',
                '    parameter ID    = 0',
                ') (',
                '    input  wire clk,',
                '    input  wire rst,',
                '    input  wire cen,',
                '    input  wire we,',
                '    input  wire [((DEPTH > 1) ? $clog2(DEPTH) : 1) - 1:0] addr,',
                '    input  wire [WIDTH - 1:0] d,',
                '    output reg  [WIDTH - 1:0] q',
                ');',
                '    reg [WIDTH - 1:0] mem [0:DEPTH - 1];',
                '    always @(posedge clk) begin',
                '        if (!cen && !rst) begin',
                '            if (we) mem[addr] <= d;',
                '            else    q <= mem[addr];',
                '        end',
                '    end',
                'endmodule',
                '',
            ]
        files['permacast_macros.v'] = '\n'.join(m_lines)
        files['macros.json'] = json.dumps({
            'lanes': {'matrix': L, 'vector': V, 'unroll': U},
            'io': {'in_len': size[m.input], 'out_len': size[m.output], 'out_bytes': out_b},
            'roms': rom_specs,
            'srams': sram_specs,
        }, indent=2) + '\n'
    return files


if __name__ == '__main__':
    flags = {a for a in sys.argv[1:] if a.startswith('--')}
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    if any(a in ('-h', '--help') for a in sys.argv[1:]) or len(args) < 2 or not flags.issubset({'--tiny', '--macros'}):
        print('usage: python compile.py model.pc out [matrix lanes [vector lanes [unroll]]] [--tiny | --macros]')
        sys.exit(0 if any(a in ('-h', '--help') for a in sys.argv[1:]) else 2)
    model, out = Model(open(args[0]).read()), Path(args[1])
    out.mkdir(exist_ok=True)
    for name, text in compile(model, *map(int, args[2:]), tiny='--tiny' in flags, macros='--macros' in flags).items():
        (out / name).write_text(text)
