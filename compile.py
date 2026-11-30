"""Compile a Permacast model to Verilog.

python compile.py model.pc out [matrix lanes [vector lanes]] [--tiny]

The circuit packs all constant matrices for matmul into one read-only memory
and shares vector memories across vectors whose lifetimes do not overlap, each
as wide as the bounds of its values require. It runs the operations of the model
in order. A vector that only elementwise operations make and read has no memory
or operation of its own: each vector lane computes it in a pipeline of
registers, one operation a tick, and the operation that reads it stores its
results as many ticks later.

With --tiny (ASIC / Tiny Tapeout mode), constants are emitted directly as
combinational logic ROMs inside permacast.v (no .hex files), and at 1x1 lanes
any output matmul + sampling + argmax tail is streamed one element at a time
into a running argmax so large output vectors are never materialized in RAM.

Its lanes work side by side, in two kinds, each a power of two. Matrix lanes
only multiply and add: each sums a row of a matrix product, a weight a tick,
then goes on to the next while a store engine stores the sums. Vector lanes
do everything else, and are no more in number. A word of a vector holds an
element for each vector lane, and every operation takes a tick per word,
except the output, which takes a tick per element.
"""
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


def compile(m, matrix=1, vector=None, tiny=False):
    """The files of the circuit for a model, with its matrix and vector lanes:
    permacast.v and a .hex file per constant (mat.hex for all matmul matrices).
    With tiny=True, constants become combinational logic ROMs inside permacast.v
    and 1x1 models fuse any qualifying matmul->argmax tail to avoid large RAMs."""
    L, V = matrix, vector or vector_lanes(matrix)
    lv = V.bit_length() - 1
    assert L == 1 << L.bit_length() - 1 and V == 1 << lv, 'lanes must be powers of two'
    assert V <= L, 'there must be no more vector lanes than matrix lanes'
    S = L // V  # the words of a vector that the sums of the matrix lanes fill
    vec_in = bool(m.shape[m.input])
    size = {n: prod(s) for n, s in m.shape.items()}
    stream = find_stream_argmax(m, size) if (tiny and L == 1 and V == 1) else None
    code = [(y, op, args) for y, op, args in m.code if not (stream and y in stream['nodes'])]
    active_rand = {y: v for y, v in m.rand.items() if not (stream and stream['rand'] and y == stream['rand'][0])}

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
    for n in [*m.state, *m.next.values(), *active_rand, m.output, *([m.input] if vec_in else [])]:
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
        c = np.pad(c, ((0, words(rows, L) * L - rows), (0, 0)))
        return c.reshape(-1, L, cols).transpose(0, 2, 1).reshape(-1, L)

    const = {n: contents(n) for n in layout if n in m.const}
    depth = {n: len(const[n]) if n in const else words(size[n]) for n in layout}
    depth.update({y: words(size[y], L) * S for y, op, _ in code if op == 'matmul'})  # whole rows of sums
    width = {n: bits(*m.range[n]) for n in m.range}
    mats = [n for n in layout if layout[n] == 'matmul']
    M = max([width[n] for n in mats] + [1])  # every matrix for matmul is stored this wide
    width.update({n: M for n in mats})
    mat_offset, mat_rows = {}, 0
    for n in mats:
        mat_offset[n] = mat_rows
        mat_rows += len(const[n])
    mat_data = np.concatenate([const[n] for n in mats]) if mats else None
    mat_hex = 'mat.hex' if 'mat' not in const or layout['mat'] == 'matmul' else '0_mat.hex'

    # Pack non-constant vectors whose lifetimes do not overlap into shared RAM
    # slots, and alias a state's next value onto the state when it is safe to
    # update in place and skip the copy.
    sources = {}
    for y, op, args in code:
        if stream and y == stream['choice']:
            sources[y] = {stream['mat_w'], stream['mat_x']}
            continue
        direct = {a for a in args if isinstance(a, str) and (vec_in or a != m.input)}
        sources[y] = set().union(*(sources[a] if a in inline else {a} for a in direct)) if op in ELEMENTWISE else direct
    step_ops = [('rand', y, set()) for y in active_rand]
    step_ops += [('stream_argmax' if (stream and y == stream['choice']) else op, y, sources[y])
                 for y, op, _ in code if y not in inline]
    step_ops.append(('out', None, {m.output}))
    step_ops += [('next', h, {a}) for h, a in m.next.items()]
    born = {y: i for i, (op, y, _) in enumerate(step_ops) if y is not None and op != 'next'}
    uses = {n: [i for i, (_, _, r) in enumerate(step_ops) if n in r] for n in layout}
    op_kind = {y: op for op, y, _ in step_ops if y is not None and op != 'next'}

    # States updated in place: h is never read after a is computed, and if a
    # reads h it does so one aligned word at a time.
    in_place, claimed = {}, set()
    for h, a in m.next.items():
        if a in m.state or a in m.const or a == m.input or a in claimed:
            continue
        k = born[a]
        if any(u > k for u in uses[h]):
            continue
        if h in step_ops[k][2] and op_kind[a] not in (*ELEMENTWISE, 'take'):
            continue
        in_place[h] = a
        claimed.add(a)

    # Recompute step uses with eliminated next ops dropped, then build exact
    # live intervals [start, end] for each RAM vector.
    active = [(op, y, r) for op, y, r in step_ops if not (op == 'next' and y in in_place)]
    P = len(active)
    born = {y: i for i, (op, y, _) in enumerate(active) if y is not None and op != 'next'}
    uses = {n: [i for i, (_, _, r) in enumerate(active) if n in r] for n in layout}
    next_at = {h: i for i, (op, h, _) in enumerate(active) if op == 'next'}
    intervals = {}  # vector -> list of (start, end, is_matmul, in_place_writer)
    for h in m.state:
        segs = [(-1, max(uses[h], default=-1), False, False)]
        if h in next_at:
            segs.append((next_at[h], P, False, False))
        intervals[h] = segs
    if vec_in:
        intervals[m.input] = [(-1, max(uses[m.input], default=-1), False, False)]
    for n in [n for n, how in layout.items() if how == 'vector' and n not in m.const and n not in m.state and n != m.input]:
        end = P if n in claimed else max(uses[n], default=born[n])
        intervals[n] = [(born[n], end, op_kind[n] == 'matmul', op_kind[n] in (*ELEMENTWISE, 'take'))]

    def compatible(segs_a, segs_b):
        for b1, d1, mm1, ip1 in segs_a:
            for b2, d2, mm2, ip2 in segs_b:
                if d1 < b2 or d2 < b1:
                    continue
                if d1 == b2 and ip2 and not mm1:
                    continue
                if d2 == b1 and ip1 and not mm2:
                    continue
                return False
        return True

    slots, slot, slot_segs, s_depth, s_width = [], {}, {}, {}, {}

    def assign(n, s):
        if s not in slot_segs:
            slots.append(s)
            slot_segs[s], s_depth[s], s_width[s] = [], 0, 0
        slot[n] = s
        slot_segs[s].extend(intervals[n])
        s_depth[s] = max(s_depth[s], depth[n])
        s_width[s] = max(s_width[s], width[n])

    for h in m.state:
        assign(h, h)
    for h, a in in_place.items():
        assign(a, h)
    temps = [n for n in intervals if n not in slot]
    for n in sorted(temps, key=lambda n: (width[n], depth[n]), reverse=True):
        best, best_cost = None, depth[n] * width[n]
        for s in slots:
            if not compatible(intervals[n], slot_segs[s]):
                continue
            cost = max(s_depth[s], depth[n]) * max(s_width[s], width[n]) - s_depth[s] * s_width[s]
            if cost < best_cost:
                best, best_cost = s, cost
        assign(n, best or n)

    sid = {s: i + 1 for i, s in enumerate(slots)}
    S_BITS = index(len(slots) + 1)

    W = max(width[n] for n in layout)  # the widest value in memory
    A = max([width[y] for y, op, _ in m.code if op == 'matmul'] + [1])  # the widest sum
    X = 1 if vec_in else index(m.range[m.input][1] + 1)
    K = index(max([mat_rows] + [depth[n] for n in layout if layout[n] == 'row'] + [1]))
    J2 = f'j2[{lv - 1}:0]' if lv else '0'  # the vector lane of column j2
    LV = max(lv, 1)  # the width of an index into a word of a vector

    def mem(n):
        return slot[n] if n in slot else n

    def stride(n):
        return s_width[slot[n]] if n in slot else width[n]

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
    op_muls, mul_users, op_i = {}, {}, len(m.state) + len(active_rand)
    for y, op, args in code:
        if y not in inline:
            ms = set().union(*(inline_muls[a] for a in args if isinstance(a, str) and a in inline_muls))
            if ms:
                op_muls[op_i] = ms
                for name in ms:
                    mul_users.setdefault(name, []).append(op_i)
            op_i += 1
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

    for h in m.state:
        operation(f'clear {h}', h, words(size[h]), 1)
    first = len(ops)
    for y, (n, b) in active_rand.items():  # lane p takes the draw gs holds for it
        operation(f'rand {y} {n} {b}', y, words(n), 1, '', f'gs[p*32 + {32 - b} +: {b}]',
                  tail=n - (words(n) - 1) * V - 1)
    draws = ' || '.join(f'op == {i}' for i in range(first, len(ops))) or '0'
    stored = {}  # for each vector the store engine stores, the matrix product that makes it
    stream_op = None
    for y, op, (a, *rest) in code:
        if stream and y == stream['choice']:
            b, cols = stream['mat_x'], size[stream['mat_x']]
            read = f"base = {K}'d{mat_offset[stream['mat_w']]}; a = j >> {lv}; t = {lane(b, J2)}; "
            stream_op = len(ops)
            operation(f"stream_argmax {y} {stream['mat_w']} {b}", y, stream['N'], max(cols, S),
                      read, end=cols - 1, late=3)
            continue
        comment, rows = ' '.join(map(str, (op, y, a, *rest))), words(size[y])
        if op == 'row':
            operation(comment, y, rows, 1, f"base = x[{X - 1}:0] * {K}'d{rows}; ", lane(a, 'p'))
        elif op == 'matmul':  # a row of the matrix lanes takes at least the S ticks the store engine needs
            b, cols, groups = rest[0], size[rest[0]], words(size[y], L)
            read = f"base = {K}'d{mat_offset[a]}; a = j >> {lv}; t = {lane(b, J2)}; "
            stored[y] = len(ops)
            operation(comment, y, groups, max(cols, S), read, end=cols - 1, late=1)
        elif op == 'take':  # each vector lane reads its own copy of the table
            b, i = rest[0], min(width[rest[0]], index(size[a]))  # the index, from the low bits of an element of b
            lookups.setdefault(a, []).append(f'{len(ops)}: q_{a} <= m_{a}[d_{mem(b)}[p*{stride(b)} +: {i}]];')
            operation(comment, y, rows, 1, '', f'q_{a}', late=1)
        elif op == 'argmax':  # a word a tick, against best, the largest element so far, in ix
            n = size[a]
            read = 'a = j; ' + ''.join(f'u[{p * W} +: {W}] = {lane(a, p)}; ' for p in range(V))
            operation(comment, y, 1, words(n), read, f'better ? at{2 * V - 2} : ix', late=1 + lv,  # and a tick a round
                      tail=n - (words(n) - 1) * V - 1)
        else:  # on vectors as late as the latest it reads
            k = max(late.get(n, 0) for n in [a, *rest])
            if op == 'mul':
                ea, eb = (a, rest[0]) if width[a] >= width[rest[0]] else (rest[0], a)
                if y in inline:
                    late[y] = k + 1
                    if y in mul_slot:
                        slot_cases[mul_slot[y]].append((mul_users[y], at(ea, k), at(eb, k),
                                                        width[ea], width[eb], width[y]))
                    continue
                comb_muls.append((len(ops), at(ea, k), at(eb, k), width[ea], width[eb], width[y]))
                operation(comment, y, rows, 1, '', 'cmp', late=k)
                continue
            if op == 'shr':
                result = f'{at(a, k)} >>> {rest[0]}'
            elif op == 'clamp':  # limits outside the bounds of a never apply
                w, e = width[a], at(a, k)
                lo, hi = (f"{w}'sh{v & (1 << w) - 1:x}"
                          for v in (max(rest[0], m.range[a][0]), min(rest[1], m.range[a][1])))
                result = f'{e} < {lo} ? {lo} : {e} > {hi} ? {hi} : {e}'
            else:
                result = f'{at(a, k)} {SIGN[op]} {at(rest[0], k)}'
            if y in inline:  # combinational in tiny mode, or a register a tick later
                if tiny:
                    late[y] = k
                    computed.append(f'        wire signed [{width[y] - 1}:0] v_{y} = {result};')
                else:
                    late[y] = k + 1
                    computed.append(f'        reg signed [{width[y] - 1}:0] v_{y}; '
                                    f'always @(posedge clk) v_{y} <= {result};')
            else:
                operation(comment, y, rows, 1, '', result, late=k)
    mul_decls, mul_logic = [], []
    for s, sc in enumerate(slot_cases):
        wa, wb, wy = max(c[3] for c in sc), max(c[4] for c in sc), max(c[5] for c in sc)
        mul_decls.append(f'        reg signed [{wy - 1}:0] mp_{s};')
        arms = [f'                {", ".join(map(str, ois))}: begin ma_{s} = {ea}; mb_{s} = {eb}; end'
                for ois, ea, eb, _, _, _ in sc]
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
    emit = len(ops)
    operation(f'out {m.output}', None, 1, size[m.output], f'a = j >> {lv}; t = {lane(m.output, J2)}; ', late=1)
    for h, a in m.next.items():
        if h not in in_place:
            operation(f'next {h} {a}', h, words(size[h]), 1, '', lane(a, 'p'))
    N = index(max([o[2] for o in ops] + [o[3] for o in ops] + list(depth.values()) + list(s_depth.values()) + [V + 1]))

    memories, reads, wires, packs, tables, fixed, wslots, cases, results = [], [], [], [], [], [], [], [], []
    emitted_roms = set()
    if mats:
        if tiny:
            memories.append(rom_func('mat', mat_data, M))
            memories.append(f'    reg [{L * M - 1}:0] mat_q, mat_d;')
            reads.append(f'        mat_q <= rom_mat(k[{index(mat_rows) - 1}:0]); mat_d <= mat_q;')
        else:
            memories.append(f'    reg [{L * M - 1}:0] mat_m [0:{mat_rows - 1}], mat_q, mat_d;')
            memories.append(f'    initial $readmemh("{mat_hex}", mat_m);')
            reads.append(f'        mat_q <= mat_m[k[{index(mat_rows) - 1}:0]]; mat_d <= mat_q;')
    for n, how in layout.items():
        if how == 'matmul' or n in slot:
            continue
        w, address = width[n], {'vector': 'a', 'row': 'k'}[how] if how != 'table' else None
        if how == 'table':  # a copy in each vector lane (or shared logic ROM in tiny mode)
            if tiny:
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
        if tiny:
            memories.append(rom_func(n, const[n], w))
            emitted_roms.add(n)
            memories.append(f'    reg [{V * w - 1}:0] q_{n}, d_{n};')
            reads.append(f'        q_{n} <= rom_{n}({address}[{index(depth[n]) - 1}:0]); d_{n} <= q_{n};')
        else:
            memories.append(f'    reg [{V * w - 1}:0] m_{n} [0:{depth[n] - 1}], q_{n}, d_{n};')
            memories.append(f'    initial $readmemh("{n}.hex", m_{n});')
            reads.append(f'        q_{n} <= m_{n}[{address}[{index(depth[n]) - 1}:0]]; d_{n} <= q_{n};')
    stream_block = ''
    stream_g_update = ''
    if stream is not None:
        for cn in [*stream['const_vecs'], *stream['const_tabs']]:
            if cn not in emitted_roms:
                memories.append(rom_func(cn, m.const[cn].reshape(-1, 1), width[cn]))
                emitted_roms.add(cn)
        s_ib = index(stream['N'])
        s_tw = width[stream['target']]
        s_exprs = [f"    wire signed [{width[stream['mat_y']] - 1}:0] s_{stream['mat_y']} = $signed(outs_w[{width[stream['mat_y']] - 1}:0]);"]
        for cn in stream['const_vecs']:
            cw = width[cn]
            cab = index(len(m.const[cn]))
            s_exprs.append(f"    wire signed [{cw - 1}:0] s_{cn} = $signed(rom_{cn}(i4[{cab - 1}:0]));")
        if stream['rand']:
            rn, rb = stream['rand']
            rw = width[rn]
            s_exprs.append(f"    wire signed [{rw - 1}:0] s_{rn} = $signed({{{rw - rb}'d0, g1[31:{32 - rb}]}});")
            stream_g_update = f'        if (put[4] && op == {stream_op}) g <= g1;\n'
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
            + f'    reg signed [{s_tw - 1}:0] s_val, s_best;\n'
            + f'    reg [{s_ib - 1}:0] s_idx, s_ix;\n'
            + f'    wire s_better = (s_idx == 0) || (s_val > s_best);\n'
            + f'    wire [{s_ib - 1}:0] s_win = s_better ? s_idx : s_ix;\n'
            + f'    always @(posedge clk) begin\n'
            + f'        if (put[4] && op == {stream_op}) begin s_val <= s_{stream["target"]}; s_idx <= i4[{s_ib - 1}:0]; end\n'
            + f'        if (put[5] && op == {stream_op}) begin s_best <= s_better ? s_val : s_best; s_ix <= s_win; end\n'
            + f'    end\n'
        )
    in_block = ''
    in_slot = slot[m.input] if vec_in else None
    if vec_in:
        in_n, in_w, in_sw, in_sd = size[m.input], width[m.input], s_width[in_slot], s_depth[in_slot]
        in_bits, in_ab = index(in_n + 1), index(in_sd)
        in_val = (f'{{{{{in_sw - in_w}{{x[{in_w - 1}]}}}}, x[{in_w - 1}:0]}}'
                  if in_sw > in_w else f'x[{in_sw - 1}:0]')
        def _in_addr(src):
            return f'{{{{{in_ab - in_bits}{{1\'b0}}}}, {src}}}' if in_ab > in_bits else f'{src}[{in_ab - 1}:0]'
        if V == 1:
            in_pack = (
                f'    wire [{in_sw - 1}:0] in_word = {in_val};\n'
                f'    wire in_we = in_take;\n'
                f'    wire [{in_ab - 1}:0] in_wa = {_in_addr("in_idx")};\n'
                f'    always @(posedge clk) begin\n'
                f'        if (rst) in_idx <= 0;\n'
                f'        else if (in_take) in_idx <= in_idx + 1;\n'
                f'        else if (v == 0 && op1 == op && op == {first} && in_done && (left == 0 || dest != wslot)) in_idx <= 0;\n'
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
                f'        else if (v == 0 && op1 == op && op == {first} && in_done && (left == 0 || dest != wslot)) in_idx <= 0;\n'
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
    for s in slots:
        sw, sd = s_width[s], s_depth[s]
        memories.append(f'    reg [{V * sw - 1}:0] m_{s} [0:{sd - 1}], q_{s}, d_{s};')
        reads.append(f'        q_{s} <= m_{s}[a[{index(sd) - 1}:0]]; d_{s} <= q_{s};')
        has_mat = any(slot[y] == s for y in stored)
        has_stream = stream is not None and slot[stream['choice']] == s
        writers = ' || '.join(f'op == {i}' for i, o in enumerate(ops)
                              if o[1] in slot and slot[o[1]] == s and i != stored.get(o[1]) and i != stream_op)
        if has_mat:
            elem = lambda p: f'outs_w[{p * A} +: {sw}]' if sw <= A else f"{{{sw - A}'d0, outs_w[{p * A} +: {A}]}}"
            packed = ', '.join(elem(p) for p in reversed(range(V)))
            reads.append(f'        if (left != 0 && dest == {sid[s]}) m_{s}[oa[{index(sd) - 1}:0]] <= {{{packed}}};')
        if has_stream:
            prefix = 'else ' if has_mat else ''
            s_ib = index(stream['N'])
            pad = f"{sw - s_ib}'d0, " if sw > s_ib else ''
            val_expr = f'{{{pad}s_win}}' if sw > s_ib else f's_win[{sw - 1}:0]'
            reads.append(f'        {prefix}if (put[5] && op == {stream_op}) m_{s}[0] <= {val_expr};')
        if writers:
            prefix = 'else ' if (has_mat or has_stream) else ''
            reads.append(f'        {prefix}if (put[2 + deep] && ({writers})) m_{s}[o[{index(sd) - 1}:0]] <= r_{s};')
            wires.append(f'    wire [{V * sw - 1}:0] r_{s};')
            packs.append(f'        assign r_{s}[p*{sw} +: {sw}] = r[{sw - 1}:0];')
        if s == in_slot:
            prefix = 'else ' if (has_mat or has_stream or writers) else ''
            reads.append(f'        {prefix}if (in_we) m_{s}[in_wa] <= in_word;')
    T = 2 + max(o[7] for o in ops)  # the stage of the latest result
    for i, (comment, y, rows, cols, read, result, end, lag, tail) in enumerate(ops):
        fixed.append(f"            {i}: begin imax <= {N}'d{rows - 1}; jmax <= {N}'d{cols - 1}; "
                     + ('' if end is None else f"jend <= {N}'d{end}; mat <= 1; ")
                     + (f"deep <= {N}'d{lag}; " if lag else '') + (f"tail <= {LV}'d{tail}; " if tail else '')
                     + f'end  // {comment}')
        if y in slot:
            wslots.append(f"            {i}: wslot <= {S_BITS}'d{sid[slot[y]]};")
        if read:
            cases.append(f'            {i}: begin {read}end')
        if result != '0':
            results.append(f'                {i}: r = {result};')
    # Matrix lanes are grouped into banks of B lanes in a keep_hierarchy
    # submodule so replicated operand/control registers stay unmerged and
    # fanout stays O(1) at 512 and 1,024 lanes. Weights of up to three bits
    # reduce to one mux and one add/sub per lane using precomputed 3*t.
    B = min(L, BANK)
    G = L // B
    if M <= 3:
        if M == 1:
            mag_line = f"        wire [{A - 1}:0] term = w[0] ? ~bt3 : {A}'d0;"
            sub = 'w[0]'
        elif M == 2:
            mag_line = (f"        wire signed [{A - 1}:0] mag = w[0] ? bt3 : (w[1] ? bt3 <<< 1 : {A}'sd0);\n"
                        f'        wire [{A - 1}:0] term = w[1] ? ~mag : mag;')
            sub = 'w[1]'
        else:
            mag_line = (f"        wire signed [{A - 1}:0] mag = w[1:0] == 2'd0 ? (w[2] ? bt3 <<< 2 : {A}'sd0) : "
                        f"w[1:0] == (w[2] ? 2'd3 : 2'd1) ? bt3 : w[1:0] == 2'd2 ? bt3 <<< 1 : bt3x;\n"
                        f'        wire [{A - 1}:0] term = w[2] ? ~mag : mag;')
            sub = 'w[2]'
        mac_body = (f'{mag_line}\n'
                    f"        wire [{A - 1}:0] acc = bzero3 ? {A}'d0 : b_accs[p*{A} +: {A}];\n"
                    f'        wire [{A}:0] sum = {{acc, {sub}}} + {{term, {sub}}};\n'
                    f'        assign b_sums[p*{A} +: {A}] = sum[{A}:1];')
    else:
        acc_expr = f"(bzero3 ? {A}'sd0 : $signed(b_accs[p*{A} +: {A}]))"
        mac_body = f'        assign b_sums[p*{A} +: {A}] = {acc_expr} + $signed(w) * bt3;'
    ta3_wire = f'    wire signed [{A - 1}:0] ta3 = ta + (ta <<< 1);\n' if M == 3 else ''
    ta3_port = f'    input signed [{A - 1}:0] ta3,\n' if M == 3 else ''
    ta3_arg = ' ta3,' if M == 3 else ''
    bt3x_decl = f'    reg signed [{A - 1}:0] bt3x;\n' if M == 3 else ''
    bt3x_assign = ' bt3x <= ta3;' if M == 3 else ''
    # For argmax, a tournament between the lanes of u3, a round a tick, in which
    # the first of equal elements wins and lanes past the end of the last word
    # come last. Each entrant carries the index of its element, and whether it
    # is from the first word.
    IX, MIN, rounds = N + lv, f"{W}'sh{1 << W - 1:x}", []
    for p in range(V):
        value = f"v[2] || {p} <= tail3 ? $signed(u3[{p * W} +: {W}]) : {MIN}" if p else f'u3[{W - 1}:0]'
        rounds.append(f'    wire signed [{W - 1}:0] max{p} = {value};\n'
                      f'    wire [{IX - 1}:0] at{p} = j3 * {V} + {p};\n'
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
    nl = '\n'
    out_b = out_bytes_for(*m.range[m.output])
    verilog = f'''\
// Generated by compile.py, with {L} matrix lanes and {V} vector lanes.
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
    reg [{N - 1}:0] i, j, i1, i2, i3, i4, j1, j2, j3, o;
    reg [{K - 1}:0] k;
    reg [{T}:1] v, put;
    reg run, zero3;
    integer s;
    reg signed [{W - 1}:0] t3;
    reg [{L * M - 1}:0] w3;
    reg [{V * W - 1}:0] u3;
    reg [{LV - 1}:0] tail3;
    reg [31:0] g;
    function [31:0] xorshift(input [31:0] g0);
        reg [31:0] z;
        begin z = g0 ^ (g0 << 13); z = z ^ (z >> 17); xorshift = z ^ (z << 5); end
    endfunction
    wire [31:0] {", ".join(f"g{n + 1} = xorshift(g{n or ''})" for n in range(V))};
    wire [{32 * V - 1}:0] gs = {{{", ".join(f"g{n}" for n in range(V, 0, -1))}}};

    // The store engine: left words of outs_w, the sums of a row of the matrix
    // lanes, to store at word oa of RAM slot dest.
    wire [{L * A - 1}:0] outs_w;
    wire [{L * A - 1}:0] outs_next = outs_w >> {V * A};
    reg [{index(S + 1) - 1}:0] left;
    reg [{N - 1}:0] oa;
    reg [{S_BITS - 1}:0] dest;

    // The constants of each operation, from op1, a copy of op that feeds them
    // alone, two ticks after the operation is reached and before it begins: its
    // last row and column, the column jend of the last product of a matrix, mat:
    // it is a matrix product, the ticks deep by which its results lag stage 2,
    // the elements less one in the last word, tail, and the RAM slot wslot it
    // writes.
    reg [{N - 1}:0] imax, jmax, jend, deep;
    reg [{LV - 1}:0] tail;
    reg [{S_BITS - 1}:0] wslot;
    reg [{index(len(ops)) - 1}:0] op1;
    reg mat;
    always @(posedge clk) begin
        op1 <= rst ? ~{index(len(ops))}'d0 : op;
        imax <= 0; jmax <= 0; jend <= ~{N}'d0; mat <= 0; deep <= 0; tail <= 0;
        case (op1)
{nl.join(fixed)}
        endcase
        wslot <= 0;  // from op, so valid on the cycle op1 == op for the store-engine hazard guard
        case (op)
{nl.join(wslots)}
        endcase
    end

    // What each operation reads: the word a, the first word base of its matrix,
    // and from d, t, an element, and u, the word for argmax.
    reg [{N - 1}:0] a;
    reg [{K - 1}:0] base;
    reg signed [{W - 1}:0] t;
    reg [{V * W - 1}:0] u;
    always @* begin
        a = i; base = 0; t = 0; u = 0;
        case (op)
{nl.join(cases)}
        endcase
    end
{in_block}
    always @(posedge clk) begin
{nl.join(reads)}
    end

    // The matrix lanes, split into banks of {B} in keep_hierarchy submodules so
    // broadcast operand and control fanout stays O(1) at 512 and 1,024 lanes.
    wire signed [{A - 1}:0] ta = t;
{ta3_wire}    wire zero2 = j2 == 0, keep2 = j2 > jend;
    wire v2 = 3 <= 2 + deep && v[2], put2 = v2 && put[2] && mat;
    wire shift_next = {"(put[3] && mat) ? 1'b1 : (left > 1)" if S > 1 else "1'b0"};
    genvar b, p;
    generate for (b = 0; b < {G}; b = b + 1) begin : bank
        permacast_bank u (
            clk, rst, zero2, keep2, v2, put2, shift_next,
            ta,{ta3_arg} w3[b*{B * M} +: {B * M}],
            outs_next[b*{B * A} +: {B * A}], outs_w[b*{B * A} +: {B * A}]
        );
    end endgenerate
    always @(posedge clk) begin
        if (left != 0) begin oa <= oa + 1; left <= left - 1; end
        if (put[3] && mat{'' if stream_op is None else f' && op != {stream_op}'}) begin oa <= i3 * {S}; left <= {S}; dest <= wslot; end
        if (rst) left <= 0;
    end
{stream_block}

    // For argmax: the largest element of each word, from the tournament, and
    // better: it is the largest so far, which is best, at ix.
{nl.join(rounds)}
    reg signed [{W - 1}:0] best;
    reg [{IX - 1}:0] ix;
    wire better = first{2 * V - 2} || max{2 * V - 2} > best;

    // Each vector lane: its result r, the vectors it computes where they are
    // read, with the registers that delay them, and its copy of each table.
{nl.join(wires)}
    generate for (p = 0; p < {V}; p = p + 1) begin : lane
        reg signed [{W - 1}:0] r;
{"".join(f"{c}{nl}" for c in computed + tables)}        always @* begin
            r = 0;
            case (op)
{nl.join(results)}
            endcase
        end
{nl.join(packs)}
    end endgenerate

    always @(posedge clk) begin
        v[1] <= run; put[1] <= run && j == jmax;
        for (s = 2; s <= {T}; s = s + 1) begin  // only as far as the stage of the results of op
            v[s] <= s <= 2 + deep && v[s - 1]; put[s] <= s <= 2 + deep && put[s - 1];
        end
        i1 <= i; i2 <= i1; i3 <= i2; i4 <= i3; j1 <= j; j2 <= j1; j3 <= j2; zero3 <= j2 == 0;
        t3 <= t; w3 <= {'mat_d' if mats else '0'}; u3 <= u; tail3 <= tail;
        if (put[2 + deep]) o <= o + 1;
        if (better) begin best <= max{2 * V - 2}; ix <= at{2 * V - 2}; end
        if (v[2] && ({draws})) g <= gs[32 * (v[1] ? {V - 1} : tail) +: 32];  // as many draws as lanes took
{stream_g_update}        if (rst) begin
            op <= 0; run <= 0; v <= 0; put <= 0; g <= seed;
        end else if (run) begin  // read a column
            if (j <= jend) k <= k + 1;
            j <= j == jmax ? 0 : j + 1;
            if (j == jmax) begin i <= i + 1; run <= i != imax; end
        end else if (v[2 + deep] && !v[1 + deep])  // the last result is being stored
            op <= op == {len(ops) - 1} ? {first} : op + 1;
        else if (v == 0 && op1 == op && (op != {first} || {'in_done' if vec_in else 'start'}) && (left == 0 || dest != wslot)) begin  // begin
            i <= 0; j <= 0; k <= base; o <= 0; run <= 1;
        end
    end

    assign ready = op == {first} && !run && v == 0 && left == 0{' && !rst && op1 == op && !in_done' if vec_in else (' && !rst && op1 == op' if not m.state else '')};
    assign valid = v[3] && op == {emit};
    assign y = t3;
endmodule

(* keep_hierarchy *)
module permacast_bank (
    input clk, rst, zero2, keep2, v2, put2, shift_next,
    input signed [{A - 1}:0] ta,
{ta3_port}    input [{B * M - 1}:0] bw3,
    input [{B * A - 1}:0] shift_in,
    output reg [{B * A - 1}:0] b_outs
);
    reg signed [{A - 1}:0] bt3;
{bt3x_decl}    reg bzero3, bkeep3, bv3, bput3, bshift;
    reg [{B * A - 1}:0] b_accs;
    wire [{B * A - 1}:0] b_sums, b_full = bkeep3 ? b_accs : b_sums;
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
endmodule
'''
    files = {'permacast.v': verilog}
    if not tiny:
        if mat_data is not None:
            files[mat_hex] = '\n'.join(f'{sum((v & (1 << M) - 1) << p * M for p, v in enumerate(row)):x}'
                                       for row in mat_data.tolist()) + '\n'
        for n, c in const.items():
            if layout[n] == 'matmul':
                continue
            w = width[n]
            files[f'{n}.hex'] = '\n'.join(f'{sum((v & (1 << w) - 1) << p * w for p, v in enumerate(row)):x}'
                                          for row in c.tolist()) + '\n'
    return files


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--tiny']
    tiny = '--tiny' in sys.argv[1:]
    model, out = Model(open(args[0]).read()), Path(args[1])
    out.mkdir(exist_ok=True)
    for name, text in compile(model, *map(int, args[2:]), tiny=tiny).items():
        (out / name).write_text(text)
