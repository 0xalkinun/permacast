"""Tests for the reference, the CPU baseline, the compiler and the chip.

python test.py    needs a C compiler and Verilator
"""
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from math import prod
from pathlib import Path

import numpy as np

from compile import out_bytes_for, vector_lanes
from ref import Model

ROOT = Path(__file__).parent
EXAMPLE = (ROOT / 'SPEC.md').read_text().split('```')[1]

# The reference: outputs and bounds worked out by hand.
model = Model(EXAMPLE)
for x, y in [(0, [4, -2]), (1, [-4, 3]), (1, [-4, 1])]:
    assert model.step(x).tolist() == y
assert model.range['r'] == (-8, 8)
assert model.range['m'] == (-42, 39)
assert model.range['d'] == (-8, 8)

# Each change to the example must make it invalid.
INVALID = [
    ('permacast 0', 'permacast 1'),
    ('in x 2', 'in x 3'),                       # no row of E for input 2
    ('const g 2\n3 1', 'const g 3\n3 1 1'),     # sizes differ
    ('const g 2\n3 1', 'const g 2\n3 one'),     # not an integer
    ('const g 2\n3 1', 'const g 2\n3 999999999'),  # m can leave 32 bits
    ('clamp c s -4 4', 'clamp c s -5 4'),       # c can leave the range of h
    ('sub d c h', 'sub d c q'),                 # q is not defined
    ('sub d c h', 'sub d.1 c h'),               # d.1 is not a name
    ('sub d c h', 'sub c c h'),                 # c is already defined
    ('sub d c h', 'neg d c'),                   # unknown operation
    ('next h c\n', ''),                         # h has no next
    ('out d\n', ''),                            # no out
    ('out d', 'take t g d\nout d'),             # d can leave the indices of g
    ('out d', 'take t h x\nout d'),             # h is not a constant
    ('out d', 'rand t 2 32\nout d'),            # t can leave 32 bits
]
for old, new in INVALID:
    assert old in EXAMPLE, old
    try:
        Model(EXAMPLE.replace(old, new))
    except ValueError:
        continue
    raise AssertionError(f'accepted: {new!r}')


BUILD = tempfile.TemporaryDirectory()
subprocess.run(['cc', '-O3', '-march=native', '-fwrapv', '-o', f'{BUILD.name}/cpu', ROOT / 'cpu.c'], check=True)


def cpu(text, data, seed, vec=0):
    """What the CPU baseline prints for a model."""
    payload = ('\n'.join(' '.join(map(str, row)) for row in data) + '\n').encode() if vec else bytes(data)
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, 'model.pc').write_text(text)
        return subprocess.run([f'{BUILD.name}/cpu', f'{tmp}/model.pc', str(seed)], input=payload,
                              check=True, capture_output=True).stdout.decode()


def simulate(text, bench, lanes, *runs, tiny=False, vec=0, params=(), extra_files=()):
    """What a testbench writes on each of its runs, each the bytes it reads and
    its settings, for a model compiled with its matrix and vector lanes, in
    Verilator. The simulations are short, so the C++ that Verilator writes is
    built without optimizing."""
    def run(*command):
        result = subprocess.run(command, cwd=tmp, capture_output=True, text=True)
        assert result.returncode == 0, (command, result.returncode, result.stdout + result.stderr)

    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, 'model.pc').write_text(text)
        extra = ['--tiny'] if tiny else []
        run(sys.executable, ROOT / 'compile.py', 'model.pc', '.', *map(str, lanes), *extra)
        written = []
        for name, src in extra_files:
            Path(tmp, name).write_text(src)
            written.append(name)
        top = Path(bench[0]).stem
        srcs = [f if Path(tmp, f).exists() else ROOT / f for f in bench]
        extra_srcs = [w for w in written if w not in bench]
        run('verilator', '--binary', '-Wno-WIDTH', '-j', '0', '-MAKEFLAGS', 'OPT_FAST=-O0 OPT_GLOBAL=-O0',
            *(f'-G{k}={v}' for k, v in params), '--top', top, *srcs, *extra_srcs, 'permacast.v',
            '--Mdir', 'obj', '-o', 'sim')
        outs = []
        for data, settings in runs:
            if vec:
                Path(tmp, 'in').write_text('\n'.join(' '.join(map(str, row)) for row in data) + '\n')
                settings = {**settings, 'vec': vec}
            else:
                Path(tmp, 'in').write_bytes(bytes(data))
            run('./obj/sim', '+in=in', '+out=out', *(f'+{k}={v}' for k, v in settings.items()))
            outs.append(Path(tmp, 'out').read_text())
        return outs


def random_model(rng, out=None):
    """A model of random sizes and constants that uses every operation."""
    i, m, n = (int(v) for v in rng.integers(1, 13, 3))
    if out == 'pick':  # every output must be a valid input
        i = max(i, m)

    def const(name, *shape, high=None):
        high = high or int(rng.choice([1, 9, 100]))
        rows = rng.integers(-high, high + 1, shape).reshape(-1, shape[-1]).tolist()
        return [f'const {name} ' + ' '.join(map(str, shape))] + [' '.join(map(str, r)) for r in rows]

    weights = int(rng.choice([1, 3, 9, 100]))  # the matrices for matmul share a range
    return '\n'.join([
        'permacast 0', f'in x {i}', f'state h {n} -100 100', f'state o {m} -9 9',
        *const('E', i, m), *const('W', n, m, high=weights), *const('R', n, n, high=weights),
        *const('U', n, n, high=weights), *const('b', n), *const('V', m, n, high=weights), *const('T', 8),
        f'rand dice {m} 3', f'rand coin {n} 1',  # coin is never read, but still drawn
        'row e E x', 'matmul p W e', 'matmul r R p', 'matmul q U h', 'add s r q', 'mul t s b',
        'shr u t 3', 'sub v u h', 'clamp w v -100 100', 'next h w', 'matmul y V w', 'take luck T dice',
        'add lucky y luck', 'argmax pick luck', 'mul z lucky o', 'shr f z 2', 'clamp c f -9 9',
        'next o c', f'out {out or rng.choice(["lucky", "pick", "o", "e"])}',
    ]) + '\n', rng.integers(0, i, 20).tolist(), int(rng.integers(2**32))


def outputs(text, data, seed, lanes, tiny=False):
    """The CPU baseline and the compiled model must agree with the reference on
    every output."""
    model = Model(text, seed)
    vec = model.shape[model.input][0] if model.shape[model.input] else 0
    expected = ''.join(' '.join(map(str, model.step(x))) + '\n' for x in data)
    assert cpu(text, data, seed, vec=vec) == expected, text
    assert simulate(text, ['tb.v'], lanes, (data, {'seed': seed}), tiny=tiny, vec=vec) == [expected], (lanes, tiny, text)


JTAG_TB = '''\
/* verilator lint_off INITIALDLY */
module BSCANE2 #(parameter JTAG_CHAIN = 1) (
    output CAPTURE, DRCK, RESET, RUNTEST, SEL, SHIFT, TCK, TDI, TMS, UPDATE,
    input TDO
);
    assign CAPTURE = jtag_tb.j_cap, DRCK = jtag_tb.j_tck, RESET = 1'b0, RUNTEST = 1'b0;
    assign SEL = jtag_tb.j_sel, SHIFT = jtag_tb.j_sh, TCK = jtag_tb.j_tck;
    assign TDI = jtag_tb.j_tdi, TMS = 1'b0, UPDATE = jtag_tb.j_upd;
    assign jtag_tb.j_tdo = TDO;
endmodule

module jtag_tb #(parameter OUT_LEN = 1, parameter OUT_BYTES = 1, parameter OUT_SIGNED = 0);
    reg clk = 0, rst = 1;
    reg j_sel = 0, j_cap = 0, j_sh = 0, j_tck = 0, j_tdi = 0, j_upd = 0;
    wire j_tdo, activity;
    reg [31:0] seed, raw;
    reg [8191:0] path;
    integer in, out, vec, c, v, vi, i, b_idx, e_idx;
    integer signed sval;
    reg [15:0] resp;

    k7_jtag_chip #(0, OUT_LEN, OUT_BYTES) dut (clk, rst, activity);
    always #1 clk = ~clk;

    task tck_pulse;
        begin
            repeat (3) @(posedge clk);
            j_tck <= 1;
            repeat (3) @(posedge clk);
            j_tck <= 0;
        end
    endtask

    task scan16(input [15:0] tx, output [15:0] rx);
        integer k;
        begin
            rx = 0;
            j_sel <= 1; j_cap <= 1; j_sh <= 0; j_upd <= 0;
            tck_pulse;
            j_cap <= 0; j_sh <= 1;
            for (k = 0; k < 16; k = k + 1) begin
                j_tdi <= tx[k];
                rx[k] = j_tdo;
                tck_pulse;
            end
            j_sh <= 0; j_upd <= 1;
            tck_pulse;
            j_upd <= 0; j_sel <= 0;
            repeat (8) @(posedge clk);
        end
    endtask

    task read_step;
        begin
            for (e_idx = 0; e_idx < OUT_LEN; e_idx = e_idx + 1) begin
                raw = 0;
                for (b_idx = 0; b_idx < OUT_BYTES; b_idx = b_idx + 1) begin
                    scan16(16'h0000, resp);
                    while (!resp[14]) scan16(16'h0000, resp);
                    raw[8 * b_idx +: 8] = resp[7:0];
                    scan16(16'h2000, resp);
                end
                if (OUT_SIGNED) begin
                    if (OUT_BYTES == 1) sval = {{24{raw[7]}}, raw[7:0]};
                    else if (OUT_BYTES == 2) sval = {{16{raw[15]}}, raw[15:0]};
                    else sval = raw;
                    $fwrite(out, "%0d%s", sval, e_idx == OUT_LEN - 1 ? "\\n" : " ");
                end else begin
                    $fwrite(out, "%0d%s", raw, e_idx == OUT_LEN - 1 ? "\\n" : " ");
                end
            end
        end
    endtask

    initial begin
        if (!$value$plusargs("seed=%d", seed)) $finish;
        if (!$value$plusargs("in=%s", path)) $finish;
        if (!$value$plusargs("vec=%d", vec)) vec = 0;
        in = $fopen(path, vec ? "r" : "rb");
        if (!$value$plusargs("out=%s", path)) $finish;
        out = $fopen(path, "w");
        repeat (6) @(posedge clk);
        rst <= 0;
        repeat (6) @(posedge clk);
        scan16(16'h8000, resp);
        for (i = 0; i < 4; i = i + 1) scan16(16'h4000 | {8'd0, seed[8 * i +: 8]}, resp);
        if (vec) begin
            while ($fscanf(in, "%d", v) == 1) begin
                scan16(16'h0000, resp);
                while (!resp[15]) scan16(16'h0000, resp);
                scan16(16'h4000 | {8'd0, v[7:0]}, resp);
                for (vi = 1; vi < vec; vi = vi + 1) begin
                    if ($fscanf(in, "%d", v) != 1) $finish;
                    scan16(16'h4000 | {8'd0, v[7:0]}, resp);
                end
                read_step;
            end
        end else begin
            for (c = $fgetc(in); c >= 0; c = $fgetc(in)) begin
                scan16(16'h4000 | {8'd0, c[7:0]}, resp);
                read_step;
            end
        end
        $finish;
    end
endmodule
'''


def chip_bridges(text, data, seed, lanes, tiny=False):
    """Verify both UART (chip.v) and Kintex-7 JTAG (boards/k7-480t.v) bridges bit for bit."""
    model = Model(text, seed)
    vec = model.shape[model.input][0] if model.shape[model.input] else 0
    out_len = prod(model.shape[model.output])
    out_lo, out_hi = model.range[model.output]
    out_bytes = out_bytes_for(out_lo, out_hi)
    out_signed = int(out_lo < 0)
    expected = ''.join(' '.join(map(str, model.step(x))) + '\n' for x in data)
    params = [('OUT_LEN', out_len), ('OUT_BYTES', out_bytes), ('OUT_SIGNED', out_signed)]
    uart_out = simulate(text, ['chip_tb.v', 'chip.v'], lanes, (data, {'seed': seed}),
                        tiny=tiny, vec=vec, params=params)[0]
    assert uart_out == expected, ('uart', uart_out, expected)
    jtag_out = simulate(text, ['jtag_tb.v', 'boards/k7-480t.v'], lanes, (data, {'seed': seed}),
                        tiny=tiny, vec=vec, params=params, extra_files=[('jtag_tb.v', JTAG_TB)])[0]
    assert jtag_out == expected, ('jtag', jtag_out, expected)


def chip(text, data, seed, lanes):
    """So must the chip, through its serial port: answering a host, and alone."""
    bench = ['chip_tb.v', 'chip.v']
    model = Model(text, seed)
    expected = ''.join(f'{model.step(x)[0]}\n' for x in data)
    host, alone = simulate(text, bench, lanes, (data, {'seed': seed}), ((), {'seed': seed % 1000, 'loop': 20}))
    assert host == expected, text
    taken, *written = alone.split()
    model, x = Model(text, int(taken)), 0
    for y in written:
        x = int(model.step(x)[0])
        assert int(y) == x, text
    assert len(written) == 20


# Edge cases for ROM/RAM packing: no matmul + constant named mat + shared next,
# and an unused matmul followed immediately by a vector op reusing its slot.
EDGE = [
    ('''permacast 0
in x 2
state a 2 -9 9
state b 2 -9 9
const mat 2 2
3 -2
-4 5
row e mat x
add s a e
add t s b
clamp c t -9 9
next a c
next b c
out c
''', [0, 1, 1, 0, 1], 1, (4, 2)),
    ('''permacast 0
in x 2
state h 4 -50 50
const E 2 4
1 2 -1 0
-2 1 0 3
const W 4 4
1 0 -1 1
0 1 1 -1
-1 1 0 1
1 -1 1 0
row e E x
matmul dead W e
add s e h
clamp c s -50 50
next h c
out c
''', [0, 1, 1, 0, 1, 0], 1, (8, 1)),
    # Store-engine hazard across an intervening short op: matmul drains for S=16
    # ticks while a 1-word op reads it, then the next op reuses the matmul's slot.
    ('''permacast 0
in x 2
state h 4 -50 50
const E 2 4
1 2 -1 0
-2 1 0 3
const W 4 4
1 0 -1 1
0 1 1 -1
-1 1 0 1
1 -1 1 0
row e E x
matmul m W e
add s m h
clamp h1 s -50 50
next h h1
add o e h1
clamp y o -50 50
out y
''', [0, 1, 1, 0, 1, 0], 1, (64, 4)),
    # Shared vector-lane multipliers: two conflicting inline muls in one op
    # (a*b + c*d), chained inline muls ((a*b)*c), and multiple non-inline muls.
    ('''permacast 0
in x 2
state h 4 -50 50
const E 2 4
3 -2 4 -1
-2 5 -3 2
const A 4
2 -3 4 -1
const B 4
-1 2 -2 3
const W 4 4
1 0 -1 1
0 1 1 -1
-1 1 0 1
1 -1 1 0
row e E x
mul p1 e A
mul p2 h B
add ps p1 p2
shr s1 ps 2
clamp h1 s1 -50 50
mul q1 e B
mul q2 q1 A
shr s2 q2 3
add s3 s2 h1
clamp h2 s3 -50 50
next h h2
mul y1 e A
matmul m W y1
mul y2 m B
out y2
''', [0, 1, 1, 0, 1, 0, 1], 1, (4, 2)),
]

assert [vector_lanes(n) for n in (1, 2, 4, 32, 256, 512, 1024)] == [1, 2, 4, 4, 4, 8, 16]

rng = np.random.default_rng(0)
models = [(EXAMPLE, [0, 1, 1], 1)] * 2 + [random_model(rng) for _ in range(10)]
chips = [random_model(rng, 'pick') for _ in range(3)]
with ThreadPoolExecutor() as pool:  # each check runs tools of its own, so they can run at once
    lanes = [(1, 1), (2, 1), (8, 1), (4, 1), (4, 4), (8, 2), (1, 1), (2, 1), (8, 1), (4, 1), (64, 4), (8, 2)]
    checks = [pool.submit(outputs, *m, n) for m, n in zip(models, lanes)]
    checks += [pool.submit(outputs, *e) for e in EDGE]
    checks += [pool.submit(outputs, *m, (1, 1), True) for m in (models[0], models[2], EDGE[-1][:3])]
    # Tiny-area streaming argmax + logic-ROM mode (matmul -> add -> rand/take -> argmax)
    tiny_stream = '''permacast 0
in x 4
state h 4 -50 50
const E 4 4
1 -2 1 0
-1 1 2 -1
0 2 -1 1
2 -1 0 -2
const W 4 4
1 0 -1 1
0 1 1 -1
-1 1 0 1
1 -1 1 0
const Wy 8 4
1 -1 0 1
-1 1 1 0
0 -1 1 -1
1 0 -1 1
-1 0 1 -1
1 1 -1 0
0 1 -1 1
-1 -1 1 0
const by 8
3 -2 5 0 -4 2 1 -3
const G 8
-5 -2 0 1 2 4 6 9
rand roll 8 3
row e E x
matmul m W e
add s m h
clamp h1 s -50 50
next h h1
matmul y0 Wy h1
add y1 y0 y0
add y y1 by
take noise G roll
add noisy y noise
argmax choice noisy
out choice
'''
    checks.append(pool.submit(outputs, tiny_stream, [0, 1, 2, 3, 2, 1, 0, 3, 1, 2], 7, (1, 1), True))
    # Vector-input models: 0-state feed-forward (chess-like) + stateful recurrent (driving-like)
    vec_ff = '''permacast 0
in x 7 0 1
const W1 4 7
1 -1 0 1 -1 1 0
-1 1 1 0 1 -1 1
0 1 -1 1 0 1 -1
1 0 1 -1 1 0 1
const b1 4
2 -1 0 3
const Wy 6 4
1 -1 0 1
-1 0 1 -1
0 1 -1 1
1 1 -1 0
-1 1 1 -1
0 -1 1 1
const by 6
1 -2 3 0 -1 2
matmul h0 W1 x
add h1 h0 b1
clamp h h1 0 127
matmul y0 Wy h
add y y0 by
argmax choice y
out choice
'''
    vec_ff_data = rng.integers(0, 2, (12, 7)).tolist()
    for lns, tiny_flag in [((1, 1), False), ((4, 2), False), ((8, 4), False), ((1, 1), True)]:
        checks.append(pool.submit(outputs, vec_ff, vec_ff_data, 1, lns, tiny_flag))
    vec_rec = '''permacast 0
in x 5 -128 127
state h 4 -127 127
const Wi 4 5
2 -1 0 3 -2
-3 1 2 -1 0
1 2 -3 0 1
0 -2 1 2 -3
const Wh 4 4
1 0 -1 2
-1 1 2 0
2 -1 0 1
0 2 -1 -1
const Wo 3 4
1 -2 1 0
0 1 -1 2
-1 0 2 -1
const bo 3
10 -5 3
matmul a Wi x
matmul b Wh h
add c a b
shr s c 4
clamp h1 s -127 127
next h h1
matmul y0 Wo h1
add y y0 bo
out y
'''
    vec_rec_data = rng.integers(-128, 128, (15, 5)).tolist()
    for lns, tiny_flag in [((1, 1), False), ((4, 2), False), ((16, 4), False), ((1, 1), True)]:
        checks.append(pool.submit(outputs, vec_rec, vec_rec_data, 1, lns, tiny_flag))
    # Multi-layer banked RAM + banked const vectors + early next + 2-bit streaming input projection
    vec_banked = '''permacast 0
in x 6 -128 127
state h1 4 -127 127
state p1 4 -127 127
state h2 4 -127 127
state p2 4 -127 127
const W0 4 6
-2 1 0 -1 1 -2
1 -2 -1 0 -2 1
0 1 -2 1 -1 0
-1 0 1 -2 0 1
const s0 4
5 7 3 9
const b0 4
12 -8 4 -15
const W1 4 4
2 -1 0 3
-3 1 2 -1
1 2 -3 0
0 -2 1 2
const s1 4
4 6 5 3
const b1 4
-6 9 -3 7
const W2 4 4
-1 2 1 -2
2 -3 0 1
0 1 -2 3
3 0 -1 -2
const s2 4
3 5 7 4
const b2 4
8 -4 11 -9
const Wo 2 4
1 -2 1 0
-1 1 2 -1
const bo 2
5 -3
matmul x0a W0 x
mul x0s x0a s0
add x0b x0s b0
shr x0c x0b 7
clamp x0 x0c -127 127
sub pd1 p1 x0
add pt1 x0 pd1
clamp xin1 pt1 -127 127
next p1 x0
matmul c0 W1 xin1
mul c1 c0 s1
add c2 c1 b1
shr c3 c2 7
clamp h1n c3 -127 127
next h1 h1n
add xm0 x0 h1n
clamp x1 xm0 -127 127
sub pd2 p2 x1
add pt2 x1 pd2
clamp xin2 pt2 -127 127
next p2 x1
matmul d0 W2 xin2
mul d1 d0 s2
add d2 d1 b2
shr d3 d2 7
clamp h2n d3 -127 127
next h2 h2n
add xm1 x1 h2n
clamp x2 xm1 -127 127
matmul y0 Wo x2
add y y0 bo
out y
'''
    vec_banked_data = rng.integers(-128, 128, (12, 6)).tolist()
    for lns, tiny_flag in [((1, 1), False), ((4, 2), False), ((16, 4), False), ((16, 4, 2), False), ((16, 4, 4), False), ((1, 1), True)]:
        checks.append(pool.submit(outputs, vec_banked, vec_banked_data, 1, lns, tiny_flag))
    checks.append(pool.submit(outputs, *random_model(rng), (16, 4, 4)))
    # Wide-weight (>3-bit) streaming input projection in --tiny mode
    vec_wide_in = '''permacast 0
in x 5 -128 127
const W0 3 5
9 -7 4 -11 6
-5 8 -10 3 -2
7 -6 5 -4 10
const b0 3
10 -20 15
matmul y0 W0 x
add y y0 b0
out y
'''
    checks.append(pool.submit(outputs, vec_wide_in, vec_rec_data[:10], 1, (1, 1), True))
    # UART (chip.v) + K7 JTAG (boards/k7-480t.v) across all 3 I/O shapes:
    # scalar 1B (language), vector 2B unsigned >255 (chess), vector 2B signed multi-out (driving).
    vec_u16 = '\n'.join([
        'permacast 0', 'in x 7 0 1',
        'const W1 4 7', '1 -1 0 1 -1 1 0', '-1 1 1 0 1 -1 1', '0 1 -1 1 0 1 -1', '1 0 1 -1 1 0 1',
        'const Wy 270 4', *(' '.join(map(str, r)) for r in rng.integers(-2, 3, (270, 4)).tolist()),
        'const by 270', ' '.join(['0'] * 260 + ['10'] * 10),
        'matmul h W1 x', 'matmul y0 Wy h', 'add y y0 by', 'argmax choice y', 'out choice',
    ]) + '\n'
    checks.append(pool.submit(chip_bridges, tiny_stream, [0, 1, 2, 3, 2, 1], 7, (1, 1)))
    checks.append(pool.submit(chip_bridges, vec_u16, vec_ff_data[:6], 1, (4, 2)))
    checks.append(pool.submit(chip_bridges, vec_rec, vec_rec_data[:6], 1, (4, 2)))
    checks.append(pool.submit(chip_bridges, vec_banked, vec_banked_data[:6], 1, (1, 1), True))
    checks.append(pool.submit(outputs, *random_model(rng), (16, 8)))  # V=8 GF(2) parallel xorshift32
    checks += [pool.submit(chip, *m, n) for m, n in zip(chips, [(1, 1), (2, 1), (4, 2)])]
    for check in checks:
        check.result()

# Verify Tiny Tapeout wrapper (boards/tt-ihp.v) lints cleanly with chip.v + --tiny permacast.v
# (plus strict Verilog-2005 check via iverilog when installed, e.g. in CI).
import shutil
with tempfile.TemporaryDirectory() as tmp:
    (Path(tmp) / 'm.pc').write_text(tiny_stream)
    subprocess.run([sys.executable, ROOT / 'compile.py', 'm.pc', '.', '1', '1', '--tiny'], cwd=tmp, check=True)
    subprocess.run(['verilator', '--lint-only', '-Wno-WIDTH', '--top-module', 'tt_um_permacast',
                    ROOT / 'boards/tt-ihp.v', ROOT / 'chip.v', 'permacast.v'], cwd=tmp, check=True, capture_output=True)
    if shutil.which('iverilog'):
        subprocess.run(['iverilog', '-g2005', '-o', 'sim.vvp', '-s', 'tt_um_permacast',
                        ROOT / 'boards/tt-ihp.v', ROOT / 'chip.v', 'permacast.v'], cwd=tmp, check=True, capture_output=True)

# Verify shared demo Runner and energy helper math (zero extra CI deps).
from bench import fmt_energy, rapl_delta_uj
assert rapl_delta_uj(100, 250, 1000) == 150
assert rapl_delta_uj(900, 50, 1000) == 150
assert fmt_energy(0.000125) == '125.0 µJ'
assert fmt_energy(0.01948) == '19.48 mJ'
assert fmt_energy(None) == '—'

from demos.runner import Runner
with tempfile.TemporaryDirectory() as tmp:
    pc_path = Path(tmp, 'vec_rec.pc')
    pc_path.write_text(vec_rec)
    with Runner(pc_path, backend='cpu') as r_cpu, Runner(pc_path, backend='ref') as r_ref:
        out_cpu = r_cpu.run_seq(vec_rec_data[:6])
        out_ref = r_ref.run_seq(vec_rec_data[:6])
        assert (out_cpu == out_ref).all()

# Verify GF180MCU 1T NOR mask-ROM generator (3.3V + 5.0V GDSII/SPICE/LEF/LIB/Verilog + Verilator bit-exact).
from boards.gf180_rom import generate as gen_gf180_rom
with tempfile.TemporaryDirectory() as tmp:
    tdir = Path(tmp)
    rom_words = [0, 0x3, 0x155a, 0x2aaa, 0x3fff, 0x1024, 0x0f0f, 0x2184] * 4
    hex_file = tdir / 'w.hex'
    hex_file.write_text('\n'.join(f'{w:x}' for w in rom_words) + '\n')
    for volt in ('3p3', '5p0'):
        od = tdir / volt
        m = gen_gf180_rom(hex_file, od, name=f'rom_{volt}', voltage=volt, width=14, col_mux=2)
        gds = Path(m['files']['gds']).read_bytes()
        assert gds[:6] == b'\x00\x06\x00\x02\x02\x58' and gds[-4:] == b'\x00\x04\x04\x00'
        sp = Path(m['files']['spice']).read_text()
        k_n = m['cols'] if m.get('keeper') else 0
        k_p = 2 * m['cols'] if m.get('keeper') else 0
        assert sp.count('MN_') == m['zero_bits'] + k_n and sp.count('MP_') == m['cols'] * m['n_pre_fingers'] + k_p
        lef = Path(m['files']['lef']).read_text()
        assert 'CLASS BLOCK ;' in lef and 'PIN PRE_B' in lef and 'PIN BL[0]' in lef
        for ck in ('tt', 'ss', 'ff'):
            assert Path(m['files']['libs'][ck]).exists()
        lib = Path(m['files']['lib']).read_text()
        assert f"nom_voltage : {m['vdd_v']:.2f};" in lib
    tb = tdir / 'tb_rom.v'
    tb.write_text(
        '`timescale 1ns/1ps\n'
        'module tb_rom;\n'
        '  reg clk=0, cen=1; reg [4:0] addr=0; wire [13:0] q3, q5;\n'
        '  reg [13:0] exp [0:31]; integer i;\n'
        '  rom_3p3 u3(.clk(clk),.cen(cen),.addr(addr),.q(q3));\n'
        '  rom_5p0 u5(.clk(clk),.cen(cen),.addr(addr),.q(q5));\n'
        f'  initial begin $readmemh("{hex_file}", exp);\n'
        '    // 2-stage (RD=2) back-to-back clocked precharge-evaluate reads:\n'
        '    for (i=0; i<33; i=i+1) begin\n'
        '      cen = (i >= 32);\n'
        '      addr = i[4:0];\n'
        '      #1 clk=1; #1 clk=0;\n'
        '      if (i >= 1 && (q3 !== exp[i-1] || q5 !== exp[i-1]))\n'
        '        $fatal(1, "mismatch at %0d: q3=%h q5=%h exp=%h", i-1, q3, q5, exp[i-1]);\n'
        '    end\n'
        '    // Verify cen=1 holds last word across idle cycles:\n'
        '    #1 clk=1; #1 clk=0;\n'
        '    if (q3 !== exp[31] || q5 !== exp[31]) $fatal(1, "hold mismatch");\n'
        '    $finish;\n'
        '  end\n'
        'endmodule\n'
    )
    subprocess.run(['verilator', '--binary', '--timing', '-Wno-WIDTH', '--top', 'tb_rom',
                    str(tb), str(tdir / '3p3/rom_3p3.v'), str(tdir / '5p0/rom_5p0.v'),
                    '--Mdir', str(tdir / 'obj'), '-o', 'sim'], cwd=tmp, check=True, capture_output=True)
    subprocess.run([str(tdir / 'obj/sim')], cwd=tmp, check=True, capture_output=True)

# Verify --macros (external RD=2 ROMs, 1RW single-port SRAMs, fused store-engine argmax) bit-exact vs ref.py.
import json as _json
from compile import compile as _compile
with tempfile.TemporaryDirectory() as tmp:
    tdir = Path(tmp)
    mrng = np.random.default_rng(123)
    W1 = mrng.integers(-3, 4, size=(12, 16))
    s1 = mrng.integers(-8, 9, size=(12,))
    b1 = mrng.integers(-30, 31, size=(12,))
    W2 = mrng.integers(-3, 4, size=(19, 12))
    s2 = mrng.integers(-8, 9, size=(19,))
    b2 = mrng.integers(-30, 31, size=(19,))
    fmt_c = lambda name, arr: [f'const {name} ' + ' '.join(map(str, arr.shape))] + [
        ' '.join(map(str, row)) for row in arr.reshape(-1, arr.shape[-1]).tolist()
    ]
    macro_pc = '\n'.join([
        'permacast 0', 'in x 16 0 1', 'state h 12 -127 127',
        *fmt_c('W1', W1), *fmt_c('s1', s1), *fmt_c('b1', b1),
        *fmt_c('W2', W2), *fmt_c('s2', s2), *fmt_c('b2', b2),
        'matmul a W1 x', 'mul as a s1', 'add ab as b1', 'shr aq ab 2', 'clamp a1 aq -127 127',
        'add hn h a1', 'clamp h2 hn -127 127',
        'matmul y0 W2 h2', 'mul ys y0 s2', 'shr yq ys 2', 'add y yq b2',
        'argmax choice y', 'next h h2', 'out choice',
    ]) + '\n'
    mm = Model(macro_pc)
    minps = [mrng.integers(0, 2, size=16).tolist() for _ in range(5)]
    mexp = '\n'.join(str(int(mm.step(x).item())) for x in minps) + '\n'
    for lanes in [(4, 1, 1), (8, 1, 1), (4, 4, 1)]:
        od = tdir / f'm_{lanes[0]}_{lanes[1]}'
        od.mkdir()
        files = _compile(mm, *lanes, macros=True)
        for fn, txt in files.items():
            (od / fn).write_text(txt)
        man = _json.loads(files['macros.json'])
        assert len(man['roms']) >= 1
        # Enforce 1RW single-port safety (no simultaneous read+write on any SRAM bank)
        vsrc = (od / 'permacast.v').read_text()
        asserts = [f'    always @(posedge clk) if (!rst && ram_re_{s["id"]} && ram_we_{s["id"]}) $fatal(1, "1RW conflict");'
                   for s in man['srams']]
        vsrc = vsrc.replace('endmodule\n\n(* keep_hierarchy', '\n'.join(asserts) + '\nendmodule\n\n(* keep_hierarchy')
        (od / 'permacast.v').write_text(vsrc)
        subprocess.run(['verilator', '--binary', '-Wno-WIDTH', '-j', '0', '-MAKEFLAGS', 'OPT_FAST=-O0 OPT_GLOBAL=-O0',
                        '--top', 'tb', str(ROOT / 'tb.v'), 'permacast.v', 'permacast_macros.v', '--Mdir', 'obj', '-o', 'sim'],
                       cwd=od, check=True, capture_output=True)
        (od / 'in').write_text('\n'.join(' '.join(map(str, r)) for r in minps) + '\n')
        subprocess.run(['./obj/sim', '+in=in', '+out=out', '+seed=1', '+vec=16'], cwd=od, check=True, capture_output=True)
        assert (od / 'out').read_text() == mexp
    # Verify boards/gf180_chip.py full-chip assembler (ROM banking, SRAM WEN packing, LibreLane configs)
    from boards.gf180_chip import assemble as _gf180_assemble, plan_sram as _plan_sram
    assert _plan_sram(780, 2)['count'] == 1 and _plan_sram(780, 2)['pack'] == 4
    mpc = tdir / 'macro_test.pc'
    mpc.write_text(macro_pc)
    gdir = tdir / 'gf180_chip'
    gs = _gf180_assemble(mpc, gdir, matrix=4, vector=1, voltage='5p0', clock_period=33.3, encode='auto')
    assert gs['rom_banks'] >= 1 and gs['sram_macros'] >= 1 and 'top_floorplan' in gs
    assert gs['rom_nmos'] <= gs['rom_raw_nmos']
    assert (gdir / 'top_librelane_config.json').exists()
    # End-to-end bit-exact Verilator sim of encoded GF180 1T Mask-ROM wrappers + SRAM
    sram_v = gdir / 'sram_beh.v'
    pm_txt = (gdir / 'rtl/permacast_macros.v').read_text()
    sram_v.write_text(pm_txt[pm_txt.index('module permacast_sram'):])
    rom_vs = [b['files']['verilog'] for b in gs['banks']]
    subprocess.run(['verilator', '--binary', '-Wno-WIDTH', '-j', '0', '-MAKEFLAGS', 'OPT_FAST=-O0 OPT_GLOBAL=-O0',
                    '--top', 'tb', str(ROOT / 'tb.v'), str(gdir / 'rtl/permacast.v'),
                    str(gdir / 'permacast_gf180_roms.v'), str(sram_v), *rom_vs,
                    '--Mdir', str(gdir / 'obj'), '-o', 'sim'], cwd=gdir, check=True, capture_output=True)
    (gdir / 'in').write_text('\n'.join(' '.join(map(str, r)) for r in minps) + '\n')
    subprocess.run(['./obj/sim', '+in=in', '+out=out', '+seed=1', '+vec=16'], cwd=gdir, check=True, capture_output=True)
    assert (gdir / 'out').read_text() == mexp
    # Verify V=1 fused Gumbel-sampling argmax in --macros mode bit-exact vs ref.py at non-zero seed
    gumb = mrng.integers(-120, 121, size=(16,))
    gumb_pc = macro_pc.replace(
        'argmax choice y',
        '\n'.join(fmt_c('GUMBEL', gumb)) + '\nrand roll 19 4\ntake noise GUMBEL roll\nadd noisy y noise\nargmax choice noisy',
    )
    gm = Model(gumb_pc, seed=42)
    gexp = '\n'.join(str(int(gm.step(x).item())) for x in minps) + '\n'
    g2dir = tdir / 'm_gumbel'
    g2dir.mkdir()
    gfiles = _compile(gm, 4, 1, 1, macros=True)
    for fn, txt in gfiles.items():
        (g2dir / fn).write_text(txt)
    subprocess.run(['verilator', '--binary', '-Wno-WIDTH', '-j', '0', '-MAKEFLAGS', 'OPT_FAST=-O0 OPT_GLOBAL=-O0',
                    '--top', 'tb', str(ROOT / 'tb.v'), 'permacast.v', 'permacast_macros.v', '--Mdir', 'obj', '-o', 'sim'],
                   cwd=g2dir, check=True, capture_output=True)
    (g2dir / 'in').write_text('\n'.join(' '.join(map(str, r)) for r in minps) + '\n')
    subprocess.run(['./obj/sim', '+in=in', '+out=out', '+seed=42', '+vec=16'], cwd=g2dir, check=True, capture_output=True)
    assert (g2dir / 'out').read_text() == gexp
print('ok')
