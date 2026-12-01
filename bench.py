"""Measure the chips the compiler makes, against the CPU and GPU baselines.

python bench.py model.pc ... [--lanes n ...] [--valid text] [--write-bench]

Each model is scored on held-out text, if given, and compiled once for each
number of matrix lanes, with the compiler's vector lanes. A circuit is measured
only if it matches the reference. Its clock ticks per step come from
simulation, and its size and fastest clock from building it for a Lattice ECP5
with open tools, which anyone can repeat. The baselines must match the
reference too.

It needs a C compiler, PyTorch with a GPU, Verilator, Yosys and nextpnr-ecp5.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from math import prod
from pathlib import Path

import numpy as np

from compile import bits, vector_lanes
from ref import Model

ROOT = Path(__file__).parent
STEPS = 10000  # steps timed on the CPU
STREAMS = 1024  # streams run side by side on the GPU
BUILDS = 6  # chips built at once, each of which can take a few gigabytes of memory
ROUTE = 3600  # seconds given to place and route, which may never finish on a crowded chip
RAPL_ROOT = Path('/sys/class/powercap')


def rapl_delta_uj(e0, e1, max_range):
    """Unsigned counter difference in microjoules, handling RAPL wrap-around."""
    return (e1 - e0) if e1 >= e0 else (max_range - e0 + e1)


class RAPL:
    """Zero-dependency reader for Linux /sys/class/powercap Intel RAPL energy counters."""

    def __init__(self, domains):
        self.domains = domains  # list of (label, energy_path, max_range_uj)

    @classmethod
    def open(cls):
        domains = []
        reason = 'no Intel RAPL powercap interface found'
        for p in sorted(RAPL_ROOT.glob('intel-rapl:*')):
            ej = p / 'energy_uj'
            if not ej.exists():
                continue
            label = (p / 'name').read_text().strip() if (p / 'name').exists() else p.name
            try:
                int(ej.read_text().strip())
            except PermissionError:
                reason = f'{ej} is root-only (mode {oct(ej.stat().st_mode & 0o777)})'
                continue
            mr_p = p / 'max_energy_range_uj'
            max_range = int(mr_p.read_text().strip()) if mr_p.exists() else 2**32
            domains.append((label, ej, max_range))
        return (cls(domains), None) if domains else (None, reason)

    def read(self):
        return {label: int(ej.read_text().strip()) for label, ej, _ in self.domains}

    def delta_joules(self, r0, r1):
        out = {}
        for label, _, max_range in self.domains:
            out[label] = rapl_delta_uj(r0[label], r1[label], max_range) / 1e6
        return out

    def idle_watts(self, seconds=1.0):
        r0, t0 = self.read(), time.perf_counter()
        time.sleep(seconds)
        r1, t1 = self.read(), time.perf_counter()
        dt = t1 - t0
        return {k: j / dt for k, j in self.delta_joules(r0, r1).items()}


def fmt_energy(joules):
    """Format Joules/step cleanly in uJ or mJ."""
    if joules is None:
        return '—'
    uj = joules * 1e6
    if uj < 1000.0:
        return f'{uj:.1f} µJ'
    return f'{joules * 1e3:.2f} mJ'


def measure_cpu_energy(path, seconds=3.0, rapl=None):
    """Measure bit-exact 1-core cpu.c speed and (if RAPL is readable) package Watts & J/step."""
    text = path.read_text()
    model = Model(text)
    probe = inputs(model, 8)
    probe_payload = encode_inputs(model, probe)
    with tempfile.TemporaryDirectory() as tmp:
        run('cc', '-O3', '-march=native', '-fwrapv', '-o', 'cpu', ROOT / 'cpu.c', cwd=tmp)
        res = subprocess.run(['./cpu', path.resolve()], cwd=tmp, input=probe_payload,
                             capture_output=True, check=True)
        assert res.stdout.decode() == outputs(text, probe), f'{path}: the CPU differs from the reference'
        # Calibrate step count for a sustained window when RAPL is active
        cal_n = 256 if model.shape[model.input] else 1024
        cal_payload = encode_inputs(model, inputs(model, cal_n))
        res_c = subprocess.run(['./cpu', path.resolve()], cwd=tmp, input=cal_payload,
                               capture_output=True, check=True)
        est_sps = max(1.0, float(res_c.stderr.decode().split()[0]))
        if rapl is None:
            return {
                'steps_per_s': est_sps,
                'seconds': 0.0,
                'watts': None,
                'core_watts': None,
                'j_per_step': None,
                'steps_per_j': None,
            }
        n_steps = max(cal_n, min(200_000, int(round(est_sps * seconds))))
        # Repeat a 256-step block to keep input generation fast and memory bounded
        block = encode_inputs(model, inputs(model, 256))
        reps, rem = divmod(n_steps, 256)
        payload = block * reps + (encode_inputs(model, inputs(model, rem)) if rem else b'')

        r0 = rapl.read() if rapl is not None else None
        t0 = time.perf_counter()
        res_m = subprocess.run(['./cpu', path.resolve()], cwd=tmp, input=payload,
                               capture_output=True, check=True)
        t1 = time.perf_counter()
        r1 = rapl.read() if rapl is not None else None
        steps_per_s = float(res_m.stderr.decode().split()[0])

    dt = t1 - t0
    pkg_w = core_w = j_per_step = steps_per_j = None
    if rapl is not None and r0 is not None and r1 is not None:
        dj = rapl.delta_joules(r0, r1)
        pkg_key = next((k for k in dj if k.startswith('package')), next(iter(dj)))
        pkg_w = dj[pkg_key] / dt
        if 'core' in dj:
            core_w = dj['core'] / dt
        j_per_step = pkg_w / steps_per_s
        steps_per_j = steps_per_s / pkg_w if pkg_w > 0 else 0.0
    return {
        'steps_per_s': steps_per_s,
        'seconds': dt,
        'watts': pkg_w,
        'core_watts': core_w,
        'j_per_step': j_per_step,
        'steps_per_j': steps_per_j,
    }


def run_energy_bench(paths, seconds=3.0, streams=STREAMS, json_out=None):
    """Measure and print reproducible CPU RAPL + GPU NVML energy baselines."""
    import torch
    import gpu

    rapl, rapl_err = RAPL.open()
    cpu_idle = rapl.idle_watts(1.0) if rapl is not None else None
    with gpu.NVML() as nvml:
        gpu_idle = nvml.idle_watts(1.0)
        print(f'# Energy Baselines (steady-state {seconds:.1f}s windows, bit-exact vs ref.py)', flush=True)
        print(f'- GPU: {torch.cuda.get_device_name()} via NVML hardware energy accumulator '
              f'(idle: {gpu_idle:.1f} W)', flush=True)
        if rapl is not None:
            idle_s = ', '.join(f'{k}={w:.1f} W' for k, w in cpu_idle.items())
            print(f'- CPU: {processor()} via Intel RAPL ({idle_s})', flush=True)
        else:
            print(f'- CPU: {processor()} (Intel RAPL unavailable: {rapl_err})', flush=True)
        print(flush=True)

        results = []
        rows = []
        for p in paths:
            text = p.read_text()
            c = measure_cpu_energy(p, seconds=seconds, rapl=rapl)
            g1 = gpu.energy(text, streams=1, seconds=seconds, nvml=nvml)
            gb = gpu.energy(text, streams=streams, seconds=seconds, nvml=nvml)
            rec = {'model': p.stem, 'cpu': c, 'gpu_1': g1, f'gpu_{streams}': gb}
            results.append(rec)
            cpu_cell = (f"{c['watts']:.1f} W / {fmt_energy(c['j_per_step'])}"
                        if c['watts'] is not None else f"— ({round(c['steps_per_s']):,} s/s)")
            rows.append([
                p.stem,
                cpu_cell,
                f"{g1['watts']:.1f} W", f"{round(g1['steps_per_s']):,}", fmt_energy(g1['j_per_step']),
                f"{round(g1['steps_per_j']):,}",
                f"{gb['watts']:.1f} W", f"{round(gb['steps_per_s']):,}", fmt_energy(gb['j_per_step']),
                f"{round(gb['steps_per_j']):,}",
            ])
            print(f"{p.stem:22s} | GPU-1: {g1['watts']:5.1f}W {round(g1['steps_per_s']):6,} s/s {fmt_energy(g1['j_per_step']):>9s} "
                  f"| GPU-{streams}: {gb['watts']:5.1f}W {round(gb['steps_per_s']):9,} s/s {fmt_energy(gb['j_per_step']):>8s}",
                  flush=True)

    print('\n' + table([
        'Model', 'CPU 1-core (RAPL)',
        'GPU 1-stream W', 'GPU 1-stream s/s', 'GPU 1-stream J/step', 'GPU 1-stream s/J',
        f'GPU {streams:,} W', f'GPU {streams:,} s/s', f'GPU {streams:,} J/step', f'GPU {streams:,} s/J',
    ], rows))
    if json_out:
        payload = {
            'gpu_name': torch.cuda.get_device_name(),
            'gpu_idle_w': gpu_idle,
            'cpu_name': processor(),
            'cpu_idle_w': cpu_idle,
            'rapl_error': rapl_err,
            'seconds': seconds,
            'streams': streams,
            'results': results,
        }
        Path(json_out).write_text(json.dumps(payload, indent=2) + '\n')


def run(*command, cwd=None, timeout=None):
    """Run a tool and return everything it prints."""
    return subprocess.run(command, cwd=cwd, check=True, text=True, timeout=timeout,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout


def version(tool, flag):
    return re.search(r'\d+\.\d+(\.\d+)?', run(tool, flag)).group()


def processor():
    name = re.search(r'model name\s*: (.*)', Path('/proc/cpuinfo').read_text()).group(1)
    return name.replace('(R)', '').replace('(TM)', '')


def outputs(text, data):
    """What the reference prints for a model."""
    model = Model(text)
    return ''.join(' '.join(map(str, model.step(x))) + '\n' for x in data)


def inputs(model, n):
    lo, hi = model.range[model.input]
    span = hi - lo + 1
    if model.shape[model.input]:
        k = model.shape[model.input][0]
        return [[lo + ((i * k + j) * 7 % span) for j in range(k)] for i in range(n)]
    return bytes(lo + (i * 7 % span) for i in range(n))


def encode_inputs(model, data):
    return ('\n'.join(' '.join(map(str, row)) for row in data) + '\n').encode() if model.shape[model.input] else data


def measure_model(path, valid):
    """The memory of a model, its bits per byte on the held-out text, and the
    steps per second of the baselines."""
    text = path.read_text()
    model = Model(text)
    data = inputs(model, STEPS)
    payload = encode_inputs(model, data)
    with tempfile.TemporaryDirectory() as tmp:
        run('cc', '-O3', '-march=native', '-fwrapv', '-o', 'cpu', ROOT / 'cpu.c', cwd=tmp)
        speeds = []
        for _ in range(3):
            result = subprocess.run(['./cpu', path.resolve()], cwd=tmp, input=payload, capture_output=True, check=True)
            assert result.stdout.decode() == outputs(text, data), f'{path}: the CPU differs from the reference'
            speeds.append(int(result.stderr.split()[0]))

    def stored(constant):
        """The bits in the constants, or in every other vector."""
        return sum(prod(model.shape[n]) * bits(*model.range[n])
                   for n in model.shape if n != model.input and (n in model.const) == constant)

    import gpu
    import train
    alone, together = gpu.speed(text, 2000), gpu.speed(text, 200, STREAMS) * STREAMS
    quality = f'{train.evaluate(text, np.fromfile(valid, np.uint8)):.3f}' if valid else ''
    return [path.stem, hashlib.sha256(text.encode()).hexdigest()[:12], f'{stored(True):,}', f'{stored(False):,}',
            quality, *(f'{round(n):,}' for n in (max(speeds), alone, together))]


def _nextpnr_bin():
    nextpnr = ROOT / '.venv/bin/nextpnr-ecp5'
    return str(nextpnr) if nextpnr.is_file() else 'nextpnr-ecp5'


def measure_chip(path, lanes, vector, unroll=1):
    """The speed and size of a model's chip, with its matrix and vector lanes."""
    text = path.read_text()
    model = Model(text)
    data = inputs(model, 8)
    vec = model.shape[model.input][0] if model.shape[model.input] else 0
    nextpnr_bin = _nextpnr_bin()
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, 'in').write_bytes(encode_inputs(model, data))
        cmd = [sys.executable, ROOT / 'compile.py', path.resolve(), '.', str(lanes), str(vector)]
        if unroll > 1:
            cmd.append(str(unroll))
        run(*cmd, cwd=tmp)
        run('verilator', '--binary', '-Wno-WIDTH', '-j', '0', '--top', 'tb', ROOT / 'tb.v',
            'permacast.v', '--Mdir', 'obj', '-o', 'sim', cwd=tmp)
        sim_args = ['./obj/sim', '+in=in', '+out=out', *([f'+vec={vec}'] if vec else [])]
        ticks = int(run(*sim_args, cwd=tmp).split()[0])
        assert Path(tmp, 'out').read_text() == outputs(text, data), f'{path}: the chip differs from the reference'
        run('yosys', '-q', '-p', 'read_verilog permacast.v; synth_ecp5 -top permacast -json synth.json', cwd=tmp)
        try:
            run(nextpnr_bin, '--85k', '--package', 'CABGA381', '--json', 'synth.json', '--seed', '1',
                '--lpf-allow-unconstrained', '--timing-allow-fail', '--report', 'report.json', cwd=tmp,
                timeout=ROUTE)
        except subprocess.TimeoutExpired:
            return [path.stem, lanes, vector, f'{ticks:,}', f'does not route in {ROUTE // 60} minutes']
        except subprocess.CalledProcessError as e:
            if 'no BELs remaining' not in e.stdout:
                raise
            return [path.stem, lanes, vector, f'{ticks:,}', 'does not fit']
        report = json.loads(Path(tmp, 'report.json').read_text())
    (clock,) = (c['achieved'] for c in report['fmax'].values())
    cells = [report['utilization'][c]['used'] for c in ('TRELLIS_COMB', 'TRELLIS_FF', 'DP16KD', 'MULT18X18D')]
    speed = round(clock * 1e6 / ticks)
    return [path.stem, lanes, vector, f'{ticks:,}', f'{clock:.1f}', f'{speed:,}', *(f'{n:,}' for n in cells)]


def run_ecp5_bench(paths, lanes=256, vector=8, unroll=2, save=None, compare=None):
    """Real routed Lattice ECP5-85F P&R loop (Track 2: Compiler Golf, default levels3-units404)."""
    prev = json.loads(Path(compare).read_text()) if compare else None
    models = paths or [ROOT / 'models/levels3-units404.pc']
    results, rows, ratios = {}, [], []
    for p in models:
        row = measure_chip(p, lanes, vector, unroll=unroll)
        if len(row) < 10:
            rows.append([p.stem, f'{lanes}×{vector}×{unroll}', row[3], row[4], '—', '—', '—', '—', '—'])
            continue
        ticks = int(row[3].replace(',', ''))
        clock = float(row[4])
        speed = int(row[5].replace(',', ''))
        rec = {'L': lanes, 'V': vector, 'U': unroll, 'ticks': ticks, 'mhz': clock, 'steps_per_s': speed,
               'luts': int(row[6].replace(',', '')), 'ffs': int(row[7].replace(',', '')),
               'brams': int(row[8].replace(',', '')), 'muls': int(row[9].replace(',', ''))}
        results[p.stem] = rec
        s_str = f'{speed:,}'
        if prev and p.stem in prev and prev[p.stem].get('steps_per_s', 0) > 0:
            ratio = speed / prev[p.stem]['steps_per_s']
            ratios.append(ratio)
            s_str = f'{speed:,} ({ratio:.3f}×)'
        rows.append([p.stem, f'{lanes}×{vector}×{unroll}', row[3], row[4], s_str, row[6], row[7], row[8], row[9]])
    if prev and ratios:
        gm = float(np.exp(np.mean(np.log(ratios))))
        rows.append(['**geomean**', '', '', '', f'**{gm:.3f}×**', '', '', '', ''])
    print(table(['Model', 'L×V×U', 'Ticks/step', 'MHz', 'Steps/s', 'LUTs', 'FFs', 'BRAMs', 'Muls'], rows), end='')
    if save:
        Path(save).write_text(json.dumps(results, indent=2) + '\n')


def table(columns, rows):
    rows = [row + [''] * (len(columns) - len(row)) for row in rows]
    return ''.join('| ' + ' | '.join(map(str, row)) + ' |\n' for row in [columns, ['---'] * len(columns), *rows])


def paragraph(text, indent=''):
    return textwrap.fill(text, 79, subsequent_indent=indent, break_on_hyphens=False) + '\n'


FAST_MODELS = [
    ROOT / 'models/tiny-16k-v4.pc',
    ROOT / 'models/mingru6-ecp5.pc',
    ROOT / 'models/mingru7-units448-k7.pc',
    ROOT / 'models/chess-k7.pc',
    ROOT / 'models/driving-k7-v2.pc',
]


def _torture_models():
    """Synthetic edge-case models covering every SPEC.md op, wide bounds, odd dims, scalar & vector inputs."""
    rng = np.random.default_rng(42)
    out = []
    for k, (vec, high, weights, bhigh) in enumerate([
        (False, 100, 3, 50),    # 3-bit weights, scalar input
        (False, 600, 15, 2),    # wide 16/32-bit activations & sums, scalar input
        (True, 127, 3, 50),     # 3-bit weights, vector input with odd dims
        (True, 400, 127, 2),    # 8-bit weights, wide activations, vector input
    ]):
        i, m, n = (33, 37, 41) if k % 2 else (17, 19, 23)
        def cmat(name, *shape, h):
            rows = rng.integers(-h, h + 1, shape).reshape(-1, shape[-1]).tolist()
            return [f'const {name} ' + ' '.join(map(str, shape))] + [' '.join(map(str, r)) for r in rows]
        inp = f'in x {m} -{min(high, 128)} {min(high, 127)}' if vec else f'in x {i}'
        first = 'add e x b0' if vec else 'row e E x'
        extra_c = cmat('b0', m, h=min(high, 50)) if vec else cmat('E', i, m, h=min(high, 100))
        text = '\n'.join([
            'permacast 0', inp, f'state h {n} -{high} {high}', f'state o {m} -15 15',
            *extra_c, *cmat('W', n, m, h=weights), *cmat('R', n, n, h=weights),
            *cmat('U', n, n, h=weights), *cmat('b', n, h=bhigh),
            *cmat('V', m, n, h=weights), *cmat('T', 8, h=min(high, 100)),
            f'rand dice {m} 3', f'rand coin {n} 1',
            first, 'matmul p W e', f'shr p1 p {8 if weights > 20 else 0}', 'matmul r R p1',
            'matmul q U h', 'add s r q', 'mul t s b',
            'shr u t 4', 'sub v u h', f'clamp w v -{high} {high}', 'next h w', 'matmul y V w',
            'take luck T dice', 'add lucky y luck', 'argmax pick lucky', 'mul z lucky o',
            'shr f z 3', 'clamp c f -15 15', 'next o c', f'out {"pick" if k == 0 else "lucky"}',
        ]) + '\n'
        data = (rng.integers(-min(high, 128), min(high, 127) + 1, (16, m)).tolist()
                if vec else bytes(rng.integers(0, i, 16).tolist()))
        out.append((f'torture_{k}', text, data, 1 + k * 997))
    return out


def run_fast_bench(paths, only='all', streams=STREAMS, save=None, compare=None):
    """Fast (~20s) bit-exact verification + baseline throughput benchmark with optional JSON compare."""
    paths = paths or [p for p in FAST_MODELS if p.exists()]
    do_cpu = only in ('all', 'cpu')
    do_gpu = only in ('all', 'gpu')
    prev = json.loads(Path(compare).read_text()) if compare else None

    with tempfile.TemporaryDirectory() as tmp:
        cpu_bin = Path(tmp) / 'cpu'
        if do_cpu:
            run('cc', '-O3', '-march=native', '-fwrapv', '-o', cpu_bin, ROOT / 'cpu.c')
        if do_gpu:
            import gpu

        # 1. Edge-case bit-exact torture tests
        for name, text, data, seed in _torture_models():
            model = Model(text, seed)
            expected = ''.join(' '.join(map(str, model.step(x))) + '\n' for x in data)
            if do_cpu:
                mp = Path(tmp) / f'{name}.pc'
                mp.write_text(text)
                res = subprocess.run([cpu_bin, mp, str(seed)], input=encode_inputs(model, data),
                                     capture_output=True, check=True)
                assert res.stdout.decode() == expected, f'{name}: cpu.c mismatch'
            if do_gpu:
                gpu.speed(text, 16, 1)
                gpu.speed(text, 16, 16)

        # 2. Real model benchmarks (bit-exact checked)
        results = {}
        rows = []
        ratios = {'cpu': [], 'gpu_1': [], 'gpu_b': []}
        for p in paths:
            text = p.read_text()
            model = Model(text)
            rec = {}
            if do_cpu:
                probe = inputs(model, 16)
                res0 = subprocess.run([cpu_bin, p.resolve()], input=encode_inputs(model, probe),
                                      capture_output=True, check=True)
                assert res0.stdout.decode() == outputs(text, probe), f'{p.stem}: cpu.c mismatch'
                est = max(1.0, float(res0.stderr.decode().split()[0]))
                n_steps = max(256, min(40000, int(round(est * 0.45))))
                block = encode_inputs(model, inputs(model, 128))
                reps, rem = divmod(n_steps, 128)
                payload = block * reps + (encode_inputs(model, inputs(model, rem)) if rem else b'')
                best = 0.0
                for _ in range(2):
                    r = subprocess.run([cpu_bin, p.resolve()], input=payload, capture_output=True, check=True)
                    best = max(best, float(r.stderr.decode().split()[0]))
                rec['cpu'] = best
            if do_gpu:
                g1_est = gpu.speed(text, 64, 1)
                g1_steps = max(200, min(50000, int(round(g1_est * 0.4))))
                rec['gpu_1'] = gpu.speed(text, g1_steps, 1)
                gb_est = gpu.speed(text, 32, streams)
                gb_steps = max(64, min(4000, int(round(gb_est * 0.4))))
                rec['gpu_b'] = gpu.speed(text, gb_steps, streams) * streams
            results[p.stem] = rec

            def fmt(key, rec=rec, stem=p.stem):
                if key not in rec:
                    return '—'
                val = rec[key]
                if prev and stem in prev and key in prev[stem] and prev[stem][key] > 0:
                    ratio = val / prev[stem][key]
                    ratios[key].append(ratio)
                    return f'{round(val):,} ({ratio:.2f}×)'
                return f'{round(val):,}'

            rows.append([p.stem, fmt('cpu'), fmt('gpu_1'), fmt('gpu_b')])

    if prev:
        gmean = lambda xs: float(np.exp(np.mean(np.log(xs)))) if xs else None
        rows.append([
            '**geomean**',
            *(f'**{gmean(ratios[k]):.2f}×**' if ratios[k] else '—' for k in ('cpu', 'gpu_1', 'gpu_b')),
        ])
    print(table(['Model', 'CPU 1-core s/s', 'GPU 1-stream s/s', f'GPU {streams:,} s/s'], rows), end='')
    if save:
        Path(save).write_text(json.dumps(results, indent=2) + '\n')


RTL_MODELS = [
    (ROOT / 'models/levels3-units404.pc', 256, 8, 2),
    (ROOT / 'models/mingru7-units448-k7.pc', 512, 64, 8),
    (ROOT / 'models/chess-k7.pc', 512, 64, 8),
    (ROOT / 'models/driving-k7-v2.pc', 512, 64, 8),
]


def _synth_xc7(tmp):
    """Run Yosys XC7 synthesis and return (luts, ffs, ramb36, ramb18, dsp48, ltp)."""
    run('yosys', '-q', '-p',
        'read_verilog permacast.v; synth_xilinx -family xc7 -top permacast; '
        'tee -o stat.txt stat; setattr -mod -unset keep_hierarchy; flatten; '
        'delete t:FD* t:RAM* t:DSP48* t:SRL*; tee -o ltp.txt ltp',
        cwd=tmp)
    out = (Path(tmp) / 'stat.txt').read_text()
    if '=== design hierarchy ===' in out:
        out = out.split('=== design hierarchy ===')[-1]
    def grab(pat):
        return sum(int(m) for m in re.findall(pat, out, re.M))
    luts = grab(r'^\s*(\d+)\s+LUT[1-6]\b')
    ffs = grab(r'^\s*(\d+)\s+FD[A-Z0-9_]*\b')
    r36 = grab(r'^\s*(\d+)\s+RAMB36E1\b')
    r18 = grab(r'^\s*(\d+)\s+RAMB18E1\b')
    dsp = grab(r'^\s*(\d+)\s+DSP48E1\b')
    ltp_txt = (Path(tmp) / 'ltp.txt').read_text()
    m_ltp = re.search(r'Longest topological path in \S+ \(length=(\d+)\)', ltp_txt)
    ltp = int(m_ltp.group(1)) if m_ltp else -1
    return luts, ffs, r36, r18, dsp, ltp


def run_rtl_bench(paths, lanes=None, vector=None, unroll=None, synth_k7=False, save=None, compare=None):
    """Fast bit-exact Verilator tick (and optional Yosys XC7 area) loop for compile.py."""
    prev = json.loads(Path(compare).read_text()) if compare else None
    specs = ([(p, lanes or 512, vector or vector_lanes(lanes or 512), unroll or 1) for p in paths]
             if paths else
             [(p, lanes or L, vector or V, unroll or U) for p, L, V, U in RTL_MODELS])

    # 1. Bit-exact Verilator torture tests (odd dims, wide bounds, scalar & vector inputs)
    u_torture = max(s[3] for s in specs)
    with tempfile.TemporaryDirectory() as tmp:
        for name, text, data, seed in _torture_models():
            m = Model(text, seed)
            vec = m.shape[m.input][0] if m.shape[m.input] else 0
            exp = ''.join(' '.join(map(str, m.step(x))) + '\n' for x in data[:8])
            tdir = Path(tmp) / name
            tdir.mkdir()
            (tdir / 'model.pc').write_text(text)
            L_t, V_t = max(16, u_torture), max(4, u_torture)
            run(sys.executable, ROOT / 'compile.py', 'model.pc', '.', str(L_t), str(V_t), str(u_torture), cwd=tdir)
            run('verilator', '--binary', '-Wno-WIDTH', '-j', '0', '-MAKEFLAGS', 'OPT_FAST=-O0 OPT_GLOBAL=-O0',
                '--top', 'tb', ROOT / 'tb.v', 'permacast.v', '--Mdir', 'obj', '-o', 'sim', cwd=tdir)
            (tdir / 'in').write_bytes(encode_inputs(m, data[:8]))
            run('./obj/sim', '+in=in', '+out=out', f'+seed={seed}', *([f'+vec={vec}'] if vec else []), cwd=tdir)
            assert (tdir / 'out').read_text() == exp, f'{name}: RTL differs from ref.py (U={u_torture})'

    # 2. Measure flagship models (bit-exact in Verilator, optional XC7 synthesis)
    results, rows, ratios = {}, [], []
    for p, L, V, U in specs:
        text = p.read_text()
        m = Model(text)
        data = inputs(m, 4)
        vec = m.shape[m.input][0] if m.shape[m.input] else 0
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'in').write_bytes(encode_inputs(m, data))
            run(sys.executable, ROOT / 'compile.py', p.resolve(), '.', str(L), str(V), str(U), cwd=tmp)
            run('verilator', '--binary', '-Wno-WIDTH', '-j', '0', '-MAKEFLAGS', 'OPT_FAST=-O0 OPT_GLOBAL=-O0',
                '--top', 'tb', ROOT / 'tb.v', 'permacast.v', '--Mdir', 'obj', '-o', 'sim', cwd=tmp)
            ticks = int(run('./obj/sim', '+in=in', '+out=out', *([f'+vec={vec}'] if vec else []), cwd=tmp).split()[0])
            assert (Path(tmp) / 'out').read_text() == outputs(text, data), f'{p.stem}: RTL differs from ref.py'
            sps150 = 150e6 / ticks
            rec = {'L': L, 'V': V, 'U': U, 'ticks': ticks, 'sps150': sps150}
            if synth_k7 and 'k7' in p.stem:
                luts, ffs, r36, r18, dsp, ltp = _synth_xc7(tmp)
                rec.update({'luts': luts, 'ffs': ffs, 'r36': r36, 'r18': r18, 'dsp': dsp, 'ltp': ltp})
            results[p.stem] = rec
            t_str = f'{ticks:,}'
            s_str = f'{round(sps150):,}'
            if prev and p.stem in prev and prev[p.stem]['ticks'] > 0:
                ratio = prev[p.stem]['ticks'] / ticks
                ratios.append(ratio)
                s_str = f'{round(sps150):,} ({ratio:.2f}×)'
            row = [p.stem, f'{L}×{V}×{U}', t_str, s_str]
            if synth_k7:
                if 'luts' in rec:
                    row += [f"{rec['luts']:,}", f"{rec['ffs']:,}", f"{rec['r36']}+{rec['r18']}", f"{rec['dsp']}", f"{rec['ltp']}"]
                else:
                    row += ['—', '—', '—', '—', '—']
            rows.append(row)
    if prev and ratios:
        gm = float(np.exp(np.mean(np.log(ratios))))
        rows.append(['**geomean**', '', '', f'**{gm:.2f}×**'] + ([''] * 5 if synth_k7 else []))
    cols = ['Model', 'L×V×U', 'Ticks/step', 'Proj @ 150 MHz']
    if synth_k7:
        cols += ['LUTs', 'FFs', 'R36+R18', 'DSPs', 'LTP']
    print(table(cols, rows), end='')
    if save:
        Path(save).write_text(json.dumps(results, indent=2) + '\n')


TINY_RTL_MODELS = [
    ROOT / 'models/tiny-16k-v4.pc',
    ROOT / 'models/tiny-16k-2x2.pc',
    ROOT / 'models/chess-tiny-16k.pc',
    ROOT / 'models/driving-tiny-16k-2x2.pc',
]


def _resolve_liberty(liberty=None):
    if liberty:
        p = Path(liberty)
        assert p.is_file(), f'liberty file not found: {p}'
        return p.resolve()
    env = os.environ.get('PERMACAST_LIBERTY')
    if env and Path(env).is_file():
        return Path(env).resolve()
    cand = ROOT / 'data/sg13g2_stdcell_typ_1p20V_25C.lib'
    if cand.is_file():
        return cand.resolve()
    ciel = sorted(Path.home().glob('.ciel/ciel/ihp-sg13g2/versions/*/ihp-sg13g2/libs.ref/sg13g2_stdcell/lib/sg13g2_stdcell_typ_1p20V_25C.lib'))
    if ciel:
        return ciel[-1].resolve()
    raise FileNotFoundError(
        'SG13G2 liberty file not found; pass --liberty PATH, set PERMACAST_LIBERTY, '
        'install ihp-sg13g2 via ciel, or place sg13g2_stdcell_typ_1p20V_25C.lib in data/'
    )


def _synth_sg13g2(tmp, lib):
    """Synthesize permacast.v (--tiny) to IHP SG13G2 and return (ffs, seq_um2, comb_um2, total_um2, ltp)."""
    run('yosys', '-q', '-p',
        f'read_liberty -lib {lib}; read_verilog -DSYNTHESIS permacast.v; '
        f'setattr -mod -unset keep_hierarchy; synth -top permacast -flatten; '
        f'dfflibmap -liberty {lib}; abc -liberty {lib}; opt_clean; '
        f'tee -o stat.txt stat -liberty {lib}; delete t:sg13g2_df*; tee -o ltp.txt ltp',
        cwd=tmp)
    st = (Path(tmp) / 'stat.txt').read_text()
    m_tot = re.search(r"Chip area for module '\\permacast':\s+([0-9.]+)", st)
    m_seq = re.search(r'of which used for sequential elements:\s+([0-9.]+)', st)
    total = float(m_tot.group(1)) if m_tot else 0.0
    seq = float(m_seq.group(1)) if m_seq else 0.0
    comb = max(0.0, total - seq)
    ffs = sum(int(x) for x in re.findall(r'^\s*(\d+)\s+\S+\s+sg13g2_df\S*\b', st, re.M))
    ltp_txt = (Path(tmp) / 'ltp.txt').read_text()
    m_ltp = re.search(r'Longest topological path in \S+ \(length=(\d+)\)', ltp_txt)
    ltp = int(m_ltp.group(1)) if m_ltp else -1
    return ffs, seq, comb, total, ltp


def run_tiny_rtl_bench(paths, liberty=None, save=None, compare=None):
    """Fast bit-exact Verilator + Yosys/ABC IHP SG13G2 ASIC area/timing loop for compile.py --tiny."""
    lib = _resolve_liberty(liberty)
    prev = json.loads(Path(compare).read_text()) if compare else None
    models = paths or TINY_RTL_MODELS

    # 1. Bit-exact Verilator torture tests in --tiny 1x1 mode
    def _torture_one(item):
        name, text, data, seed = item
        m = Model(text, seed)
        vec = m.shape[m.input][0] if m.shape[m.input] else 0
        exp = ''.join(' '.join(map(str, m.step(x))) + '\n' for x in data[:8])
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            (tdir / 'model.pc').write_text(text)
            run(sys.executable, ROOT / 'compile.py', 'model.pc', '.', '1', '1', '--tiny', cwd=tdir)
            run('verilator', '--binary', '-Wno-WIDTH', '-j', '1', '-MAKEFLAGS', 'OPT_FAST=-O0 OPT_GLOBAL=-O0',
                '--top', 'tb', ROOT / 'tb.v', 'permacast.v', '--Mdir', 'obj', '-o', 'sim', cwd=tdir)
            (tdir / 'in').write_bytes(encode_inputs(m, data[:8]))
            run('./obj/sim', '+in=in', '+out=out', f'+seed={seed}', *([f'+vec={vec}'] if vec else []), cwd=tdir)
            assert (tdir / 'out').read_text() == exp, f'{name}: --tiny RTL differs from ref.py'

    def _measure_one(p):
        text = p.read_text()
        m = Model(text)
        data = inputs(m, 8)
        vec = m.shape[m.input][0] if m.shape[m.input] else 0
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            (tdir / 'in').write_bytes(encode_inputs(m, data))
            run(sys.executable, ROOT / 'compile.py', p.resolve(), '.', '1', '1', '--tiny', cwd=tdir)
            run('verilator', '--binary', '-Wno-WIDTH', '-j', '1', '-MAKEFLAGS', 'OPT_FAST=-O0 OPT_GLOBAL=-O0',
                '--top', 'tb', ROOT / 'tb.v', 'permacast.v', '--Mdir', 'obj', '-o', 'sim', cwd=tdir)
            ticks = int(run('./obj/sim', '+in=in', '+out=out', *([f'+vec={vec}'] if vec else []), cwd=tdir).split()[0])
            assert (tdir / 'out').read_text() == outputs(text, data), f'{p.stem}: --tiny RTL differs from ref.py'
            ffs, seq, comb, total, ltp = _synth_sg13g2(tdir, lib)
            return p.stem, {'ticks': ticks, 'ffs': ffs, 'seq_um2': seq, 'comb_um2': comb, 'total_um2': total, 'ltp': ltp}

    with ThreadPoolExecutor(min(6, len(models) + 4)) as pool:
        t_futs = [pool.submit(_torture_one, item) for item in _torture_models()]
        m_futs = [pool.submit(_measure_one, p) for p in models]
        for f in t_futs:
            f.result()
        measured = [f.result() for f in m_futs]

    results, rows, ratios = {}, [], []
    for name, rec in measured:
        results[name] = rec
        tot_s = f"{rec['total_um2']:,.0f}"
        if prev and name in prev and prev[name]['total_um2'] > 0:
            ratio = rec['total_um2'] / prev[name]['total_um2']
            ratios.append(ratio)
            tot_s = f"{rec['total_um2']:,.0f} ({ratio:.3f}×)"
        # Calibrated against real LibreLane IHP SG13G2 physical GDSII signoff:
        # usable core areas are 126,685 (2x2), 193,261 (3x2), 259,837 um2 (4x2),
        # and post-CTS/resizer (+UART) expands core-only Yosys area by ~1.34x.
        est_pr = (rec['total_um2'] + 8000.0) * 1.34
        pct2x2 = est_pr / 126685.0 * 100.0
        pct3x2 = est_pr / 193261.0 * 100.0
        slot = (f"2×2 (~{pct2x2:.0f}%)" if pct2x2 <= 74.0 else
                f"3×2 (~{pct3x2:.0f}%)" if pct3x2 <= 74.0 else
                f"4×2 (~{est_pr / 259837.0 * 100.0:.0f}%)")
        rows.append([name, f"{rec['ticks']:,}", f"{rec['ffs']:,}", f"{rec['seq_um2']:,.0f}",
                     f"{rec['comb_um2']:,.0f}", tot_s, f"{rec['ltp']}", slot])
    if prev and ratios:
        gm = float(np.exp(np.mean(np.log(ratios))))
        rows.append(['**geomean**', '', '', '', '', f'**{gm:.3f}×**', '', ''])
    print(table(['Model', 'Ticks/step', 'FFs', 'Seq µm²', 'Comb µm²', 'Total µm²', 'LTP', 'Est. TT'], rows), end='')
    if save:
        Path(save).write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('models', nargs='*', type=Path)
    parser.add_argument('--lanes', nargs='+', type=int, default=[1, 32, 256], help='matrix lanes')
    parser.add_argument('--valid', type=Path, help='held-out text to score the models on')
    parser.add_argument('--fast', action='store_true', help='fast bit-exact verify + baseline speed loop')
    parser.add_argument('--rtl', action='store_true', help='fast bit-exact Verilator tick (+ optional XC7 synth) loop')
    parser.add_argument('--tiny-rtl', action='store_true', help='fast bit-exact Verilator + SG13G2 ASIC area/LTP loop')
    parser.add_argument('--ecp5', action='store_true', help='real routed ECP5-85F P&R loop (Track 2 Compiler Golf)')
    parser.add_argument('--liberty', type=Path, help='path to SG13G2 .lib for --tiny-rtl')
    parser.add_argument('--vector', type=int, help='override vector lanes for --rtl/--ecp5')
    parser.add_argument('--unroll', type=int, default=None, help='override K-unroll factor for --rtl/--ecp5')
    parser.add_argument('--synth-k7', action='store_true', help='run Yosys XC7 synthesis in --rtl')
    parser.add_argument('--only', choices=['all', 'cpu', 'gpu'], default='all', help='subset for --fast')
    parser.add_argument('--save', type=Path, help='save JSON metrics from --fast/--rtl/--tiny-rtl/--ecp5')
    parser.add_argument('--compare', type=Path, help='compare --fast/--rtl/--tiny-rtl/--ecp5 against a saved JSON')
    parser.add_argument('--energy', action='store_true', help='measure NVML GPU + RAPL CPU Watts and Joules/step')
    parser.add_argument('--seconds', type=float, default=3.0, help='steady-state measurement window for --energy')
    parser.add_argument('--streams', type=int, default=STREAMS, help='batched GPU streams for --energy/--fast')
    parser.add_argument('--json', type=Path, help='optional JSON output path for --energy')
    parser.add_argument('--write-bench', action='store_true', help='overwrite BENCH.md (default prints to stdout)')
    args = parser.parse_args()
    if args.ecp5:
        L_val = args.lanes[0] if len(args.lanes) == 1 else 256
        run_ecp5_bench(args.models, lanes=L_val, vector=args.vector or 8, unroll=args.unroll or 2,
                       save=args.save, compare=args.compare)
        sys.exit(0)
    if args.tiny_rtl:
        run_tiny_rtl_bench(args.models, liberty=args.liberty, save=args.save, compare=args.compare)
        sys.exit(0)
    if args.rtl:
        L_override = args.lanes[0] if len(args.lanes) == 1 else None
        run_rtl_bench(args.models, lanes=L_override, vector=args.vector, unroll=args.unroll,
                      synth_k7=args.synth_k7, save=args.save, compare=args.compare)
        sys.exit(0)
    if args.fast:
        run_fast_bench(args.models, only=args.only, streams=args.streams, save=args.save, compare=args.compare)
        sys.exit(0)
    if not args.models:
        parser.error('the following arguments are required: models')
    if args.energy:
        run_energy_bench(args.models, seconds=args.seconds, streams=args.streams, json_out=args.json)
        sys.exit(0)
    import torch
    import train
    models = [measure_model(p, args.valid) for p in args.models]  # one at a time, since they are timed
    with ProcessPoolExecutor(BUILDS) as pool:
        chips = list(pool.map(measure_chip, *zip(*[(p, n, vector_lanes(n)) for p in args.models for n in args.lanes])))
    report = (
        '# Bench\n\n'
        + paragraph('What the compiler makes of each model, written by `python bench.py`. Every chip and '
                    'every CPU run here matches the reference exactly.')
        + '\n## Models\n\n'
        + paragraph('- **ROM and RAM bits** are the memory the model declares: its constants, and every '
                    'other vector.', '  ')
        + (paragraph(f'- **Bits per byte** are the cross-entropy of the next byte on {args.valid.name}, in its '
                     f'first 2,048 windows of {train.TIME} bytes, each begun from zero state. Lower is '
                     'better.', '  ') if args.valid else '')
        + paragraph(f"- **CPU steps per second** are for `cpu.c` built with GCC {version('cc', '--version')}, "
                    f'on one core of the {processor()}, the best of three runs of {STEPS:,} steps.', '  ')
        + paragraph(f'- **GPU steps per second** are for `gpu.py` (CUDA C codegen / PyTorch {torch.__version__.split("+")[0]}) on '
                    f'an {torch.cuda.get_device_name()}: one stream, and {STREAMS:,} streams together.', '  ')
        + '\n' + table(['Model', 'SHA-256', 'ROM, bits', 'RAM, bits', 'Bits per byte', 'CPU steps per second',
                        'GPU steps per second', f'GPU, {STREAMS:,} streams'], models)
        + '\n## Chips\n\n'
        + paragraph(f"- **Ticks per step** are counted in simulation with Verilator "
                    f"{version('verilator', '--version')}.", '  ')
        + paragraph('- **Clock, logic cells, flip-flops, block RAMs and multipliers** are for a Lattice '
                    f"ECP5-85F, built with Yosys {version('yosys', '-V')} and nextpnr "
                    f"{version(_nextpnr_bin(), '--version')} at seed 1.", '  ')
        + '\n' + table(['Model', 'Matrix lanes', 'Vector lanes', 'Ticks per step', 'Clock, MHz', 'Steps per second',
                        'Logic cells', 'Flip-flops', 'Block RAMs', 'Multipliers'], chips))
    if args.write_bench:
        (ROOT / 'BENCH.md').write_text(report)
    else:
        print(report, end='')
