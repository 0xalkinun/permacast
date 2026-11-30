"""Measure the chips the compiler makes, against the CPU and GPU baselines.

python bench.py model.pc ... [--lanes n ...] [--valid text]    writes BENCH.md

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
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from concurrent.futures import ProcessPoolExecutor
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


def measure_chip(path, lanes, vector):
    """The speed and size of a model's chip, with its matrix and vector lanes."""
    text = path.read_text()
    model = Model(text)
    data = inputs(model, 8)
    vec = model.shape[model.input][0] if model.shape[model.input] else 0
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, 'in').write_bytes(encode_inputs(model, data))
        run(sys.executable, ROOT / 'compile.py', path.resolve(), '.', str(lanes), str(vector), cwd=tmp)
        run('verilator', '--binary', '-Wno-WIDTH', '-j', '0', '--top', 'tb', ROOT / 'tb.v',
            'permacast.v', '--Mdir', 'obj', '-o', 'sim', cwd=tmp)
        sim_args = ['./obj/sim', '+in=in', '+out=out', *([f'+vec={vec}'] if vec else [])]
        ticks = int(run(*sim_args, cwd=tmp).split()[0])
        assert Path(tmp, 'out').read_text() == outputs(text, data), f'{path}: the chip differs from the reference'
        run('yosys', '-q', '-p', 'read_verilog permacast.v; synth_ecp5 -top permacast -json synth.json', cwd=tmp)
        try:
            run('nextpnr-ecp5', '--85k', '--package', 'CABGA381', '--json', 'synth.json', '--seed', '1',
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


def table(columns, rows):
    rows = [row + [''] * (len(columns) - len(row)) for row in rows]
    return ''.join('| ' + ' | '.join(map(str, row)) + ' |\n' for row in [columns, ['---'] * len(columns), *rows])


def paragraph(text, indent=''):
    return textwrap.fill(text, 79, subsequent_indent=indent, break_on_hyphens=False) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('models', nargs='+', type=Path)
    parser.add_argument('--lanes', nargs='+', type=int, default=[1, 32, 256], help='matrix lanes')
    parser.add_argument('--valid', type=Path, help='held-out text to score the models on')
    parser.add_argument('--energy', action='store_true', help='measure NVML GPU + RAPL CPU Watts and Joules/step')
    parser.add_argument('--seconds', type=float, default=3.0, help='steady-state measurement window for --energy')
    parser.add_argument('--streams', type=int, default=STREAMS, help='batched GPU streams for --energy')
    parser.add_argument('--json', type=Path, help='optional JSON output path for --energy')
    args = parser.parse_args()
    if args.energy:
        run_energy_bench(args.models, seconds=args.seconds, streams=args.streams, json_out=args.json)
        sys.exit(0)
    import torch
    import train
    models = [measure_model(p, args.valid) for p in args.models]  # one at a time, since they are timed
    with ProcessPoolExecutor(BUILDS) as pool:
        chips = list(pool.map(measure_chip, *zip(*[(p, n, vector_lanes(n)) for p in args.models for n in args.lanes])))
    (ROOT / 'BENCH.md').write_text(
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
        + paragraph(f'- **GPU steps per second** are for `gpu.py` with PyTorch {torch.__version__.split("+")[0]} on '
                    f'an {torch.cuda.get_device_name()}: one stream, and {STREAMS:,} streams together.', '  ')
        + '\n' + table(['Model', 'SHA-256', 'ROM, bits', 'RAM, bits', 'Bits per byte', 'CPU steps per second',
                        'GPU steps per second', f'GPU, {STREAMS:,} streams'], models)
        + '\n## Chips\n\n'
        + paragraph(f"- **Ticks per step** are counted in simulation with Verilator "
                    f"{version('verilator', '--version')}.", '  ')
        + paragraph('- **Clock, logic cells, flip-flops, block RAMs and multipliers** are for a Lattice '
                    f"ECP5-85F, built with Yosys {version('yosys', '-V')} and nextpnr "
                    f"{version('nextpnr-ecp5', '--version')} at seed 1.", '  ')
        + '\n' + table(['Model', 'Matrix lanes', 'Vector lanes', 'Ticks per step', 'Clock, MHz', 'Steps per second',
                        'Logic cells', 'Flip-flops', 'Block RAMs', 'Multipliers'], chips))
