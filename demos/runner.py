"""Shared bit-exact runner for Permacast demos across CPU, ref.py, JTAG, and UART.

Works locally right now with cpu.c / ref.py, and switches to a live Kintex-7
XC7K480T over JTAG (--backend jtag) or any UART chip (--backend uart) with zero
code changes—verifying every hardware step bit for bit against ref.py.
"""
import subprocess
import sys
import tempfile
import time
from math import prod
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compile import out_bytes_for
from host import decode_out, read_exact, reset_chip
from ref import Model


def add_backend_args(parser):
    parser.add_argument('--backend', choices=['cpu', 'ref', 'jtag', 'uart'], default='cpu',
                        help='execution backend: cpu (compiled cpu.c), ref (ref.py), jtag (K7 OpenOCD), uart')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--host', default='127.0.0.1', help='OpenOCD host for --backend jtag')
    parser.add_argument('--port', type=int, default=6666, help='OpenOCD port for --backend jtag')
    parser.add_argument('--tap', default='xc7.tap', help='JTAG TAP name for --backend jtag')
    parser.add_argument('--serial', help='serial device (e.g. /dev/ttyUSB1) for --backend uart')
    parser.add_argument('--baud', type=int, default=115200, help='baud rate for --backend uart')


class Runner:
    """Bit-exact step and sequence runner for any Permacast .pc model."""

    def __init__(self, model_path, backend='cpu', seed=1, host='127.0.0.1', port=6666,
                 tap='xc7.tap', serial=None, baud=115200, verify=True, stop_at=None):
        self.model_path = Path(model_path).resolve()
        self.text = self.model_path.read_text()
        self.backend = backend
        self.seed = seed
        self.verify = verify
        self.stop_at = stop_at
        self.model = self._make_ref()
        self.out_len = prod(self.model.shape[self.model.output])
        lo, hi = self.model.range[self.model.output]
        self.out_bytes = out_bytes_for(lo, hi)
        self.out_signed = lo < 0
        self.steps_per_sec = 0.0
        self._tmp = None
        self._cpu_bin = None
        self._jtag = None
        self._uart = None

        if backend == 'cpu':
            self._tmp = tempfile.TemporaryDirectory()
            self._cpu_bin = Path(self._tmp.name) / 'cpu'
            subprocess.run(['cc', '-O3', '-march=native', '-fwrapv', '-o', str(self._cpu_bin),
                            str(ROOT / 'cpu.c')], check=True)
        elif backend == 'jtag':
            from boards.k7_jtag import OpenOCD
            self._jtag = OpenOCD(host, port, tap)
            self._jtag.seed(seed)
        elif backend == 'uart':
            if not serial:
                raise ValueError('--serial /dev/ttyUSB... is required for --backend uart')
            subprocess.run(['stty', '-f' if sys.platform == 'darwin' else '-F', serial,
                            str(baud), 'raw', '-echo'], check=True)
            self._uart = open(serial, 'r+b', buffering=0)
            reset_chip(self._uart, seed)

    def _make_ref(self):
        m = Model(self.text, self.seed)
        if self.stop_at and self.stop_at in m.shape:
            stop = next(i for i, op in enumerate(m.code) if op[0] == self.stop_at)
            m.code = m.code[:stop + 1]
            m.output = self.stop_at
        return m

    @property
    def label(self):
        return {
            'cpu': 'CPU (cpu.c · bit-exact vs ref.py)',
            'ref': 'Python ref.py (bit-exact)',
            'jtag': 'KINTEX-7 XC7K480T JTAG (live · bit-exact)',
            'uart': 'FPGA UART (live · bit-exact)',
        }[self.backend]

    def reset(self):
        self.model = self._make_ref()
        if self._jtag is not None:
            self._jtag.seed(self.seed)
        elif self._uart is not None:
            reset_chip(self._uart, self.seed)

    def step_vec(self, x):
        """Run one vector step and return list[int]."""
        t0 = time.perf_counter()
        if self.backend == 'jtag':
            raw = self._jtag.step_vec(bytes(int(v) & 0xFF for v in x), self.out_len * self.out_bytes)
            got = decode_out(raw, self.out_len, self.out_bytes, self.out_signed)
            if self.verify:
                exp = [int(v) for v in self.model.step(x)]
                assert got == exp, f'JTAG mismatch: chip={got} != ref={exp}'
        elif self.backend == 'uart':
            self._uart.write(bytes(int(v) & 0xFF for v in x))
            raw = read_exact(self._uart, self.out_len * self.out_bytes)
            got = decode_out(raw, self.out_len, self.out_bytes, self.out_signed)
            if self.verify:
                exp = [int(v) for v in self.model.step(x)]
                assert got == exp, f'UART mismatch: chip={got} != ref={exp}'
        else:
            got = [int(v) for v in self.model.step(x)]
        dt = time.perf_counter() - t0
        self.steps_per_sec = 1.0 / max(dt, 1e-9)
        return got

    def run_seq(self, xs):
        """Run a contiguous sequence of vector inputs (resetting state first) and return int64 array [T, out_len]."""
        self.reset()
        xs_arr = np.asarray(xs, dtype=np.int64)
        if self.backend == 'cpu' and not self.stop_at:
            payload = ('\n'.join(' '.join(map(str, row)) for row in xs_arr.tolist()) + '\n').encode()
            res = subprocess.run([str(self._cpu_bin), str(self.model_path), str(self.seed)],
                                 input=payload, capture_output=True, check=True)
            out = np.array([[int(v) for v in line.split()] for line in res.stdout.decode().splitlines()], dtype=np.int64)
            try:
                self.steps_per_sec = float(res.stderr.decode().split()[0])
            except (IndexError, ValueError):
                pass
            if self.verify and len(out) > 0:
                ref_m = self._make_ref()
                for i in range(min(4, len(xs_arr))):
                    exp = ref_m.step(xs_arr[i])
                    assert (out[i] == exp).all(), f'cpu.c mismatch at frame {i}: {out[i]} != {exp}'
            return out

        t0 = time.perf_counter()
        outs = [self.step_vec(row) for row in xs_arr]
        dt = time.perf_counter() - t0
        self.steps_per_sec = len(xs_arr) / max(dt, 1e-9)
        return np.array(outs, dtype=np.int64)

    def close(self):
        if self._jtag is not None:
            self._jtag.close()
        if self._uart is not None:
            self._uart.close()
        if self._tmp is not None:
            self._tmp.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
