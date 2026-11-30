"""The GPU baseline: a Permacast model run with PyTorch on a GPU.

python gpu.py model.pc [streams]    prints the steps per second of each stream

It runs copies of the model side by side, the streams, each with a seed of
its own, and checks the first against the reference. One stream is what a
chip does; many show what a GPU does best. Every step is one CUDA graph.

A matrix product runs in 32-bit floats when the bounds show that every sum is
exact in them, and in 64-bit floats otherwise. The random generator is a
linear map on the 32 bits of its state, so all the numbers of a step come
from one product with its powers.
"""
import ctypes
import sys
import time

import numpy as np
import torch

from ref import STEP, Model

torch.backends.cuda.matmul.allow_tf32 = False  # TF32 would round


class NVML:
    """Zero-dependency ctypes wrapper around libnvidia-ml.so.1 energy counters."""

    def __init__(self, index=0):
        self.lib = ctypes.CDLL('libnvidia-ml.so.1')
        assert self.lib.nvmlInit_v2() == 0, 'nvmlInit_v2 failed'
        self.handle = ctypes.c_void_p()
        assert self.lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(self.handle)) == 0

    def energy_mj(self):
        val = ctypes.c_ulonglong()
        rc = self.lib.nvmlDeviceGetTotalEnergyConsumption(self.handle, ctypes.byref(val))
        return val.value if rc == 0 else None

    def power_w(self):
        val = ctypes.c_uint()
        rc = self.lib.nvmlDeviceGetPowerUsage(self.handle, ctypes.byref(val))
        return val.value / 1000.0 if rc == 0 else None

    def idle_watts(self, seconds=1.0):
        # Measure before initializing CUDA so we capture true P8 idle rather than P0 context-awake draw.
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
        e0, t0 = self.energy_mj(), time.perf_counter()
        time.sleep(seconds)
        e1, t1 = self.energy_mj(), time.perf_counter()
        if e0 is not None and e1 is not None and e1 >= e0:
            return (e1 - e0) / 1000.0 / (t1 - t0)
        return self.power_w()

    def close(self):
        self.lib.nvmlShutdown()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def xorshift(s):
    s ^= s << 13 & 0xFFFFFFFF
    s ^= s >> 17
    return s ^ (s << 5 & 0xFFFFFFFF)


def powers(n):
    """The bits of the generator after 1 to n draws, as a linear map of its
    bits before: column 32*d + b gives bit b after d + 1 draws."""
    step = np.array([[xorshift(1 << i) >> b & 1 for b in range(32)] for i in range(32)])
    p, out = np.eye(32, dtype=np.int64), []
    for _ in range(n):
        p = p @ step % 2
        out.append(p)
    return np.concatenate(out, 1) if out else np.zeros((32, 0), np.int64)


class Streams:
    """Copies of a model, run side by side on a GPU."""

    def __init__(self, text, streams, device='cuda'):
        self.m = m = Model(text)
        self.device = device
        self.const = {n: torch.tensor(c, device=device) for n, c in m.const.items()}
        self.float = {}  # each matrix of a product, in a float type whose sums are exact
        for _, op, args in m.code:
            if op == 'matmul':
                a, b = args
                biggest = (np.abs(m.const[a]).sum(1) * max(map(abs, m.range[b]))).max()
                self.float[a] = self.const[a].to(torch.float32 if biggest < 2**24 else torch.float64).T
        self.powers = torch.tensor(powers(sum(n for n, _ in m.rand.values())), dtype=torch.float32, device=device)
        seeds = np.arange(1, streams + 1, dtype=np.int64)  # the first stream has the seed of the reference
        self.seeds = torch.tensor(seeds[:, None] >> np.arange(32) & 1, dtype=torch.float32, device=device)
        self.bits = self.seeds.clone()
        self.state = {h: torch.zeros(streams, len(s), dtype=torch.long, device=device) for h, s in m.state.items()}
        self.vec = bool(m.shape[m.input])
        self.x = torch.zeros((streams, m.shape[m.input][0]) if self.vec else (streams,), dtype=torch.long, device=device)

    def reset(self):
        """Back to before the first step, in place, as a CUDA graph needs."""
        self.bits.copy_(self.seeds)
        for h in self.state.values():
            h.zero_()

    def step(self):
        m, v = self.m, {**self.const, **self.state, self.m.input: self.x}
        drawn = (self.bits @ self.powers % 2).view(len(self.x), -1, 32)
        first = 0
        for y, (n, b) in m.rand.items():
            top = drawn[:, first:first + n, 32 - b:].long()
            v[y] = (top << torch.arange(b, device=self.device)).sum(-1)
            first += n
        if first:
            self.bits.copy_(drawn[:, -1])
        for y, op, args in m.code:
            if op == 'matmul':
                w = self.float[args[0]]
                v[y] = (v[args[1]].to(w.dtype) @ w).long()
            elif op == 'argmax':
                v[y] = v[args[0]].argmax(-1, keepdim=True)
            else:  # the reference's own operations work on a batch of vectors
                v[y] = STEP[op](v, *args)
        for h, a in m.next.items():
            self.state[h].copy_(v[a])
        return v[m.output]


def speed(text, steps, streams=1):
    """The steps per second of each stream, after checking the first against the reference."""
    s = Streams(text, streams)
    lo, hi = s.m.range[s.m.input]
    span = hi - lo + 1
    if s.vec:
        n = s.m.shape[s.m.input][0]
        idx = torch.arange(steps * n, device=s.device).view(steps, n)
        inputs = lo + (idx * 7 % span)
    else:
        inputs = lo + (torch.arange(steps, device=s.device) * 7 % span)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):  # warm up before capture, as CUDA graphs need
        s.step()
    torch.cuda.current_stream().wait_stream(side)
    s.reset()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):  # records the step without running it
        out = s.step()
    first = torch.zeros(steps, *out.shape[1:], dtype=torch.long, device=s.device)  # the first stream's outputs
    torch.cuda.synchronize()
    start = time.perf_counter()
    for i in range(steps):
        if s.vec:
            s.x.copy_(inputs[i])
        else:
            s.x.fill_(inputs[i])
        graph.replay()
        first[i].copy_(out[0])
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    reference = Model(text)
    for x, y in zip(inputs.tolist(), first.cpu().numpy()):
        assert (reference.step(x) == y).all(), 'the GPU differs from the reference'
    return steps / seconds


def energy(text, streams=1, seconds=3.0, warmup=0.5, nvml=None):
    """Measure bit-exact steady-state GPU throughput, Watts, and Joules/step via NVML.

    Returns dict with keys: streams, total_steps, seconds, steps_per_s, watts,
    joules, j_per_step, steps_per_j.
    """
    buf = 64
    s = Streams(text, streams)
    lo, hi = s.m.range[s.m.input]
    span = hi - lo + 1
    if s.vec:
        n = s.m.shape[s.m.input][0]
        idx = torch.arange(buf * n, device=s.device).view(buf, n)
        inputs = lo + (idx * 7 % span)
    else:
        inputs = lo + (torch.arange(buf, device=s.device) * 7 % span)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        s.step()
    torch.cuda.current_stream().wait_stream(side)
    s.reset()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = s.step()
    first = torch.zeros(buf, *out.shape[1:], dtype=torch.long, device=s.device)

    def run_n(n_iters):
        for i in range(n_iters):
            j = i % buf
            if s.vec:
                s.x.copy_(inputs[j])
            else:
                s.x.fill_(inputs[j])
            graph.replay()
            first[j].copy_(out[0])

    # Verify bit-exactness against ref.py before timing.
    check_n = min(buf, 16)
    torch.cuda.synchronize()
    run_n(check_n)
    torch.cuda.synchronize()
    reference = Model(text)
    for x, y in zip(inputs[:check_n].tolist(), first[:check_n].cpu().numpy()):
        assert (reference.step(x) == y).all(), 'the GPU differs from the reference'

    # Warm up to steady-state clocks and estimate step rate for an uninterrupted window.
    chunk = 64 if streams == 1 else 16
    t_w0 = time.perf_counter()
    warm_iters = 0
    while time.perf_counter() - t_w0 < warmup:
        run_n(chunk)
        torch.cuda.synchronize()
        warm_iters += chunk
    warm_dt = time.perf_counter() - t_w0
    n_iters = max(chunk, int(round((warm_iters / max(warm_dt, 1e-6)) * seconds)))

    own_nvml = nvml is None
    meter = NVML() if own_nvml else nvml
    try:
        torch.cuda.synchronize()
        e0, t0 = meter.energy_mj(), time.perf_counter()
        run_n(n_iters)
        torch.cuda.synchronize()
        t1, e1 = time.perf_counter(), meter.energy_mj()
        dt = t1 - t0
        if e0 is not None and e1 is not None and e1 > e0:
            joules = (e1 - e0) / 1000.0
        else:
            joules = (meter.power_w() or 0.0) * dt
    finally:
        if own_nvml:
            meter.close()

    total_steps = n_iters * streams
    watts = joules / dt
    return {
        'streams': streams,
        'total_steps': total_steps,
        'seconds': dt,
        'steps_per_s': total_steps / dt,
        'watts': watts,
        'joules': joules,
        'j_per_step': joules / total_steps,
        'steps_per_j': total_steps / joules if joules > 0 else 0.0,
    }


if __name__ == '__main__':
    print(f'{speed(open(sys.argv[1]).read(), 2000, *map(int, sys.argv[2:])):,.0f} steps per second')
