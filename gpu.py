"""The GPU baseline: a Permacast model run on a GPU.

python gpu.py model.pc [streams]    prints the steps per second of each stream

Generates and caches a specialized CUDA C engine per model (compiled with nvcc):
- 1-stream: persistent cooperative megakernel (shared-memory 4-thread/row for
  small models, adaptive-grid 16-thread/row signed 4-bit/8-bit __dp4a for large
  models), GF(2) parallel xorshift32, parallel matmul groups, fused epilogues,
  and inline elementwise-into-matmul fusion to minimize grid barriers.
- Batched (streams > 1): contiguous int8/int32 per-tensor buffers, paired Ampere
  INT8 Tensor Core GEMMs (mma.sync.aligned.m16n8k32, adaptive 128x64 / 64x32
  tiles) with fused epilogues, 2D fused elementwise/LERP kernels, and cached
  CUDA Graph replay.
Falls back to PyTorch CUDA Graphs when nvcc is absent or PERMACAST_GPU_REF=1.
"""
import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ref import STEP, Model

torch.backends.cuda.matmul.allow_tf32 = False  # TF32 would round

CACHE_DIR = Path('/tmp/permacast_cuda_cache')
_LIB_CACHE = {}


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


# ---- GF(2) xorshift32 linear jump tables ----

def xorshift(s):
    s ^= s << 13 & 0xFFFFFFFF
    s ^= s >> 17
    return s ^ (s << 5 & 0xFFFFFFFF)


def _rand_gf2_tables(rand_dict):
    """Build uint32 GF(2) parity masks so every random draw bit is __popc(seed & mask) & 1."""
    total_draws = sum(n for n, _ in rand_dict.values())
    if total_draws == 0:
        return np.zeros(1, dtype=np.uint32), {}, 0
    cols = [xorshift(1 << i) for i in range(32)]
    step_rows = np.array([sum(((cols[i] >> b) & 1) << i for i in range(32)) for b in range(32)], dtype=np.uint32)

    def mat_mul_gf2(A, B):
        out = np.zeros(32, dtype=np.uint32)
        for r in range(32):
            acc = np.uint32(0)
            m = int(A[r])
            while m:
                lsb = m & -m
                acc ^= B[lsb.bit_length() - 1]
                m ^= lsb
            out[r] = acc
        return out

    cur = np.array([1 << b for b in range(32)], dtype=np.uint32)
    masks = []
    offsets = {}
    for name, (n, b) in rand_dict.items():
        offsets[name] = len(masks)
        for _ in range(n):
            cur = mat_mul_gf2(step_rows, cur)
            for k in range(b):
                masks.append(cur[32 - b + k])
    adv_off = len(masks)
    masks.extend(cur.tolist())
    return np.array(masks, dtype=np.uint32), offsets, adv_off


# ---- Graph analysis & fusion ----

EW_OPS = {'add', 'sub', 'mul', 'shr', 'clamp', 'lerp', 'take', 'row'}


def _build_plan(m):
    """Fuse matmul epilogues, LERP chains, parallel matmuls, and elementwise groups."""
    code = list(m.code)
    uses = {}
    for _, op, args in code:
        for a in args:
            if isinstance(a, str):
                uses[a] = uses.get(a, 0) + 1
    uses[m.output] = uses.get(m.output, 0) + 1
    for a in m.next.values():
        uses[a] = uses.get(a, 0) + 1

    dead = set()
    ops = []
    i = 0
    while i < len(code):
        if i in dead:
            i += 1
            continue
        y, op, args = code[i]
        if op == 'matmul':
            w_name, x_name = args
            ep = {'mul': None, 'add': None, 'shr': 0, 'clamp': None}
            cur, stage = y, 0
            j = i + 1
            while j < len(code):
                if j in dead:
                    j += 1
                    continue
                if uses.get(cur, 0) != 1:
                    break
                ny, nop, nargs = code[j]
                if stage <= 0 and nop == 'mul' and (
                    (nargs[0] == cur and nargs[1] in m.const) or (nargs[1] == cur and nargs[0] in m.const)
                ):
                    ep['mul'] = nargs[1] if nargs[0] == cur else nargs[0]
                    cur, stage = ny, 1
                    dead.add(j)
                elif stage <= 1 and nop == 'add' and (
                    (nargs[0] == cur and nargs[1] in m.const) or (nargs[1] == cur and nargs[0] in m.const)
                ):
                    ep['add'] = nargs[1] if nargs[0] == cur else nargs[0]
                    cur, stage = ny, 2
                    dead.add(j)
                elif stage <= 2 and nop == 'shr' and nargs[0] == cur:
                    ep['shr'] = nargs[1]
                    cur, stage = ny, 3
                    dead.add(j)
                elif stage <= 3 and nop == 'clamp' and nargs[0] == cur:
                    ep['clamp'] = (nargs[1], nargs[2])
                    cur, stage = ny, 4
                    dead.add(j)
                else:
                    break
                j += 1
            ops.append(('matmul', cur, (w_name, x_name, ep)))
            i += 1
            continue

        if op == 'sub' and i + 4 < len(code) and not any(k in dead for k in range(i + 1, i + 5)):
            y0, _, (a0, b0) = code[i]
            y1, op1, args1 = code[i + 1]
            y2, op2, args2 = code[i + 2]
            y3, op3, args3 = code[i + 3]
            y4, op4, args4 = code[i + 4]
            if (op1 == 'mul' and op2 == 'shr' and op3 == 'add' and op4 == 'clamp'
                    and uses.get(y0, 0) == 1 and uses.get(y1, 0) == 1
                    and uses.get(y2, 0) == 1 and uses.get(y3, 0) == 1
                    and (args1[0] == y0 or args1[1] == y0) and args2[0] == y1
                    and ((args3[0] == b0 and args3[1] == y2) or (args3[1] == b0 and args3[0] == y2))
                    and args4[0] == y3):
                w_id = args1[1] if args1[0] == y0 else args1[0]
                ops.append(('lerp', y4, (a0, b0, w_id, args2[1], args4[1], args4[2])))
                dead.update(range(i + 1, i + 5))
                i += 5
                continue

        ops.append((op, y, args))
        i += 1

    stages = []
    idx = 0
    while idx < len(ops):
        op, y, args = ops[idx]
        if op == 'matmul':
            x_name = args[1]
            grp = [(y, args[0], args[2])]
            idx += 1
            while idx < len(ops) and ops[idx][0] == 'matmul' and ops[idx][2][1] == x_name:
                _, ny, (nw, _, nep) = ops[idx]
                grp.append((ny, nw, nep))
                idx += 1
            stages.append(('mm_group', x_name, grp))
        elif op in EW_OPS:
            n = m.shape[y][0]
            grp = [(op, y, args)]
            idx += 1
            while idx < len(ops) and ops[idx][0] in EW_OPS and m.shape[ops[idx][1]][0] == n:
                grp.append(ops[idx])
                idx += 1
            stages.append(('ew_group', n, grp))
        else:
            stages.append((op, y, args))
            idx += 1
    return stages


def _pack_weights_and_consts(m, stages):
    """Pack constants and matmul weights (signed 4-bit, signed 8-bit, or 32-bit)."""
    cvec_off = {}
    cvec_chunks = []
    cur = 0
    for name, arr in m.const.items():
        a32 = np.ascontiguousarray(arr.reshape(-1), dtype=np.int32)
        cvec_off[name] = cur
        cvec_chunks.append(a32)
        cur += len(a32)
    cvec_buf = np.concatenate(cvec_chunks) if cvec_chunks else np.zeros(1, dtype=np.int32)

    mat_meta = {}  # w_name -> (kind, off_bytes, rows, cols, cp)
    w_chunks = []
    w_bytes = 0
    for st in stages:
        if st[0] != 'mm_group':
            continue
        x_lo, x_hi = m.range[st[1]]
        x_i8 = (-128 <= x_lo and x_hi <= 127)
        for _, w_name, _ in st[2]:
            if w_name in mat_meta:
                continue
            w = m.const[w_name]
            rows, cols = w.shape
            w_lo, w_hi = m.range[w_name]
            if x_i8 and -8 <= w_lo and w_hi <= 7:
                cp = (cols + 63) & ~63
                wp = np.zeros((rows, cp), dtype=np.uint8)
                wp[:, :cols] = (w.astype(np.int8).view(np.uint8) & 0x0F)
                wp8 = wp.reshape(rows, cp // 8, 8)
                raw = np.ascontiguousarray((wp8[:, :, 0:4] | (wp8[:, :, 4:8] << 4)).reshape(-1), dtype=np.uint8)
                pad = (-len(raw)) & 15
                if pad:
                    raw = np.pad(raw, (0, pad))
                mat_meta[w_name] = ('i4', w_bytes, rows, cols, cp)
                w_chunks.append(raw)
                w_bytes += len(raw)
            elif x_i8 and -128 <= w_lo and w_hi <= 127:
                cp = (cols + 63) & ~63
                wp = np.zeros((rows, cp), dtype=np.int8)
                wp[:, :cols] = w.astype(np.int8)
                raw = np.ascontiguousarray(wp.view(np.uint8).reshape(-1), dtype=np.uint8)
                pad = (-len(raw)) & 15
                if pad:
                    raw = np.pad(raw, (0, pad))
                mat_meta[w_name] = ('i8', w_bytes, rows, cols, cp)
                w_chunks.append(raw)
                w_bytes += len(raw)
            else:
                mat_meta[w_name] = ('i32', cvec_off[w_name], rows, cols, cols)
    w_buf = np.concatenate(w_chunks) if w_chunks else np.zeros(16, dtype=np.uint8)
    return cvec_buf, cvec_off, w_buf, mat_meta


def _emit_epilogue_expr(var, r_expr, ep, cvec_off):
    lines = []
    if ep['mul'] is not None:
        lines.append(f'{var} = (int32_t)((uint32_t){var} * (uint32_t)cvec[{cvec_off[ep["mul"]]} + {r_expr}]);')
    if ep['add'] is not None:
        lines.append(f'{var} = (int32_t)((uint32_t){var} + (uint32_t)cvec[{cvec_off[ep["add"]]} + {r_expr}]);')
    if ep['shr']:
        lines.append(f'{var} >>= {ep["shr"]};')
    if ep['clamp'] is not None:
        lo, hi = ep['clamp']
        lines.append(f'{var} = {var} < {lo} ? {lo} : ({var} > {hi} ? {hi} : {var});')
    return ' '.join(lines)


def _gen_cuda_source(m, stages, cvec_off, mat_meta, rand_offsets, rand_adv_off, sm_count):
    """Generate 1-stream cooperative megakernel + Ampere Tensor Core batched engine."""
    in_len = m.shape[m.input][0] if m.shape[m.input] else 1
    out_len = m.shape[m.output][0]

    all_vals = [m.input] + list(m.state.keys()) + list(m.rand.keys())
    for st in stages:
        if st[0] == 'mm_group':
            all_vals.extend(y for y, _, _ in st[2])
        elif st[0] == 'ew_group':
            all_vals.extend(y for _, y, _ in st[2])
        else:
            all_vals.append(st[1])

    readers = {v: set() for v in all_vals}
    for si, st in enumerate(stages):
        if st[0] == 'mm_group':
            if st[1] in readers:
                readers[st[1]].add(si)
        elif st[0] == 'ew_group':
            for _, _, eargs in st[2]:
                for a in eargs:
                    if isinstance(a, str) and a in readers:
                        readers[a].add(si)
        else:
            for a in st[2]:
                if isinstance(a, str) and a in readers:
                    readers[a].add(si)
    readers[m.output].add('__out__')
    for src in m.next.values():
        if src in readers:
            readers[src].add('__next__')

    val_off = {}
    val_len = {}
    cur = 0
    for v in all_vals:
        n = in_len if v == m.input else (m.rand[v][0] if v in m.rand else m.shape[v][0])
        val_off[v] = cur
        val_len[v] = n
        cur += (n + 3) & ~3
    buf1_size = max(16, (cur + 15) & ~15)

    mm_inputs = {st[1] for st in stages if st[0] == 'mm_group'}
    b_is_i8 = {}
    b_stride = {}
    for v in all_vals:
        lo, hi = m.range[v]
        i8 = (-128 <= lo and hi <= 127)
        b_is_i8[v] = i8
        n = val_len[v]
        if i8 and v in mm_inputs:
            b_stride[v] = (n + 63) & ~63
        elif i8:
            b_stride[v] = (n + 15) & ~15
        else:
            b_stride[v] = (n + 3) & ~3

    tot_macs = 0
    max_k_pad = 64
    max_mm_rows = 1
    for st in stages:
        if st[0] == 'mm_group':
            tot_r = sum(mat_meta[wn][2] for _, wn, _ in st[2])
            max_mm_rows = max(max_mm_rows, tot_r)
            for _, wn, _ in st[2]:
                _, _, r, c, cp = mat_meta[wn]
                tot_macs += r * c
                max_k_pad = max(max_k_pad, cp)

    single_cta = (tot_macs < 64000)
    nthr_1 = 256
    nblk_1 = 1 if single_cta else min(sm_count, max(16, (max_mm_rows + 15) // 16))
    tpr_1 = 4 if (single_cta and max_k_pad <= 128) else 16  # threads per row in 1-stream matmul
    tpr_shift = tpr_1.bit_length() - 1
    use_smem_a = (max_k_pad <= 4096)
    smem_buf1 = single_cta and (buf1_size <= 4096)
    buf1_sym = 'sbuf' if smem_buf1 else 'buf'
    sync_1 = '__syncthreads();' if single_cta else 'grid.sync();'

    def ref_1(name, idx_expr, locals_map=None):
        if locals_map and name in locals_map:
            return locals_map[name]
        if name in m.const:
            return f'cvec[{cvec_off[name]} + ({idx_expr})]'
        return f'{buf1_sym}[{val_off[name]} + ({idx_expr})]'

    def emit_ew_body(grp, idx_var, ref_fn, write_fn, locals_map):
        out = []
        for eop, ey, eargs in grp:
            rv = f'r_{ey}'
            if eop == 'add':
                expr = f'{ref_fn(eargs[0], idx_var, locals_map)} + {ref_fn(eargs[1], idx_var, locals_map)}'
            elif eop == 'sub':
                expr = f'{ref_fn(eargs[0], idx_var, locals_map)} - {ref_fn(eargs[1], idx_var, locals_map)}'
            elif eop == 'mul':
                expr = f'{ref_fn(eargs[0], idx_var, locals_map)} * {ref_fn(eargs[1], idx_var, locals_map)}'
            elif eop == 'shr':
                expr = f'{ref_fn(eargs[0], idx_var, locals_map)} >> {eargs[1]}'
            elif eop == 'clamp':
                lo, hi = eargs[1], eargs[2]
                src_e = ref_fn(eargs[0], idx_var, locals_map)
                out.append(f'int32_t _t_{ey} = {src_e}; int32_t {rv} = _t_{ey} < {lo} ? {lo} : (_t_{ey} > {hi} ? {hi} : _t_{ey});')
                locals_map[ey] = rv
                write_fn(out, ey, rv, idx_var)
                continue
            elif eop == 'lerp':
                a0, b0, w0, k0, lo, hi = eargs
                out.append(
                    f'int32_t _b_{ey} = {ref_fn(b0, idx_var, locals_map)}; '
                    f'int32_t _t_{ey} = _b_{ey} + (({ref_fn(w0, idx_var, locals_map)} * ({ref_fn(a0, idx_var, locals_map)} - _b_{ey})) >> {k0}); '
                    f'int32_t {rv} = _t_{ey} < {lo} ? {lo} : (_t_{ey} > {hi} ? {hi} : _t_{ey});'
                )
                locals_map[ey] = rv
                write_fn(out, ey, rv, idx_var)
                continue
            elif eop == 'take':
                expr = f'cvec[{cvec_off[eargs[0]]} + {ref_fn(eargs[1], idx_var, locals_map)}]'
            elif eop == 'row':
                cols = m.shape[eargs[0]][1]
                expr = f'cvec[{cvec_off[eargs[0]]} + (size_t){ref_fn(eargs[1], "0", locals_map)} * {cols} + ({idx_var})]'
            out.append(f'int32_t {rv} = {expr};')
            locals_map[ey] = rv
            write_fn(out, ey, rv, idx_var)
        return out

    # ---- Build 1-stream cooperative kernel ----
    s1 = []
    if in_len == 1:
        s1.append(f'if (gtid == 0) {buf1_sym}[{val_off[m.input]}] = inputs[t_idx];')
    else:
        s1.append(f'for (int e = gtid; e < {in_len}; e += gstr) {buf1_sym}[{val_off[m.input]} + e] = inputs[(size_t)t_idx * {in_len} + e];')
    if m.rand:
        s1.append('uint32_t _rs0 = rng_local;')
        for rn, (rn_n, rn_b) in m.rand.items():
            roff = rand_offsets[rn]
            s1.append(f'for (int e = gtid; e < {rn_n}; e += gstr) {{')
            s1.append(f'  const uint32_t *mp = rmasks + {roff} + e * {rn_b}; uint32_t rv = 0;')
            s1.append(f'  for (int k = 0; k < {rn_b}; k++) rv |= ((__popc(_rs0 & mp[k]) & 1u) << k);')
            s1.append(f'  {buf1_sym}[{val_off[rn]} + e] = (int32_t)rv; }}')
        s1.append(f'{{ uint32_t nxt = 0; const uint32_t *mp = rmasks + {rand_adv_off};')
        s1.append('  for (int k = 0; k < 32; k++) nxt |= ((__popc(_rs0 & mp[k]) & 1u) << k); rng_local = nxt; }')
    s1.append(sync_1)

    fused_ew = set()
    for si in range(len(stages) - 1):
        if stages[si][0] == 'ew_group' and stages[si + 1][0] == 'mm_group':
            ew_n, ew_grp = stages[si][1], stages[si][2]
            mm_x, mm_grp = stages[si + 1][1], stages[si + 1][2]
            mm_kinds = {mat_meta[wn][0] for _, wn, _ in mm_grp}
            ew_outs = {ey for _, ey, _ in ew_grp}
            if use_smem_a and all(k in ('i4', 'i8') for k in mm_kinds) and ew_n == m.shape[mm_x][0] and mm_x in ew_outs:
                fused_ew.add(si)

    for si, st in enumerate(stages):
        if si in fused_ew:
            continue
        kind = st[0]
        if kind == 'mm_group':
            x_name, grp = st[1], st[2]
            x_cols = m.shape[x_name][0]
            kinds = {mat_meta[wn][0] for _, wn, _ in grp}
            cp_grp = max(mat_meta[wn][4] for _, wn, _ in grp)
            all_i8_in = all(k in ('i4', 'i8') for k in kinds)
            pre_ew = stages[si - 1][2] if (si - 1) in fused_ew else None
            if all_i8_in and use_smem_a:
                s1.append(f'{{ // mm_group {si}: x={x_name} ({x_cols}), {len(grp)} mats')
                s1.append(f'  for (int j = tid; j < {cp_grp}; j += {nthr_1}) {{')
                if pre_ew:
                    s1.append(f'    if (j < {x_cols}) {{')
                    lmap = {}
                    def _w_inline(out_l, ey, rv, iv):
                        if any(r not in (si - 1, si) for r in readers.get(ey, ())):
                            out_l.append(f'if (blockIdx.x == 0) {buf1_sym}[{val_off[ey]} + {iv}] = {rv};')
                    for el in emit_ew_body(pre_ew, 'j', ref_1, _w_inline, lmap):
                        s1.append('      ' + el)
                    s1.append(f'      smem_a[j] = (int8_t){lmap[x_name]};')
                    s1.append('    } else { smem_a[j] = 0; }')
                else:
                    s1.append(f'    smem_a[j] = (j < {x_cols}) ? (int8_t){ref_1(x_name, "j")} : 0;')
                s1.append('  }')
                s1.append('  __syncthreads();')
                s1.append('  const int32_t *sa32 = (const int32_t *)smem_a;')
                tot_rows = sum(mat_meta[wn][2] for _, wn, _ in grp)
                mask_expr = '(0xfu << (tid & 28))' if tpr_1 == 4 else '((tid & 16) ? 0xffff0000u : 0x0000ffffu)'
                s1.append(f'  const int grp_id = gtid >> {tpr_shift}, grp_str = gstr >> {tpr_shift}, lane = tid & {tpr_1 - 1};')
                s1.append(f'  const uint32_t gmask = {mask_expr};')
                s1.append(f'  for (int gr = grp_id; gr < {tot_rows}; gr += grp_str) {{')
                r_acc = 0
                for gi, (y_name, w_name, ep) in enumerate(grp):
                    mk, woff, rows, cols, cp = mat_meta[w_name]
                    cond = 'if' if gi == 0 else 'else if'
                    s1.append(f'    {cond} (gr < {r_acc + rows}) {{')
                    s1.append(f'      int r = gr - {r_acc}; int32_t acc = 0;')
                    if mk == 'i4':
                        n_u4 = cp // 32
                        s1.append(f'      const uint4 *wp = (const uint4 *)(wbuf + {woff} + (size_t)r * {cp // 2});')
                        if n_u4 <= tpr_1:
                            s1.append(f'      if (lane < {n_u4}) {{')
                            s1.append('        uint4 p = wp[lane]; int j8 = lane * 8;')
                            s1.append('        acc = __dp4a((int32_t)sext4x4(p.x & 0x0f0f0f0fu), sa32[j8 + 0], acc);')
                            s1.append('        acc = __dp4a((int32_t)sext4x4((p.x >> 4) & 0x0f0f0f0fu), sa32[j8 + 1], acc);')
                            s1.append('        acc = __dp4a((int32_t)sext4x4(p.y & 0x0f0f0f0fu), sa32[j8 + 2], acc);')
                            s1.append('        acc = __dp4a((int32_t)sext4x4((p.y >> 4) & 0x0f0f0f0fu), sa32[j8 + 3], acc);')
                            s1.append('        acc = __dp4a((int32_t)sext4x4(p.z & 0x0f0f0f0fu), sa32[j8 + 4], acc);')
                            s1.append('        acc = __dp4a((int32_t)sext4x4((p.z >> 4) & 0x0f0f0f0fu), sa32[j8 + 5], acc);')
                            s1.append('        acc = __dp4a((int32_t)sext4x4(p.w & 0x0f0f0f0fu), sa32[j8 + 6], acc);')
                            s1.append('        acc = __dp4a((int32_t)sext4x4((p.w >> 4) & 0x0f0f0f0fu), sa32[j8 + 7], acc);')
                            s1.append('      }')
                        else:
                            s1.append(f'      for (int c4 = lane; c4 < {n_u4}; c4 += {tpr_1}) {{')
                            s1.append('        uint4 p = wp[c4]; int j8 = c4 * 8;')
                            s1.append('        acc = __dp4a((int32_t)sext4x4(p.x & 0x0f0f0f0fu), sa32[j8 + 0], acc);')
                            s1.append('        acc = __dp4a((int32_t)sext4x4((p.x >> 4) & 0x0f0f0f0fu), sa32[j8 + 1], acc);')
                            s1.append('        acc = __dp4a((int32_t)sext4x4(p.y & 0x0f0f0f0fu), sa32[j8 + 2], acc);')
                            s1.append('        acc = __dp4a((int32_t)sext4x4((p.y >> 4) & 0x0f0f0f0fu), sa32[j8 + 3], acc);')
                            s1.append('        acc = __dp4a((int32_t)sext4x4(p.z & 0x0f0f0f0fu), sa32[j8 + 4], acc);')
                            s1.append('        acc = __dp4a((int32_t)sext4x4((p.z >> 4) & 0x0f0f0f0fu), sa32[j8 + 5], acc);')
                            s1.append('        acc = __dp4a((int32_t)sext4x4(p.w & 0x0f0f0f0fu), sa32[j8 + 6], acc);')
                            s1.append('        acc = __dp4a((int32_t)sext4x4((p.w >> 4) & 0x0f0f0f0fu), sa32[j8 + 7], acc);')
                            s1.append('      }')
                    else:
                        n_i4 = cp // 16
                        s1.append(f'      const int4 *wp = (const int4 *)(wbuf + {woff} + (size_t)r * {cp});')
                        s1.append(f'      for (int c4 = lane; c4 < {n_i4}; c4 += {tpr_1}) {{')
                        s1.append('        int4 p = wp[c4]; int j4 = c4 * 4;')
                        s1.append('        acc = __dp4a(p.x, sa32[j4 + 0], acc);')
                        s1.append('        acc = __dp4a(p.y, sa32[j4 + 1], acc);')
                        s1.append('        acc = __dp4a(p.z, sa32[j4 + 2], acc);')
                        s1.append('        acc = __dp4a(p.w, sa32[j4 + 3], acc);')
                        s1.append('      }')
                    sh_ops = ' '.join(f'acc += __shfl_xor_sync(gmask, acc, {o});' for o in ([2, 1] if tpr_1 == 4 else [8, 4, 2, 1]))
                    s1.append(f'      {sh_ops}')
                    s1.append('      if (lane == 0) {')
                    ep_code = _emit_epilogue_expr('acc', 'r', ep, cvec_off)
                    if ep_code:
                        s1.append(f'        {ep_code}')
                    s1.append(f'        {buf1_sym}[{val_off[y_name]} + r] = acc;')
                    s1.append('      }')
                    s1.append('    }')
                    r_acc += rows
                s1.append('  }')
                s1.append('}')
            else:
                tot_rows = sum(mat_meta[wn][2] for _, wn, _ in grp)
                s1.append('{ const int grp_id = gtid >> 3, grp_str = gstr >> 3, lane = tid & 7;')
                s1.append('  const uint32_t gmask = 0xffu << (tid & 24);')
                s1.append(f'  for (int gr = grp_id; gr < {tot_rows}; gr += grp_str) {{')
                r_acc = 0
                for gi, (y_name, w_name, ep) in enumerate(grp):
                    _, _, rows, cols, _ = mat_meta[w_name]
                    cond = 'if' if gi == 0 else 'else if'
                    s1.append(f'    {cond} (gr < {r_acc + rows}) {{')
                    s1.append(f'      int r = gr - {r_acc}; uint32_t uacc = 0;')
                    s1.append(f'      const int32_t *wr = cvec + {cvec_off[w_name]} + (size_t)r * {cols};')
                    s1.append(f'      for (int j = lane; j < {cols}; j += 8) uacc += (uint32_t)wr[j] * (uint32_t){ref_1(x_name, "j")};')
                    s1.append('      int32_t acc = (int32_t)uacc;')
                    s1.append('      acc += __shfl_xor_sync(gmask, acc, 4); acc += __shfl_xor_sync(gmask, acc, 2); acc += __shfl_xor_sync(gmask, acc, 1);')
                    s1.append('      if (lane == 0) {')
                    ep_code = _emit_epilogue_expr('acc', 'r', ep, cvec_off)
                    if ep_code:
                        s1.append(f'        {ep_code}')
                    s1.append(f'        {buf1_sym}[{val_off[y_name]} + r] = acc;')
                    s1.append('      }')
                    s1.append('    }')
                    r_acc += rows
                s1.append('  } }')
            s1.append(sync_1)

        elif kind == 'ew_group':
            n, grp = st[1], st[2]
            s1.append(f'for (int e = gtid; e < {n}; e += gstr) {{')
            lmap = {}
            def _w_ew(out_l, ey, rv, iv):
                if any(r != si for r in readers.get(ey, ())):
                    out_l.append(f'{buf1_sym}[{val_off[ey]} + {iv}] = {rv};')
            for el in emit_ew_body(grp, 'e', ref_1, _w_ew, lmap):
                s1.append('  ' + el)
            s1.append('}')
            s1.append(sync_1)

        elif kind == 'argmax':
            y_name, (a_name,) = st[1], st[2]
            an = m.shape[a_name][0]
            s1.append('if (blockIdx.x == 0) {')
            s1.append(f'  int32_t bv = -2147483648; int bi = {an};')
            s1.append(f'  for (int e = tid; e < {an}; e += {nthr_1}) {{')
            s1.append(f'    int32_t v = {ref_1(a_name, "e")};')
            s1.append('    if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }')
            s1.append('  }')
            s1.append('  for (int off = 16; off > 0; off >>= 1) {')
            s1.append('    int32_t ov = __shfl_xor_sync(0xffffffffu, bv, off);')
            s1.append('    int oi = __shfl_xor_sync(0xffffffffu, bi, off);')
            s1.append('    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }')
            s1.append('  }')
            s1.append('  if ((tid & 31) == 0) { smem_red[tid >> 5] = bv; smem_idx[tid >> 5] = bi; }')
            s1.append('  __syncthreads();')
            s1.append('  if (tid == 0) {')
            s1.append('    bv = smem_red[0]; bi = smem_idx[0];')
            s1.append(f'    for (int w = 1; w < {nthr_1 // 32}; w++) {{')
            s1.append('      int32_t ov = smem_red[w]; int oi = smem_idx[w];')
            s1.append('      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }')
            s1.append('    }')
            s1.append(f'    {buf1_sym}[{val_off[y_name]}] = bi;')
            s1.append('  }')
            s1.append('}')
            if si < len(stages) - 1 or m.next:
                s1.append(sync_1)

    state_set = set(m.state.keys())
    next_items = list(m.next.items())
    cyclic = any(src in state_set and src != h for h, src in next_items)
    tot_state = sum(val_len[h] for h in m.state)
    max_state = max([val_len[h] for h in m.state] + [1])
    if out_len == 1:
        s1.append(f'if (gtid == 0) first[t_idx] = {buf1_sym}[{val_off[m.output]}];')
    else:
        s1.append(f'for (int e = gtid; e < {out_len}; e += gstr) first[(size_t)t_idx * {out_len} + e] = {buf1_sym}[{val_off[m.output]} + e];')
    if m.output in state_set and next_items:
        s1.append(sync_1)
    if next_items:
        if not cyclic:
            for h, src in next_items:
                n = val_len[h]
                if val_off[h] != val_off[src]:
                    s1.append(f'for (int e = gtid; e < {n}; e += gstr) {buf1_sym}[{val_off[h]} + e] = {ref_1(src, "e")};')
        else:
            off_tmp = buf1_size
            for h, src in next_items:
                n = val_len[h]
                s1.append(f'for (int e = gtid; e < {n}; e += gstr) buf[{off_tmp} + e] = {ref_1(src, "e")};')
                off_tmp += n
            s1.append(sync_1)
            off_tmp = buf1_size
            for h, src in next_items:
                n = val_len[h]
                s1.append(f'for (int e = gtid; e < {n}; e += gstr) {buf1_sym}[{val_off[h]} + e] = buf[{off_tmp} + e];')
                off_tmp += n
        s1.append(sync_1)

    # ---- Batched Engine: paired adaptive Ampere INT8 Tensor Core GEMMs + 2D ew kernels ----
    b_val_idx = {v: idx for idx, v in enumerate(all_vals)}
    b_ptr_fields = '\n'.join(
        f'    {"int8_t" if b_is_i8[v] else "int32_t"} *v{idx};' for idx, v in enumerate(all_vals)
    )

    def ref_b(name, idx_expr, locals_map=None, s_expr='s'):
        if locals_map and name in locals_map:
            return locals_map[name]
        if name in m.const:
            return f'cvec[{cvec_off[name]} + ({idx_expr})]'
        vi = b_val_idx[name]
        return f'(int32_t)P.v{vi}[(size_t)({s_expr}) * {b_stride[name]} + ({idx_expr})]'

    bk = []
    b_calls = []

    in_vi = b_val_idx[m.input]
    in_cast = '(int8_t)' if b_is_i8[m.input] else ''
    bk.append(f'''
__global__ void k_b_in(BPtrs P, const int32_t *in_t, int B) {{
    int s = blockIdx.y; int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= B || e >= {in_len}) return;
    P.v{in_vi}[(size_t)s * {b_stride[m.input]} + e] = {in_cast}in_t[e];
}}''')
    b_calls.append(f'k_b_in<<<dim3(({in_len} + 127) / 128, B), {min(128, max(32, (in_len + 31) & ~31))}, 0, stream>>>(P, in_t, B);')

    if m.rand:
        lines = ['__global__ void k_b_rand(BPtrs P, uint32_t *rng, int B) {',
                 '    int s = blockIdx.x * blockDim.x + threadIdx.x; if (s >= B) return;',
                 '    uint32_t rs = rng[s];']
        for rn, (rn_n, rn_b) in m.rand.items():
            sh = 32 - rn_b
            vi = b_val_idx[rn]
            rcast = '(int8_t)' if b_is_i8[rn] else ''
            lines.append(
                f'    for (int e = 0; e < {rn_n}; e++) {{ rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; '
                f'P.v{vi}[(size_t)s * {b_stride[rn]} + e] = {rcast}(int32_t)(rs >> {sh}); }}'
            )
        lines.append('    rng[s] = rs;\n}')
        bk.append('\n'.join(lines))
        b_calls.append('k_b_rand<<<(B + 255) / 256, 256, 0, stream>>>(P, rng, B);')

    # Parameterized Ampere INT8 Tensor Core GEMMs:
    # 1) Large tile: BM=128, BN=64, BK=64 (8 warps, 256 thr), supports single OR paired matmuls (same A!)
    # 2) Small-N tile: BM=64, BN=32, BK=64 (4 warps, 128 thr) for R <= 256 so all 82 SMs stay busy!
    bk.append(r'''
struct EpDesc {
    const uint8_t *w;
    void *c;
    int R, c_stride, mul_off, add_off, shr_k, do_clamp;
    int32_t c_lo, c_hi;
    int tiles_n;
};

template <bool IS_I4, bool OUT_I8, int NMAT>
__global__ void k_tc_128x64(
    const int8_t *__restrict__ A, const int32_t *__restrict__ cvec,
    int B, int cp, EpDesc d0, EpDesc d1
) {
    int bx = blockIdx.x;
    EpDesc d = (NMAT == 2 && bx >= d0.tiles_n) ? d1 : d0;
    if (NMAT == 2 && bx >= d0.tiles_n) bx -= d0.tiles_n;

    __shared__ __align__(16) int8_t sA[128][80];
    __shared__ __align__(16) int8_t sB[64][80];

    int bm = blockIdx.y * 128, bn = bx * 64;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    int gid = lane >> 2, tig = lane & 3;

    int32_t acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0;

    int am0 = tid >> 2, ak = (tid & 3) * 16;
    int bn_l = tid >> 2, bk = (tid & 3) * 16;
    int gm0 = bm + am0, gm1 = gm0 + 64, gn = bn + bn_l;

    for (int k0 = 0; k0 < cp; k0 += 64) {
        if (gm0 < B) *(int4 *)&sA[am0][ak] = *(const int4 *)(A + (size_t)gm0 * cp + k0 + ak);
        else *(int4 *)&sA[am0][ak] = make_int4(0, 0, 0, 0);
        if (gm1 < B) *(int4 *)&sA[am0 + 64][ak] = *(const int4 *)(A + (size_t)gm1 * cp + k0 + ak);
        else *(int4 *)&sA[am0 + 64][ak] = make_int4(0, 0, 0, 0);

        if (gn < d.R) {
            if constexpr (IS_I4) {
                const uint2 pw = *(const uint2 *)(d.w + (size_t)gn * (cp >> 1) + ((k0 + bk) >> 1));
                *(uint32_t *)&sB[bn_l][bk + 0]  = sext4x4(pw.x & 0x0f0f0f0fu);
                *(uint32_t *)&sB[bn_l][bk + 4]  = sext4x4((pw.x >> 4) & 0x0f0f0f0fu);
                *(uint32_t *)&sB[bn_l][bk + 8]  = sext4x4(pw.y & 0x0f0f0f0fu);
                *(uint32_t *)&sB[bn_l][bk + 12] = sext4x4((pw.y >> 4) & 0x0f0f0f0fu);
            } else {
                *(int4 *)&sB[bn_l][bk] = *(const int4 *)(d.w + (size_t)gn * cp + k0 + bk);
            }
        } else {
            *(int4 *)&sB[bn_l][bk] = make_int4(0, 0, 0, 0);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 32) {
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                int rm = wm + i * 16;
                a_reg[i][0] = *(const uint32_t *)&sA[rm + gid][ks + tig * 4];
                a_reg[i][1] = *(const uint32_t *)&sA[rm + gid + 8][ks + tig * 4];
                a_reg[i][2] = *(const uint32_t *)&sA[rm + gid][ks + tig * 4 + 16];
                a_reg[i][3] = *(const uint32_t *)&sA[rm + gid + 8][ks + tig * 4 + 16];
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int rn = wn + j * 8;
                uint32_t b0 = *(const uint32_t *)&sB[rn + gid][ks + tig * 4];
                uint32_t b1 = *(const uint32_t *)&sB[rn + gid][ks + tig * 4 + 16];
                #pragma unroll
                for (int i = 0; i < 2; i++) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+r"(acc[i][j][0]), "+r"(acc[i][j][1]), "+r"(acc[i][j][2]), "+r"(acc[i][j][3])
                        : "r"(a_reg[i][0]), "r"(a_reg[i][1]), "r"(a_reg[i][2]), "r"(a_reg[i][3]), "r"(b0), "r"(b1)
                    );
                }
            }
        }
        __syncthreads();
    }

    auto ep = [&](int32_t v, int c) -> int32_t {
        if (d.mul_off >= 0) v = (int32_t)((uint32_t)v * (uint32_t)cvec[d.mul_off + c]);
        if (d.add_off >= 0) v = (int32_t)((uint32_t)v + (uint32_t)cvec[d.add_off + c]);
        if (d.shr_k > 0) v >>= d.shr_k;
        if (d.do_clamp) v = v < d.c_lo ? d.c_lo : (v > d.c_hi ? d.c_hi : v);
        return v;
    };

    #pragma unroll
    for (int i = 0; i < 2; i++) {
        int r0 = bm + wm + i * 16 + gid, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int c0 = bn + wn + j * 8 + tig * 2;
            if (r0 < B) {
                if (c0 < d.R) {
                    int32_t v = ep(acc[i][j][0], c0);
                    if constexpr (OUT_I8) ((int8_t *)d.c)[(size_t)r0 * d.c_stride + c0] = (int8_t)v;
                    else ((int32_t *)d.c)[(size_t)r0 * d.c_stride + c0] = v;
                }
                if (c0 + 1 < d.R) {
                    int32_t v = ep(acc[i][j][1], c0 + 1);
                    if constexpr (OUT_I8) ((int8_t *)d.c)[(size_t)r0 * d.c_stride + c0 + 1] = (int8_t)v;
                    else ((int32_t *)d.c)[(size_t)r0 * d.c_stride + c0 + 1] = v;
                }
            }
            if (r1 < B) {
                if (c0 < d.R) {
                    int32_t v = ep(acc[i][j][2], c0);
                    if constexpr (OUT_I8) ((int8_t *)d.c)[(size_t)r1 * d.c_stride + c0] = (int8_t)v;
                    else ((int32_t *)d.c)[(size_t)r1 * d.c_stride + c0] = v;
                }
                if (c0 + 1 < d.R) {
                    int32_t v = ep(acc[i][j][3], c0 + 1);
                    if constexpr (OUT_I8) ((int8_t *)d.c)[(size_t)r1 * d.c_stride + c0 + 1] = (int8_t)v;
                    else ((int32_t *)d.c)[(size_t)r1 * d.c_stride + c0 + 1] = v;
                }
            }
        }
    }
}

template <bool IS_I4, bool OUT_I8, int NMAT>
__global__ void k_tc_64x32(
    const int8_t *__restrict__ A, const int32_t *__restrict__ cvec,
    int B, int cp, EpDesc d0, EpDesc d1
) {
    int bx = blockIdx.x;
    EpDesc d = (NMAT == 2 && bx >= d0.tiles_n) ? d1 : d0;
    if (NMAT == 2 && bx >= d0.tiles_n) bx -= d0.tiles_n;

    __shared__ __align__(16) int8_t sA[64][80];
    __shared__ __align__(16) int8_t sB[32][80];

    int bm = blockIdx.y * 64, bn = bx * 32;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // 4 warps (128 threads): 2x2 warps -> each warp computes 32x16 via 2x2 m16n8k32
    int wm = (warp >> 1) * 32, wn = (warp & 1) * 16;
    int gid = lane >> 2, tig = lane & 3;

    int32_t acc[2][2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 2; j++)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0;

    int am0 = tid >> 2, ak = (tid & 3) * 16;  // 0..31, +32
    int bn_l = tid >> 2, bk = (tid & 3) * 16; // 0..31
    int gm0 = bm + am0, gm1 = gm0 + 32, gn = bn + bn_l;

    for (int k0 = 0; k0 < cp; k0 += 64) {
        if (gm0 < B) *(int4 *)&sA[am0][ak] = *(const int4 *)(A + (size_t)gm0 * cp + k0 + ak);
        else *(int4 *)&sA[am0][ak] = make_int4(0, 0, 0, 0);
        if (gm1 < B) *(int4 *)&sA[am0 + 32][ak] = *(const int4 *)(A + (size_t)gm1 * cp + k0 + ak);
        else *(int4 *)&sA[am0 + 32][ak] = make_int4(0, 0, 0, 0);

        if (gn < d.R) {
            if constexpr (IS_I4) {
                const uint2 pw = *(const uint2 *)(d.w + (size_t)gn * (cp >> 1) + ((k0 + bk) >> 1));
                *(uint32_t *)&sB[bn_l][bk + 0]  = sext4x4(pw.x & 0x0f0f0f0fu);
                *(uint32_t *)&sB[bn_l][bk + 4]  = sext4x4((pw.x >> 4) & 0x0f0f0f0fu);
                *(uint32_t *)&sB[bn_l][bk + 8]  = sext4x4(pw.y & 0x0f0f0f0fu);
                *(uint32_t *)&sB[bn_l][bk + 12] = sext4x4((pw.y >> 4) & 0x0f0f0f0fu);
            } else {
                *(int4 *)&sB[bn_l][bk] = *(const int4 *)(d.w + (size_t)gn * cp + k0 + bk);
            }
        } else {
            *(int4 *)&sB[bn_l][bk] = make_int4(0, 0, 0, 0);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 32) {
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                int rm = wm + i * 16;
                a_reg[i][0] = *(const uint32_t *)&sA[rm + gid][ks + tig * 4];
                a_reg[i][1] = *(const uint32_t *)&sA[rm + gid + 8][ks + tig * 4];
                a_reg[i][2] = *(const uint32_t *)&sA[rm + gid][ks + tig * 4 + 16];
                a_reg[i][3] = *(const uint32_t *)&sA[rm + gid + 8][ks + tig * 4 + 16];
            }
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                int rn = wn + j * 8;
                uint32_t b0 = *(const uint32_t *)&sB[rn + gid][ks + tig * 4];
                uint32_t b1 = *(const uint32_t *)&sB[rn + gid][ks + tig * 4 + 16];
                #pragma unroll
                for (int i = 0; i < 2; i++) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+r"(acc[i][j][0]), "+r"(acc[i][j][1]), "+r"(acc[i][j][2]), "+r"(acc[i][j][3])
                        : "r"(a_reg[i][0]), "r"(a_reg[i][1]), "r"(a_reg[i][2]), "r"(a_reg[i][3]), "r"(b0), "r"(b1)
                    );
                }
            }
        }
        __syncthreads();
    }

    auto ep = [&](int32_t v, int c) -> int32_t {
        if (d.mul_off >= 0) v = (int32_t)((uint32_t)v * (uint32_t)cvec[d.mul_off + c]);
        if (d.add_off >= 0) v = (int32_t)((uint32_t)v + (uint32_t)cvec[d.add_off + c]);
        if (d.shr_k > 0) v >>= d.shr_k;
        if (d.do_clamp) v = v < d.c_lo ? d.c_lo : (v > d.c_hi ? d.c_hi : v);
        return v;
    };

    #pragma unroll
    for (int i = 0; i < 2; i++) {
        int r0 = bm + wm + i * 16 + gid, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            int c0 = bn + wn + j * 8 + tig * 2;
            if (r0 < B) {
                if (c0 < d.R) {
                    int32_t v = ep(acc[i][j][0], c0);
                    if constexpr (OUT_I8) ((int8_t *)d.c)[(size_t)r0 * d.c_stride + c0] = (int8_t)v;
                    else ((int32_t *)d.c)[(size_t)r0 * d.c_stride + c0] = v;
                }
                if (c0 + 1 < d.R) {
                    int32_t v = ep(acc[i][j][1], c0 + 1);
                    if constexpr (OUT_I8) ((int8_t *)d.c)[(size_t)r0 * d.c_stride + c0 + 1] = (int8_t)v;
                    else ((int32_t *)d.c)[(size_t)r0 * d.c_stride + c0 + 1] = v;
                }
            }
            if (r1 < B) {
                if (c0 < d.R) {
                    int32_t v = ep(acc[i][j][2], c0);
                    if constexpr (OUT_I8) ((int8_t *)d.c)[(size_t)r1 * d.c_stride + c0] = (int8_t)v;
                    else ((int32_t *)d.c)[(size_t)r1 * d.c_stride + c0] = v;
                }
                if (c0 + 1 < d.R) {
                    int32_t v = ep(acc[i][j][3], c0 + 1);
                    if constexpr (OUT_I8) ((int8_t *)d.c)[(size_t)r1 * d.c_stride + c0 + 1] = (int8_t)v;
                    else ((int32_t *)d.c)[(size_t)r1 * d.c_stride + c0 + 1] = v;
                }
            }
        }
    }
}

template <bool X_I8, bool OUT_I8>
__global__ void k_gemm_i32(
    const void *__restrict__ A_raw, int a_stride,
    const int32_t *__restrict__ W,
    void *__restrict__ C_raw, int c_stride,
    const int32_t *__restrict__ cvec,
    int B, int R, int K,
    int mul_off, int add_off, int shr_k, int do_clamp, int32_t c_lo, int32_t c_hi
) {
    int gn = blockIdx.x * blockDim.x + threadIdx.x;
    int gm = blockIdx.y * blockDim.y + threadIdx.y;
    if (gm >= B || gn >= R) return;
    const int32_t *wr = W + (size_t)gn * K;
    uint32_t u = 0;
    for (int k = 0; k < K; k++) {
        int32_t xv = X_I8 ? (int32_t)((const int8_t *)A_raw)[(size_t)gm * a_stride + k]
                          : ((const int32_t *)A_raw)[(size_t)gm * a_stride + k];
        u += (uint32_t)wr[k] * (uint32_t)xv;
    }
    int32_t v = (int32_t)u;
    if (mul_off >= 0) v = (int32_t)((uint32_t)v * (uint32_t)cvec[mul_off + gn]);
    if (add_off >= 0) v = (int32_t)((uint32_t)v + (uint32_t)cvec[add_off + gn]);
    if (shr_k > 0) v >>= shr_k;
    if (do_clamp) v = v < c_lo ? c_lo : (v > c_hi ? c_hi : v);
    if constexpr (OUT_I8) ((int8_t *)C_raw)[(size_t)gm * c_stride + gn] = (int8_t)v;
    else ((int32_t *)C_raw)[(size_t)gm * c_stride + gn] = v;
}
''')

    def _ep_desc_expr(y_name, w_name, ep, tile_n):
        _, woff, rows, _, _ = mat_meta[w_name]
        yvi = b_val_idx[y_name]
        mo = cvec_off[ep['mul']] if ep['mul'] is not None else -1
        ao = cvec_off[ep['add']] if ep['add'] is not None else -1
        sh = ep['shr']
        dc = 1 if ep['clamp'] is not None else 0
        clo, chi = ep['clamp'] if dc else (0, 0)
        tn = (rows + tile_n - 1) // tile_n
        return f'EpDesc{{wbuf + {woff}, P.v{yvi}, {rows}, {b_stride[y_name]}, {mo}, {ao}, {sh}, {dc}, {clo}, {chi}, {tn}}}', tn

    for si, st in enumerate(stages):
        kind = st[0]
        if kind == 'mm_group':
            x_name, grp = st[1], st[2]
            xvi = b_val_idx[x_name]
            gi = 0
            while gi < len(grp):
                y0, w0, ep0 = grp[gi]
                mk0, _, r0, c0, cp0 = mat_meta[w0]
                oi8_0 = b_is_i8[y0]
                if mk0 in ('i4', 'i8'):
                    # Pair with next matmul if identical (mk, cp, oi8)!
                    can_pair = (gi + 1 < len(grp) and mat_meta[grp[gi + 1][1]][0] == mk0
                                and mat_meta[grp[gi + 1][1]][4] == cp0 and b_is_i8[grp[gi + 1][0]] == oi8_0)
                    is4 = 'true' if mk0 == 'i4' else 'false'
                    oi8s = 'true' if oi8_0 else 'false'
                    if can_pair:
                        y1, w1, ep1 = grp[gi + 1]
                        r1 = mat_meta[w1][2]
                        small = (max(r0, r1) <= 256)
                        tn = 32 if small else 64
                        d0_s, t0 = _ep_desc_expr(y0, w0, ep0, tn)
                        d1_s, t1 = _ep_desc_expr(y1, w1, ep1, tn)
                        if small:
                            b_calls.append(
                                f'k_tc_64x32<{is4}, {oi8s}, 2><<<dim3({t0 + t1}, (B + 63) / 64), 128, 0, stream>>>('
                                f'P.v{xvi}, cvec, B, {cp0}, {d0_s}, {d1_s});'
                            )
                        else:
                            b_calls.append(
                                f'k_tc_128x64<{is4}, {oi8s}, 2><<<dim3({t0 + t1}, (B + 127) / 128), 256, 0, stream>>>('
                                f'P.v{xvi}, cvec, B, {cp0}, {d0_s}, {d1_s});'
                            )
                        gi += 2
                    else:
                        small = (r0 <= 256)
                        tn = 32 if small else 64
                        d0_s, t0 = _ep_desc_expr(y0, w0, ep0, tn)
                        if small:
                            b_calls.append(
                                f'k_tc_64x32<{is4}, {oi8s}, 1><<<dim3({t0}, (B + 63) / 64), 128, 0, stream>>>('
                                f'P.v{xvi}, cvec, B, {cp0}, {d0_s}, {d0_s});'
                            )
                        else:
                            b_calls.append(
                                f'k_tc_128x64<{is4}, {oi8s}, 1><<<dim3({t0}, (B + 127) / 128), 256, 0, stream>>>('
                                f'P.v{xvi}, cvec, B, {cp0}, {d0_s}, {d0_s});'
                            )
                        gi += 1
                else:
                    mo = cvec_off[ep0['mul']] if ep0['mul'] is not None else -1
                    ao = cvec_off[ep0['add']] if ep0['add'] is not None else -1
                    sh = ep0['shr']
                    dc = 1 if ep0['clamp'] is not None else 0
                    clo, chi = ep0['clamp'] if dc else (0, 0)
                    xi8 = 'true' if b_is_i8[x_name] else 'false'
                    oi8s = 'true' if oi8_0 else 'false'
                    b_calls.append(
                        f'k_gemm_i32<{xi8}, {oi8s}><<<dim3(({r0}+15)/16, (B+15)/16), dim3(16, 16), 0, stream>>>('
                        f'P.v{xvi}, {b_stride[x_name]}, cvec + {cvec_off[w0]}, P.v{b_val_idx[y0]}, {b_stride[y0]}, cvec, B, {r0}, {c0}, {mo}, {ao}, {sh}, {dc}, {clo}, {chi});'
                    )
                    gi += 1

        elif kind == 'ew_group':
            n, grp = st[1], st[2]
            thr = min(256, max(32, (n + 31) & ~31))
            lines = [f'''
__global__ void k_b_ew_{si}(BPtrs P, const int32_t *cvec, int B) {{
    int s = blockIdx.y; int e = blockIdx.x * {thr} + threadIdx.x;
    if (s >= B || e >= {n}) return;''']
            lmap = {}
            def _w_b(out_l, ey, rv, iv):
                if any(r != si for r in readers.get(ey, ())):
                    vi = b_val_idx[ey]
                    cast = '(int8_t)' if b_is_i8[ey] else ''
                    out_l.append(f'P.v{vi}[(size_t)s * {b_stride[ey]} + {iv}] = {cast}{rv};')
            for el in emit_ew_body(grp, 'e', ref_b, _w_b, lmap):
                lines.append('    ' + el)
            lines.append('}')
            bk.append('\n'.join(lines))
            b_calls.append(f'k_b_ew_{si}<<<dim3(({n} + {thr - 1}) / {thr}, B), {thr}, 0, stream>>>(P, cvec, B);')

        elif kind == 'argmax':
            y_name, (a_name,) = st[1], st[2]
            an = m.shape[a_name][0]
            avi, yvi = b_val_idx[a_name], b_val_idx[y_name]
            ycast = '(int8_t)' if b_is_i8[y_name] else ''
            bk.append(f'''
__global__ void k_b_argmax_{si}(BPtrs P, int B) {{
    int s = blockIdx.x; if (s >= B) return;
    int tid = threadIdx.x;
    const {"int8_t" if b_is_i8[a_name] else "int32_t"} *a = P.v{avi} + (size_t)s * {b_stride[a_name]};
    int32_t bv = -2147483648; int bi = {an};
    for (int e = tid; e < {an}; e += 128) {{
        int32_t v = (int32_t)a[e];
        if (v > bv || (v == bv && e < bi)) {{ bv = v; bi = e; }}
    }}
    for (int off = 16; off > 0; off >>= 1) {{
        int32_t ov = __shfl_xor_sync(0xffffffffu, bv, off);
        int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }}
    }}
    __shared__ int32_t sv[4]; __shared__ int si[4];
    if ((tid & 31) == 0) {{ sv[tid >> 5] = bv; si[tid >> 5] = bi; }}
    __syncthreads();
    if (tid == 0) {{
        bv = sv[0]; bi = si[0];
        for (int w = 1; w < 4; w++) if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {{ bv = sv[w]; bi = si[w]; }}
        P.v{yvi}[(size_t)s * {b_stride[y_name]}] = {ycast}bi;
    }}
}}''')
            b_calls.append(f'k_b_argmax_{si}<<<B, 128, 0, stream>>>(P, B);')

    out_vi = b_val_idx[m.output]
    if m.output in state_set and next_items:
        bk.append(f'''
__global__ void k_b_out(BPtrs P, int32_t *first_out) {{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (first_out && e < {out_len}) first_out[e] = (int32_t)P.v{out_vi}[e];
}}''')
        b_calls.append(f'k_b_out<<<({out_len} + 255) / 256, {max(32, min(256, (out_len + 31) & ~31))}, 0, stream>>>(P, first_out);')
    out_already = (m.output in state_set and bool(next_items))
    if next_items:
        if cyclic:
            lines = ['__global__ void k_b_next_out(BPtrs P, int32_t *tmp, int32_t *first_out, int B) {',
                     '    int s = blockIdx.x * blockDim.x + threadIdx.x; if (s >= B) return;',
                     f'    int32_t *tb = tmp + (size_t)s * {tot_state};']
            off_t = 0
            for h, src in next_items:
                n = val_len[h]
                lines.append(f'    for (int e = 0; e < {n}; e++) tb[{off_t} + e] = {ref_b(src, "e")};')
                off_t += n
            off_t = 0
            for h, src in next_items:
                n = val_len[h]
                hvi = b_val_idx[h]
                hcast = '(int8_t)' if b_is_i8[h] else ''
                lines.append(f'    for (int e = 0; e < {n}; e++) P.v{hvi}[(size_t)s * {b_stride[h]} + e] = {hcast}tb[{off_t} + e];')
                off_t += n
            if not out_already:
                lines.append(f'    if (s == 0 && first_out) for (int e = 0; e < {out_len}; e++) first_out[e] = (int32_t)P.v{out_vi}[e];')
            lines.append('}')
            bk.append('\n'.join(lines))
            b_calls.append('k_b_next_out<<<(B + 255) / 256, 256, 0, stream>>>(P, tmp, first_out, B);')
        else:
            thr_n = min(256, max(32, (max_state + 31) & ~31))
            lines = ['__global__ void k_b_next_out(BPtrs P, int32_t *tmp, int32_t *first_out, int B) {',
                     f'    int s = blockIdx.y; int e = blockIdx.x * {thr_n} + threadIdx.x;']
            if not out_already:
                lines.append(f'    if (s == 0 && blockIdx.x == 0 && first_out && threadIdx.x < {out_len}) first_out[threadIdx.x] = (int32_t)P.v{out_vi}[threadIdx.x];')
            lines.append('    if (s >= B) return;')
            for h, src in next_items:
                n = val_len[h]
                hvi = b_val_idx[h]
                hcast = '(int8_t)' if b_is_i8[h] else ''
                lines.append(f'    if (e < {n}) P.v{hvi}[(size_t)s * {b_stride[h]} + e] = {hcast}{ref_b(src, "e")};')
            lines.append('}')
            bk.append('\n'.join(lines))
            b_calls.append(f'k_b_next_out<<<dim3(({max_state} + {thr_n - 1}) / {thr_n}, B), {thr_n}, 0, stream>>>(P, tmp, first_out, B);')
    else:
        bk.append(f'''
__global__ void k_b_out(BPtrs P, int32_t *first_out) {{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (first_out && e < {out_len}) first_out[e] = (int32_t)P.v{out_vi}[e];
}}''')
        b_calls.append(f'k_b_out<<<({out_len} + 255) / 256, {max(32, min(256, (out_len + 31) & ~31))}, 0, stream>>>(P, first_out);')

    ptr_init = ['    size_t off = 0;']
    for idx, v in enumerate(all_vals):
        es = 1 if b_is_i8[v] else 4
        ty = 'int8_t' if b_is_i8[v] else 'int32_t'
        ptr_init.append(f'    P.v{idx} = ({ty} *)(bmem + off); off += (((size_t)B * {b_stride[v]} * {es} + 255) & ~(size_t)255);')

    bmem_bytes_per_B = sum((b_stride[v] * (1 if b_is_i8[v] else 4)) for v in all_vals)
    bmem_pad = len(all_vals) * 256
    extra_1 = tot_state if cyclic else 0

    sbuf_decl = f'    __shared__ int32_t sbuf[{buf1_size}];\n' if smem_buf1 else ''
    sbuf_load = (f'    for (int e = tid; e < {buf1_size}; e += {nthr_1}) sbuf[e] = buf[e];\n    __syncthreads();\n'
                 if smem_buf1 else '')
    sbuf_store = (f'    __syncthreads();\n    for (int e = tid; e < {buf1_size}; e += {nthr_1}) buf[e] = sbuf[e];\n'
                  if smem_buf1 else '')

    src = f'''
#include <stdint.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

__device__ __forceinline__ uint32_t sext4x4(uint32_t lo) {{
    uint32_t s = lo & 0x08080808u;
    uint32_t m = s | (s << 1);
    m |= m << 2;
    return lo | (m << 1);
}}

struct BPtrs {{
{b_ptr_fields}
}};

__global__ void k_step1(
    int32_t *__restrict__ buf, uint32_t *__restrict__ rng,
    const uint8_t *__restrict__ wbuf, const int32_t *__restrict__ cvec,
    const uint32_t *__restrict__ rmasks,
    const int32_t *__restrict__ inputs, int32_t *__restrict__ first,
    int n_iters, int in_mod
) {{
    {"" if single_cta else "cg::grid_group grid = cg::this_grid();"}
    const int tid = threadIdx.x;
    const int gtid = blockIdx.x * {nthr_1} + tid;
    const int gstr = {nblk_1 * nthr_1};
{sbuf_decl}    __shared__ __align__(16) int8_t smem_a[{max_k_pad if use_smem_a else 16}];
    __shared__ int32_t smem_red[{nthr_1 // 32}];
    __shared__ int smem_idx[{nthr_1 // 32}];
    uint32_t rng_local = rng[0];
{sbuf_load}    for (int iter = 0; iter < n_iters; iter++) {{
        int t_idx = (in_mod > 0) ? (iter % in_mod) : iter;
{chr(10).join("        " + line for line in s1)}
    }}
    if (gtid == 0) rng[0] = rng_local;
{sbuf_store}}}

{chr(10).join(bk)}

extern "C" int run_single(
    int32_t *buf, uint32_t *rng, const uint8_t *wbuf, size_t wbuf_bytes, const int32_t *cvec,
    const uint32_t *rmasks, const int32_t *inputs, int32_t *first,
    int n_iters, int in_mod, void *stream_ptr
) {{
    (void)wbuf_bytes;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    void *args[] = {{&buf, &rng, &wbuf, &cvec, &rmasks, &inputs, &first, &n_iters, &in_mod}};
    if ({1 if single_cta else 0}) {{
        k_step1<<<1, {nthr_1}, 0, stream>>>(buf, rng, wbuf, cvec, rmasks, inputs, first, n_iters, in_mod);
        return (int)cudaGetLastError();
    }}
    return (int)cudaLaunchCooperativeKernel((void *)k_step1, dim3({nblk_1}), dim3({nthr_1}), args, 0, stream);
}}

static inline BPtrs make_ptrs(uint8_t *bmem, int B) {{
    BPtrs P;
{chr(10).join(ptr_init)}
    return P;
}}

__global__ void k_copy_in_only(const int32_t *all_in, int32_t *in_t, int t_idx) {{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < {in_len}) in_t[e] = all_in[(size_t)t_idx * {in_len} + e];
}}

__global__ void k_copy_out_only(int32_t *first_all, const int32_t *out_t, int t_idx) {{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (first_all && e < {out_len}) first_all[(size_t)t_idx * {out_len} + e] = out_t[e];
}}

static void launch_step_batched(
    BPtrs P, int32_t *tmp, uint32_t *rng, const uint8_t *wbuf, const int32_t *cvec,
    const int32_t *in_t, int32_t *first_out, int B, cudaStream_t stream
) {{
{chr(10).join("    " + c for c in b_calls)}
}}

extern "C" void *capture_batched_graph(
    uint8_t *bmem, int32_t *tmp, uint32_t *rng, const uint8_t *wbuf, const int32_t *cvec,
    int32_t *g_in, int32_t *g_out, int B, void *stream_ptr
) {{
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    BPtrs P = make_ptrs(bmem, B);
    cudaGraph_t graph;
    cudaGraphExec_t exec = NULL;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) return NULL;
    launch_step_batched(P, tmp, rng, wbuf, cvec, g_in, g_out, B, stream);
    if (cudaStreamEndCapture(stream, &graph) != cudaSuccess) return NULL;
    if (cudaGraphInstantiate(&exec, graph, NULL, NULL, 0) != cudaSuccess) exec = NULL;
    cudaGraphDestroy(graph);
    return (void *)exec;
}}

extern "C" void destroy_batched_graph(void *exec_ptr) {{
    if (exec_ptr) cudaGraphExecDestroy((cudaGraphExec_t)exec_ptr);
}}

extern "C" int replay_batched_graph(
    void *exec_ptr, const int32_t *inputs, int32_t *first, int32_t *g_in, int32_t *g_out,
    int n_iters, int in_mod, void *stream_ptr
) {{
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    cudaGraphExec_t exec = (cudaGraphExec_t)exec_ptr;
    int in_blk = ({in_len} + 255) / 256;
    int out_blk = ({out_len} + 255) / 256;
    cudaError_t err = cudaSuccess;
    for (int iter = 0; iter < n_iters; iter++) {{
        int t_idx = (in_mod > 0) ? (iter % in_mod) : iter;
        k_copy_in_only<<<in_blk, 256, 0, stream>>>(inputs, g_in, t_idx);
        err = cudaGraphLaunch(exec, stream);
        if (err != cudaSuccess) break;
        if (first) k_copy_out_only<<<out_blk, 256, 0, stream>>>(first, g_out, t_idx);
    }}
    return (int)err;
}}
'''
    return src, buf1_size + extra_1, bmem_bytes_per_B, bmem_pad, tot_state, in_len, out_len


def _compile_cuda(src):
    cc = torch.cuda.get_device_capability(0)
    key = hashlib.sha256(f'v6_sm{cc[0]}{cc[1]}\n{src}'.encode()).hexdigest()[:24]
    if key in _LIB_CACHE:
        return _LIB_CACHE[key]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    so_path = CACHE_DIR / f'pc_{key}.so'
    if not so_path.exists():
        cu_path = CACHE_DIR / f'pc_{key}.cu'
        tmp_so = CACHE_DIR / f'pc_{key}.{os.getpid()}.so'
        cu_path.write_text(src)
        cmd = [
            'nvcc', '-O3', f'-arch=sm_{cc[0]}{cc[1]}', '--shared',
            '-Xcompiler', '-fPIC', '-o', str(tmp_so), str(cu_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f'nvcc failed:\n{res.stderr}\n{res.stdout}')
        os.replace(tmp_so, so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.run_single.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                               ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                               ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.run_single.restype = ctypes.c_int
    lib.capture_batched_graph.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int, ctypes.c_void_p]
    lib.capture_batched_graph.restype = ctypes.c_void_p
    lib.destroy_batched_graph.argtypes = [ctypes.c_void_p]
    lib.destroy_batched_graph.restype = None
    lib.replay_batched_graph.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.replay_batched_graph.restype = ctypes.c_int
    _LIB_CACHE[key] = lib
    return lib


class CudaStreams:
    """Compiled CUDA C engine for 1-stream cooperative or Tensor Core batched execution."""

    def __init__(self, text, streams, device='cuda'):
        self.m = m = Model(text)
        self.streams = streams
        self.device = device
        self.vec = bool(m.shape[m.input])
        stages = _build_plan(m)
        cvec_np, cvec_off, wbuf_np, mat_meta = _pack_weights_and_consts(m, stages)
        rmasks_np, rand_offsets, rand_adv_off = _rand_gf2_tables(m.rand)
        sm_count = torch.cuda.get_device_properties(0).multi_processor_count
        src, buf1_len, bmem_per_b, bmem_pad, tot_state, in_len, out_len = _gen_cuda_source(
            m, stages, cvec_off, mat_meta, rand_offsets, rand_adv_off, sm_count
        )
        self.lib = _compile_cuda(src)
        self.in_len = in_len
        self.out_len = out_len
        self.cvec = torch.from_numpy(cvec_np).to(device)
        self.wbuf = torch.from_numpy(wbuf_np).to(device)
        self.rmasks = torch.from_numpy(rmasks_np.view(np.int32)).to(device)
        self.buf1 = torch.zeros(buf1_len, dtype=torch.int32, device=device) if streams == 1 else None
        self.bmem = torch.zeros(streams * bmem_per_b + bmem_pad, dtype=torch.uint8, device=device) if streams > 1 else None
        self.tmp = torch.zeros(max(1, streams * tot_state), dtype=torch.int32, device=device)
        seeds = np.arange(1, streams + 1, dtype=np.uint32)
        self.seeds = torch.from_numpy(seeds.view(np.int32)).to(device)
        self.rng = self.seeds.clone()
        self.g_in = torch.zeros((in_len,), dtype=torch.int32, device=device)
        self.g_out = torch.zeros((out_len,), dtype=torch.int32, device=device)
        self._cap_stream = torch.cuda.Stream(device=device)
        self._graph_exec = None
        if streams > 1:
            torch.cuda.synchronize()
            self._graph_exec = self.lib.capture_batched_graph(
                self.bmem.data_ptr(), self.tmp.data_ptr(), self.rng.data_ptr(),
                self.wbuf.data_ptr(), self.cvec.data_ptr(),
                self.g_in.data_ptr(), self.g_out.data_ptr(),
                self.streams, self._cap_stream.cuda_stream,
            )
            assert self._graph_exec, 'capture_batched_graph failed'

    def __del__(self):
        exec_ptr = getattr(self, '_graph_exec', None)
        if exec_ptr:
            self.lib.destroy_batched_graph(exec_ptr)
            self._graph_exec = None

    def reset(self):
        if self.buf1 is not None:
            self.buf1.zero_()
        if self.bmem is not None:
            self.bmem.zero_()
        self.rng.copy_(self.seeds)

    def run_many(self, inputs_i32, first_i32, n_iters, in_mod=0):
        if self.streams == 1:
            stream_ptr = torch.cuda.current_stream().cuda_stream
            rc = self.lib.run_single(
                self.buf1.data_ptr(), self.rng.data_ptr(), self.wbuf.data_ptr(), self.wbuf.numel(),
                self.cvec.data_ptr(), self.rmasks.data_ptr(),
                inputs_i32.data_ptr(), first_i32.data_ptr(), n_iters, in_mod, stream_ptr,
            )
            assert rc == 0, f'CUDA run_single failed with error {rc}'
        else:
            cur_s = torch.cuda.current_stream()
            self._cap_stream.wait_stream(cur_s)
            f_ptr = first_i32.data_ptr() if first_i32 is not None else 0
            rc = self.lib.replay_batched_graph(
                self._graph_exec, inputs_i32.data_ptr(), f_ptr,
                self.g_in.data_ptr(), self.g_out.data_ptr(),
                n_iters, in_mod, self._cap_stream.cuda_stream,
            )
            assert rc == 0, f'CUDA replay_batched_graph failed with error {rc}'
            cur_s.wait_stream(self._cap_stream)


# ---- Portable PyTorch fallback ----

def powers(n):
    step = np.array([[xorshift(1 << i) >> b & 1 for b in range(32)] for i in range(32)])
    p, out = np.eye(32, dtype=np.int64), []
    for _ in range(n):
        p = p @ step % 2
        out.append(p)
    return np.concatenate(out, 1) if out else np.zeros((32, 0), np.int64)


class PyTorchStreams:
    """Portable PyTorch fallback (used when nvcc is absent or PERMACAST_GPU_REF=1)."""

    def __init__(self, text, streams, device='cuda'):
        self.m = m = Model(text)
        self.device = device
        self.const = {n: torch.tensor(c, device=device) for n, c in m.const.items()}
        self.float = {}
        for _, op, args in m.code:
            if op == 'matmul':
                a, b = args
                biggest = (np.abs(m.const[a]).sum(1) * max(map(abs, m.range[b]))).max()
                self.float[a] = self.const[a].to(torch.float32 if biggest < 2**24 else torch.float64).T
        self.powers = torch.tensor(powers(sum(n for n, _ in m.rand.values())), dtype=torch.float32, device=device)
        seeds = np.arange(1, streams + 1, dtype=np.int64)
        self.seeds = torch.tensor(seeds[:, None] >> np.arange(32) & 1, dtype=torch.float32, device=device)
        self.bits = self.seeds.clone()
        self.state = {h: torch.zeros(streams, len(s), dtype=torch.long, device=device) for h, s in m.state.items()}
        self.vec = bool(m.shape[m.input])
        self.x = torch.zeros((streams, m.shape[m.input][0]) if self.vec else (streams,), dtype=torch.long, device=device)

    def reset(self):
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
            else:
                v[y] = STEP[op](v, *args)
        for h, a in m.next.items():
            self.state[h].copy_(v[a])
        return v[m.output]


def _use_cuda_backend():
    return not os.environ.get('PERMACAST_GPU_REF') and shutil.which('nvcc') is not None


Streams = CudaStreams if _use_cuda_backend() else PyTorchStreams


def _make_inputs(m, count, device):
    lo, hi = m.range[m.input]
    span = hi - lo + 1
    if m.shape[m.input]:
        n = m.shape[m.input][0]
        idx = torch.arange(count * n, device=device, dtype=torch.int64).view(count, n)
        return (lo + (idx * 7 % span)).to(torch.int32).contiguous()
    return (lo + (torch.arange(count, device=device, dtype=torch.int64) * 7 % span)).to(torch.int32).contiguous()


def speed(text, steps, streams=1):
    """The steps per second of each stream, after checking the first stream against ref.py."""
    if not _use_cuda_backend():
        return _speed_pytorch(text, steps, streams)
    s = CudaStreams(text, streams)
    inputs = _make_inputs(s.m, steps, s.device)
    first = torch.zeros((steps, s.out_len), dtype=torch.int32, device=s.device)

    check_n = min(steps, 64)
    s.reset()
    s.run_many(inputs, first, check_n, 0)
    torch.cuda.synchronize()
    reference = Model(text)
    for x, y in zip(inputs[:check_n].cpu().tolist(), first[:check_n].cpu().numpy()):
        assert (reference.step(x) == y).all(), 'the GPU differs from the reference'

    s.reset()
    torch.cuda.synchronize()
    start = time.perf_counter()
    s.run_many(inputs, first, steps, 0)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    return steps / seconds


def _speed_pytorch(text, steps, streams=1):
    s = PyTorchStreams(text, streams)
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
    with torch.cuda.stream(side):
        s.step()
    torch.cuda.current_stream().wait_stream(side)
    s.reset()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = s.step()
    first = torch.zeros(steps, *out.shape[1:], dtype=torch.long, device=s.device)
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
    check_n = min(steps, 64)
    for x, y in zip(inputs[:check_n].tolist(), first[:check_n].cpu().numpy()):
        assert (reference.step(x) == y).all(), 'the GPU differs from the reference'
    return steps / seconds


def energy(text, streams=1, seconds=3.0, warmup=0.5, nvml=None):
    """Measure bit-exact steady-state GPU throughput, Watts, and Joules/step via NVML."""
    if not _use_cuda_backend():
        return _energy_pytorch(text, streams, seconds, warmup, nvml)
    buf = 64
    s = CudaStreams(text, streams)
    inputs = _make_inputs(s.m, buf, s.device)
    first = torch.zeros((buf, s.out_len), dtype=torch.int32, device=s.device)

    check_n = min(buf, 16)
    s.reset()
    s.run_many(inputs, first, check_n, buf)
    torch.cuda.synchronize()
    reference = Model(text)
    for x, y in zip(inputs[:check_n].cpu().tolist(), first[:check_n].cpu().numpy()):
        assert (reference.step(x) == y).all(), 'the GPU differs from the reference'

    chunk = 1024 if streams == 1 else 64
    t_w0 = time.perf_counter()
    warm_iters = 0
    while time.perf_counter() - t_w0 < warmup:
        s.run_many(inputs, first, chunk, buf)
        torch.cuda.synchronize()
        warm_iters += chunk
    warm_dt = time.perf_counter() - t_w0
    n_iters = max(chunk, int(round((warm_iters / max(warm_dt, 1e-6)) * seconds)))

    own_nvml = nvml is None
    meter = NVML() if own_nvml else nvml
    try:
        torch.cuda.synchronize()
        e0, t0 = meter.energy_mj(), time.perf_counter()
        s.run_many(inputs, first, n_iters, buf)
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


def _energy_pytorch(text, streams=1, seconds=3.0, warmup=0.5, nvml=None):
    buf = 64
    s = PyTorchStreams(text, streams)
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

    check_n = min(buf, 16)
    torch.cuda.synchronize()
    run_n(check_n)
    torch.cuda.synchronize()
    reference = Model(text)
    for x, y in zip(inputs[:check_n].tolist(), first[:check_n].cpu().numpy()):
        assert (reference.step(x) == y).all(), 'the GPU differs from the reference'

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
    if any(a in ('-h', '--help') for a in sys.argv[1:]) or len(sys.argv) < 2:
        print('usage: python gpu.py model.pc [streams]')
        sys.exit(0 if any(a in ('-h', '--help') for a in sys.argv[1:]) else 2)
    print(f'{speed(open(sys.argv[1]).read(), 2000, *map(int, sys.argv[2:])):,.0f} steps per second')
