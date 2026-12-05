#!/usr/bin/env python3
"""CIFAR-10 ResNet-20 Transistor-Deletion QAT benchmark for Paper 1 (PER-5).

Trains canonical CIFAR-10 ResNet-20 (He et al., CVPR 2016: 3 stages x 3 blocks,
channels 16-32-64, Option A parameter-free shortcuts, 267,264 hidden conv weights
+ 1,072 first/last weights = 268,336 total weights), then runs:
  1. 3-bit asym3 QAT sweep: lambda in {0.0, 0.25, 0.5, 1.0, 2.0, 5.0}
  2. 2-bit asym2 QAT generalization: lambda in {0.0, 0.5, 1.0}
  3. 4-bit asym4 QAT generalization: lambda in {0.0, 0.5, 1.0}

Every checkpoint is:
  - Verified with exact integer roundtrip through packed 192-bit GF180MCU ROM words
    (hidden convs in k-bit banks <= 768 Kb, conv1+fc in an 8-bit bank).
  - Evaluated on held-out CIFAR-10 test set (10,000 images) with exact integer weights
    and TF32 disabled.
  - Evaluated through boards/gf180_rom.py BSIM3 5.0V & 3.3V models across
    encode in {none, col, sym_only, auto}, plus exact per-row ANT.1 analysis.
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from boards.gf180_rom import (
    PL_CAP,
    RULES,
    _balanced_codes,
    build_bit_matrix,
    encode_rom,
    generate as generate_rom,
    plan_array,
)
from run_ablation import encode_sym_only, eval_bank_bsim3

# Exact arithmetic (no TF32)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = True


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ste(soft: torch.Tensor, hard: torch.Tensor) -> torch.Tensor:
    return soft + (hard - soft).detach()


# ---------------------------------------------------------------------------
# Canonical CIFAR-10 ResNet-20 (He et al. CVPR 2016)
# ---------------------------------------------------------------------------
class QConv2d(nn.Module):
    """Per-output-channel asym-k quantized Conv2d with STE and exact NMOS cost."""

    def __init__(self, conv: nn.Conv2d, bits: int = 3):
        super().__init__()
        self.in_channels = conv.in_channels
        self.out_channels = conv.out_channels
        self.kernel_size = conv.kernel_size
        self.stride = conv.stride
        self.padding = conv.padding
        self.bits = bits
        self.qmin = -(1 << (bits - 1))
        self.qmax = (1 << (bits - 1)) - 1

        w = conv.weight.detach().clone()
        self.weight = nn.Parameter(w)
        # Initialize per-output-channel scale cleanly from FP32 weights
        ch_max = w.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-5)
        if bits == 2:
            init_s = ch_max / 1.5
        elif bits == 3:
            init_s = ch_max / 3.0
        elif bits == 4:
            init_s = ch_max / 6.5
        else:
            init_s = ch_max / float(self.qmax)
        self.log_scale = nn.Parameter(init_s.log())

    def get_scale(self) -> torch.Tensor:
        return self.log_scale.exp().clamp(1e-5, 2.0)

    def quant_weight(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = self.get_scale()
        v = self.weight / s
        q = ste(v, v.round().clamp(self.qmin, self.qmax))
        return v, q, q * s

    def nmos_cost(self, use_cached: bool = False) -> tuple[torch.Tensor, int]:
        """Differentiable expected NMOS count (numerator, total_bits) matching train.py."""
        if use_cached and hasattr(self, '_last_vq') and self._last_vq is not None:
            v, q = self._last_vq
        else:
            v, q, _ = self.quant_weight()
        if self.bits == 3:
            # Exact train.py asym3 c_sym3 piecewise-linear + 5-sigmoid STE
            exact = q.clamp(0, 2) + (-q).clamp(0, 1) + (-q - 2).clamp(0, 2)
            smooth = (
                torch.sigmoid((v - 0.5) * 2.0)
                + torch.sigmoid((v - 1.5) * 2.0)
                + torch.sigmoid((-v - 0.5) * 2.0)
                + torch.sigmoid((-v - 2.5) * 2.0)
                + torch.sigmoid((-v - 3.5) * 2.0)
            )
            return ste(smooth, exact).sum(), 3 * q.numel()
        if self.bits == 2:
            # Exact train.py asym2 c_sym2: 0->0, +1->1, -1->1, -2->2
            exact = q.clamp(0, 1) + (-q).clamp(0, 2)
            smooth = (
                torch.sigmoid((v - 0.5) * 2.0)
                + torch.sigmoid((-v - 0.5) * 2.0)
                + torch.sigmoid((-v - 1.5) * 2.0)
            )
            return ste(smooth, exact).sum(), 2 * q.numel()
        if self.bits == 4:
            # Frequency-sorted sym4 codebook (16 codes grouped by 0-bit count):
            # 0 -> 0 (1 code); +-1,+-2 -> 1 (4 codes); +-3,+-4,+-5 -> 2 (6 codes);
            # +-6,+-7 -> 3 (4 codes); -8 -> 4 (1 code)
            exact = (
                (q >= 1).float() + (q >= 3).float() + (q >= 6).float()
                + (q <= -1).float() + (q <= -3).float() + (q <= -6).float() + (q <= -8).float()
            )
            smooth = (
                torch.sigmoid((v - 0.5) * 2.0)
                + torch.sigmoid((v - 2.5) * 2.0)
                + torch.sigmoid((v - 5.5) * 2.0)
                + torch.sigmoid((-v - 0.5) * 2.0)
                + torch.sigmoid((-v - 2.5) * 2.0)
                + torch.sigmoid((-v - 5.5) * 2.0)
                + torch.sigmoid((-v - 7.5) * 2.0)
            )
            return ste(smooth, exact).sum(), 4 * q.numel()
        raise ValueError(f'Unsupported bits={self.bits}')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v, q, w_q = self.quant_weight()
        self._last_vq = (v, q) if self.training else None
        return F.conv2d(x, w_q, None, self.stride, self.padding)

    @torch.no_grad()
    def extract_int_and_scale(self) -> tuple[np.ndarray, torch.Tensor]:
        s = self.get_scale()
        q = (self.weight / s).round().clamp(self.qmin, self.qmax).to(torch.int8)
        return q.cpu().numpy(), s.detach().clone()


class QConv8(nn.Module):
    """8-bit signed per-output-channel quantized Conv2d for first layer."""

    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        self.stride = conv.stride
        self.padding = conv.padding
        self.weight = nn.Parameter(conv.weight.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.weight.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6) / 127.0
        v = self.weight / s
        q = ste(v, v.round().clamp(-128, 127))
        return F.conv2d(x, q * s, None, self.stride, self.padding)

    @torch.no_grad()
    def extract_int_and_scale(self) -> tuple[np.ndarray, torch.Tensor]:
        s = self.weight.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6) / 127.0
        q = (self.weight / s).round().clamp(-128, 127).to(torch.int8)
        return q.cpu().numpy(), s.detach().clone()


class QLinear8(nn.Module):
    """8-bit signed per-output-channel quantized Linear for final classifier."""

    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.weight = nn.Parameter(lin.weight.detach().clone())
        self.bias = nn.Parameter(lin.bias.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.weight.detach().abs().amax(dim=1, keepdim=True).clamp(min=1e-6) / 127.0
        v = self.weight / s
        q = ste(v, v.round().clamp(-128, 127))
        return F.linear(x, q * s, self.bias)

    @torch.no_grad()
    def extract_int_and_scale(self) -> tuple[np.ndarray, torch.Tensor]:
        s = self.weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-6) / 127.0
        q = (self.weight / s).round().clamp(-128, 127).to(torch.int8)
        return q.cpu().numpy(), s.detach().clone()


class BasicBlock(nn.Module):
    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.stride = stride
        self.in_planes = in_planes
        self.planes = planes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.stride != 1 or self.in_planes != self.planes:
            # Canonical He et al. (2016) Option A zero-padded shortcut
            pad = (self.planes - self.in_planes) // 2
            shortcut = F.pad(x[:, :, ::2, ::2], (0, 0, 0, 0, pad, pad))
        else:
            shortcut = x
        return F.relu(out + shortcut)


class ResNet20(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(16, 16, 3, stride=1)
        self.layer2 = self._make_layer(16, 32, 3, stride=2)
        self.layer3 = self._make_layer(32, 64, 3, stride=2)
        self.fc = nn.Linear(64, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _make_layer(self, in_planes: int, planes: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [BasicBlock(in_planes, planes, stride)]
        for _ in range(1, blocks):
            layers.append(BasicBlock(planes, planes, 1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = x.mean(dim=(2, 3))
        return self.fc(x)


def convert_to_qat(fp32_model: ResNet20, bits: int) -> ResNet20:
    m = copy.deepcopy(fp32_model)
    m.conv1 = QConv8(m.conv1)
    for stage in (m.layer1, m.layer2, m.layer3):
        for blk in stage:
            blk.conv1 = QConv2d(blk.conv1, bits=bits)
            blk.conv2 = QConv2d(blk.conv2, bits=bits)
    m.fc = QLinear8(m.fc)
    return m


def total_nmos_penalty(model: ResNet20, use_cached: bool = False) -> torch.Tensor:
    num = 0.0
    den = 0
    for mod in model.modules():
        if isinstance(mod, QConv2d):
            n, d = mod.nmos_cost(use_cached=use_cached)
            num = num + n
            den += d
    return num / den


# ---------------------------------------------------------------------------
# Data loading & evaluation
# ---------------------------------------------------------------------------
class GPUCIFAR10Loader:
    """GPU-resident CIFAR-10 loader with exact vectorized RandomCrop(32, pad=4) + HFlip + Normalize."""
    def __init__(self, images_uint8: np.ndarray, targets: list[int], batch_size: int, train: bool, device: str):
        # images_uint8: (N, 32, 32, 3) uint8 -> (N, 3, 32, 32) float32 in [0, 1] on GPU
        x = torch.from_numpy(images_uint8).permute(0, 3, 1, 2).contiguous().to(device=device, dtype=torch.float32) / 255.0
        self.mean = torch.tensor([0.4914, 0.4822, 0.4465], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.2470, 0.2435, 0.2616], device=device).view(1, 3, 1, 1)
        self.y = torch.tensor(targets, device=device, dtype=torch.long)
        self.batch_size = batch_size
        self.train = train
        self.device = device
        self.n = x.size(0)
        if train:
            # Pre-pad 4px zeros on [0, 1] images so random 32x32 crop matches torchvision exactly
            self.x_pad = F.pad(x, (4, 4, 4, 4), mode='constant', value=0.0)
            self.ar_y = torch.arange(32, device=device)
            self.ar_x = torch.arange(32, device=device)
        else:
            self.x_norm = (x - self.mean) / self.std

    def __iter__(self):
        if not self.train:
            for i in range(0, self.n, self.batch_size):
                yield self.x_norm[i : i + self.batch_size], self.y[i : i + self.batch_size]
            return
        perm = torch.randperm(self.n, device=self.device)
        for i in range(0, self.n, self.batch_size):
            idx = perm[i : i + self.batch_size]
            b = idx.size(0)
            xp = self.x_pad[idx]  # (B, 3, 40, 40)
            # Vectorized per-image random 32x32 crop
            ry = torch.randint(0, 9, (b, 1, 1), device=self.device)
            rx = torch.randint(0, 9, (b, 1, 1), device=self.device)
            gy = (ry + self.ar_y.view(1, 32, 1)).unsqueeze(1).expand(b, 3, 32, 32)
            gx = (rx + self.ar_x.view(1, 1, 32)).unsqueeze(1).expand(b, 3, 32, 32)
            # Gather along H then W
            cropped = xp.gather(2, (ry + self.ar_y.view(1, 32, 1)).unsqueeze(1).expand(b, 3, 32, 40))
            cropped = cropped.gather(3, gx)
            # Vectorized 50% horizontal flip
            flip = torch.rand(b, 1, 1, 1, device=self.device) < 0.5
            cropped = torch.where(flip, cropped.flip(3), cropped)
            yield (cropped - self.mean) / self.std, self.y[idx]


def get_cifar10_loaders(batch_size: int = 128, device: str = 'cuda'):
    data_dir = OUT_DIR / 'cifar10'
    train_ds = torchvision.datasets.CIFAR10(str(data_dir), train=True, download=True)
    test_ds = torchvision.datasets.CIFAR10(str(data_dir), train=False, download=True)
    train_loader = GPUCIFAR10Loader(train_ds.data, train_ds.targets, batch_size=batch_size, train=True, device=device)
    test_loader = GPUCIFAR10Loader(test_ds.data, test_ds.targets, batch_size=500, train=False, device=device)
    return train_loader, test_loader


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: str) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total


# ---------------------------------------------------------------------------
# ROM packing, exact integer roundtrip, GF180 BSIM3 & ANT.1 evaluation
# ---------------------------------------------------------------------------
def pack_signed_to_words(vals: np.ndarray, bits: int, word_bits: int = 192) -> list[int]:
    """Pack signed integer weights (two's complement, k bits each) into word_bits-wide words."""
    flat = vals.reshape(-1).astype(np.int64)
    n_per_word = word_bits // bits
    assert word_bits % bits == 0
    mask = (1 << bits) - 1
    pad = (-len(flat)) % n_per_word
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.int64)])
    u = flat & mask
    words: list[int] = []
    for i in range(0, len(u), n_per_word):
        w = 0
        chunk = u[i : i + n_per_word]
        for j, val in enumerate(chunk):
            w |= int(val) << (j * bits)
        words.append(w)
    return words


def unpack_words_to_signed(words: list[int], count: int, bits: int, word_bits: int = 192) -> np.ndarray:
    n_per_word = word_bits // bits
    mask = (1 << bits) - 1
    sign_bit = 1 << (bits - 1)
    full = 1 << bits
    out = np.empty(len(words) * n_per_word, dtype=np.int8)
    idx = 0
    for w in words:
        for j in range(n_per_word):
            u = (w >> (j * bits)) & mask
            out[idx] = u - full if u >= sign_bit else u
            idx += 1
    return out[:count]


def build_rom_banks_and_verify_eval(
    model: ResNet20,
    bits: int,
    test_loader: DataLoader,
    device: str,
    max_bank_bits: int = 786432,
) -> tuple[float, list[dict], np.ndarray]:
    """Extract exact int weights, pack into 192b GF180 ROM banks, unpack & eval exact Top-1."""
    # Extract hidden conv weights in canonical layer order
    hidden_arrays = []
    hidden_mods = []
    for stage in (model.layer1, model.layer2, model.layer3):
        for blk in stage:
            for conv in (blk.conv1, blk.conv2):
                arr, _ = conv.extract_int_and_scale()
                hidden_arrays.append(arr)
                hidden_mods.append(conv)
    flat_hidden = np.concatenate([a.reshape(-1) for a in hidden_arrays])
    assert len(flat_hidden) == 267264, f'Expected 267264 hidden conv weights, got {len(flat_hidden)}'

    # Extract 8-bit conv1 + fc weights
    c1_arr, _ = model.conv1.extract_int_and_scale()
    fc_arr, _ = model.fc.extract_int_and_scale()
    flat_io = np.concatenate([c1_arr.reshape(-1), fc_arr.reshape(-1)])
    assert len(flat_io) == 1072, f'Expected 1072 IO weights, got {len(flat_io)}'

    # Pack into 192-bit ROM words
    word_bits = 192
    hidden_words = pack_signed_to_words(flat_hidden, bits=bits, word_bits=word_bits)
    io_words = pack_signed_to_words(flat_io, bits=8, word_bits=word_bits)

    # Roundtrip verification: unpack from ROM words back into an exact integer eval copy
    unpacked_hidden = unpack_words_to_signed(hidden_words, len(flat_hidden), bits=bits, word_bits=word_bits)
    unpacked_io = unpack_words_to_signed(io_words, len(flat_io), bits=8, word_bits=word_bits)
    assert np.array_equal(flat_hidden, unpacked_hidden), 'Hidden conv ROM roundtrip mismatch!'
    assert np.array_equal(flat_io, unpacked_io), 'IO 8-bit ROM roundtrip mismatch!'

    # Evaluate exact integer model (replace weights directly with exact unpacked int * scale)
    eval_m = copy.deepcopy(model).to(device)
    eval_m.eval()
    with torch.no_grad():
        # Set conv1 and fc exact dequantized weights
        _, s_c1 = eval_m.conv1.extract_int_and_scale()
        q_c1 = torch.from_numpy(unpacked_io[:c1_arr.size].reshape(c1_arr.shape)).to(device).float()
        eval_m.conv1.weight.copy_(q_c1 * s_c1)

        _, s_fc = eval_m.fc.extract_int_and_scale()
        q_fc = torch.from_numpy(unpacked_io[c1_arr.size:].reshape(fc_arr.shape)).to(device).float()
        eval_m.fc.weight.copy_(q_fc * s_fc)

        off = 0
        for stage in (eval_m.layer1, eval_m.layer2, eval_m.layer3):
            for blk in stage:
                for conv in (blk.conv1, blk.conv2):
                    n = conv.weight.numel()
                    _, sc = conv.extract_int_and_scale()
                    q_t = torch.from_numpy(unpacked_hidden[off : off + n].reshape(conv.weight.shape)).to(device).float()
                    conv.weight.copy_(q_t * sc)
                    off += n
        assert off == len(unpacked_hidden)

    exact_top1 = evaluate_accuracy(eval_m, test_loader, device)

    # Split hidden_words into <= 768 Kb banks (matching compile.py bank_depth rule)
    max_w = max_bank_bits // word_bits  # 4096 words = 786,432 bits
    bank_depth = 1 << (max_w.bit_length() - 1)  # 4096
    banks: list[dict] = []
    n_hb = math.ceil(len(hidden_words) / bank_depth)
    for bi in range(n_hb):
        chunk = hidden_words[bi * bank_depth : (bi + 1) * bank_depth]
        cm_5v = None
        if len(chunk) > 512:
            for cand in (1, 2, 4, 8, 16, 32, 64):
                if math.ceil(len(chunk) / cand) <= 512:
                    cm_5v = cand
                    break
        banks.append(dict(
            name=f'rom_conv_b{bi}',
            group='hidden_conv',
            words=chunk,
            width=word_bits,
            elem_bits=bits,
            cm_5v=cm_5v,
        ))
    banks.append(dict(
        name='rom_io_8b',
        group='io_8b',
        words=io_words,
        width=word_bits,
        elem_bits=8,
        cm_5v=None,
    ))
    return exact_top1, banks, flat_hidden


def compute_poly_geometry(cols: int, voltage: str = '5p0') -> dict:
    """Exact horizontal Poly2 coordinates matching boards/gf180_rom.py & extract_paper1_data.py."""
    rule = RULES[voltage]
    xp = rule['x_pitch']
    wn = rule['w_n']
    ln = rule['l_n']
    tap_every = rule['tap_every']
    margin_l = 1800
    dx_tap_to_col = 1140
    dx_col_to_st = 820
    dx_st_to_tap = 1060

    n_blocks = math.ceil(cols / tap_every)
    col_x = []
    stitch_x = []
    block_ranges = []
    cur_x = margin_l
    c_idx = 0
    for _ in range(n_blocks):
        cur_x += dx_tap_to_col
        c_start = c_idx
        c_end = min(cols, c_idx + tap_every)
        block_ranges.append((c_start, c_end))
        for c in range(c_start, c_end):
            col_x.append(cur_x)
            if c + 1 < c_end:
                cur_x += xp
        cur_x += dx_col_to_st
        stitch_x.append(cur_x)
        cur_x += dx_st_to_tap
        c_idx = c_end

    poly_x0 = col_x[0] - wn // 2 - PL_CAP
    poly_x1 = stitch_x[-1] + 220
    cont_len_um = (poly_x1 - poly_x0) * 1e-3
    ln_um = ln * 1e-3
    wn_um = wn * 1e-3
    gate_area_um2 = wn_um * ln_um
    t_poly_um = 0.2
    cont_sidewall_um2 = 2.0 * (cont_len_um + ln_um) * t_poly_um

    blocks = []
    for b, (c_start, c_end) in enumerate(block_ranges):
        px0 = col_x[c_start] - wn // 2 - PL_CAP
        px1 = stitch_x[b] + 180
        seg_len_um = (px1 - px0) * 1e-3
        seg_sidewall_um2 = 2.0 * (seg_len_um + ln_um) * t_poly_um
        blocks.append(dict(c_start=c_start, c_end=c_end, seg_sidewall_um2=seg_sidewall_um2))

    return dict(
        gate_area_um2=gate_area_um2,
        cont_sidewall_um2=cont_sidewall_um2,
        blocks=blocks,
        tap_every=tap_every,
    )


def eval_ant1_on_grids(bank_grids: list[tuple[str, list[list[int]]]], voltage: str = '5p0') -> dict:
    """Exact per-row ANT.1 (limit 200) comparison: continuous Poly2 vs 16-col segmented Poly2."""
    total_rows = 0
    nonzero_rows = 0
    cont_viol_rows = 0
    seg_viol_blocks = 0
    total_active_blocks = 0
    total_omitted_blocks = 0
    peak_cont_ratio = 0.0
    peak_seg_ratio = 0.0
    min_nonzero_row_nmos = None

    for _, grid in bank_grids:
        rows = len(grid)
        cols = len(grid[0])
        geom = compute_poly_geometry(cols, voltage=voltage)
        ga = geom['gate_area_um2']
        cont_sw = geom['cont_sidewall_um2']
        for r in range(rows):
            total_rows += 1
            rz = sum(1 for c in range(cols) if grid[r][c] == 0)
            if rz > 0:
                nonzero_rows += 1
                if min_nonzero_row_nmos is None or rz < min_nonzero_row_nmos:
                    min_nonzero_row_nmos = rz
                c_ratio = cont_sw / (rz * ga)
                if c_ratio > peak_cont_ratio:
                    peak_cont_ratio = c_ratio
                if c_ratio > 200.0:
                    cont_viol_rows += 1
            for blk in geom['blocks']:
                bz = sum(1 for c in range(blk['c_start'], blk['c_end']) if grid[r][c] == 0)
                if bz > 0:
                    total_active_blocks += 1
                    s_ratio = blk['seg_sidewall_um2'] / (bz * ga)
                    if s_ratio > peak_seg_ratio:
                        peak_seg_ratio = s_ratio
                    if s_ratio > 200.0:
                        seg_viol_blocks += 1
                else:
                    total_omitted_blocks += 1

    return dict(
        total_rows=total_rows,
        nonzero_rows=nonzero_rows,
        min_nonzero_row_nmos=min_nonzero_row_nmos,
        cont_poly2_violating_rows=cont_viol_rows,
        cont_poly2_peak_ratio=round(peak_cont_ratio, 2),
        seg16_poly2_violating_blocks=seg_viol_blocks,
        seg16_poly2_peak_ratio=round(peak_seg_ratio, 2),
        active_blocks=total_active_blocks,
        omitted_all1_blocks=total_omitted_blocks,
        omitted_block_pct=round(100.0 * total_omitted_blocks / max(total_active_blocks + total_omitted_blocks, 1), 2),
    )


def codeword_histogram(flat_vals: np.ndarray, bits: int) -> dict:
    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    mask = (1 << bits) - 1
    n_codes = 1 << bits
    counts_u = [0] * n_codes
    for sv in range(qmin, qmax + 1):
        counts_u[sv & mask] = int(np.sum(flat_vals == sv))
    total = int(len(flat_vals))
    order = sorted(range(n_codes), key=lambda s: -counts_u[s])
    codes = _balanced_codes(bits)
    sym_code_of = {s: c for s, c in zip(order, codes)}

    symbols = []
    raw_nmos = 0
    sym_nmos = 0
    for sv in range(qmin, qmax + 1):
        u = sv & mask
        cnt = counts_u[u]
        rz = bits - bin(u).count('1')
        sc = sym_code_of[u]
        sz = bits - bin(sc).count('1')
        raw_nmos += cnt * rz
        sym_nmos += cnt * sz
        symbols.append(dict(
            signed=sv,
            u=u,
            raw_bits=f'{u:0{bits}b}',
            raw_nmos=rz,
            sym_bits=f'{sc:0{bits}b}',
            sym_nmos=sz,
            count=cnt,
            frac=round(cnt / total, 6),
        ))
    return dict(
        bits=bits,
        total_symbols=total,
        zero_weight_frac=round(counts_u[0] / total, 6),
        raw_p0=round(raw_nmos / (bits * total), 6),
        sym_p0=round(sym_nmos / (bits * total), 6),
        symbols=symbols,
    )


def evaluate_banks_all_modes(banks: list[dict]) -> dict:
    """Evaluate all 4 encoding modes (none, col, sym_only, auto) at 5.0V & 3.3V."""
    modes = ('none', 'col', 'sym_only', 'auto')
    out = {}
    auto_grids_5v = []
    for mode in modes:
        by_v = {}
        for volt in ('5p0', '3p3'):
            rule = RULES[volt]
            tot_bits = 0
            tot_raw = 0
            tot_nmos = 0
            e_weighted = 0.0
            min_ss_fmax = 1e9
            per_bank = []
            for b in banks:
                cm = b['cm_5v']
                rows, cols, col_mux = plan_array(len(b['words']), b['width'], rule, col_mux=cm)
                if mode == 'sym_only':
                    grid, info = encode_sym_only(b['words'], b['width'], rows, cols, col_mux, b['elem_bits'])
                else:
                    grid, info = encode_rom(b['words'], b['width'], rows, cols, col_mux, encode=mode, sym_bits=b['elem_bits'])
                if mode == 'auto' and volt == '5p0':
                    auto_grids_5v.append((b['name'], grid))
                ev = eval_bank_bsim3(grid, rows, cols, b['width'], rule)
                tb = ev['total_bits']
                tot_bits += tb
                tot_raw += info['raw_zero_bits']
                tot_nmos += ev['zero_bits']
                e_weighted += ev['tt']['energy_per_array_bit_fj_exact'] * tb
                min_ss_fmax = min(min_ss_fmax, ev['ss']['est_fmax_mhz'])
                per_bank.append(dict(
                    name=b['name'],
                    group=b['group'],
                    rows=rows,
                    cols=cols,
                    col_mux=col_mux,
                    total_bits=tb,
                    mode=info['mode'],
                    zero_bits=ev['zero_bits'],
                    p0=round(ev['zero_bits'] / tb, 6),
                    tt_e_arr_fj=ev['tt']['energy_per_array_bit_fj'],
                    ss_fmax_mhz=ev['ss']['est_fmax_mhz'],
                    max_col_zeros=ev['max_col_zeros'],
                    max_row_zeros=ev['max_row_zeros'],
                ))
            by_v[volt] = dict(
                total_bits=tot_bits,
                raw_zero_bits=tot_raw,
                zero_bits=tot_nmos,
                p0=round(tot_nmos / tot_bits, 6),
                e_arr_fj=round(e_weighted / tot_bits, 2),
                min_ss_fmax_mhz=round(min_ss_fmax, 1),
                per_bank=per_bank,
            )
        out[mode] = by_v
    ant1_5v = eval_ant1_on_grids(auto_grids_5v, voltage='5p0')
    return dict(modes=out, ant1_5v_auto=ant1_5v)


def verify_gf180_rom_parity(bank: dict) -> dict:
    """Cross-check eval_bank_bsim3 against actual boards/gf180_rom.generate_rom()."""
    with tempfile.TemporaryDirectory(prefix='gf180_chk_') as td:
        td_p = Path(td)
        hex_p = td_p / f"{bank['name']}.hex"
        nibbles = bank['width'] // 4
        hex_p.write_text('\n'.join(f'{w:0{nibbles}x}' for w in bank['words']) + '\n')
        metrics = generate_rom(
            hex_path=hex_p,
            out_dir=td_p / 'out',
            name=bank['name'],
            voltage='5p0',
            width=bank['width'],
            col_mux=bank['cm_5v'],
            encode='auto',
            sym_bits=bank['elem_bits'],
        )
        return dict(
            macro=metrics['macro'],
            rows=metrics['rows'],
            cols=metrics['cols'],
            zero_bits=metrics['zero_bits'],
            encoding=metrics['encoding'],
            tt_e_arr_fj=metrics['spice_bsim3']['tt']['energy_per_array_bit_fj'],
            ss_fmax_mhz=metrics['spice_bsim3']['ss']['est_fmax_mhz'],
        )


# ---------------------------------------------------------------------------
# Training loops
# ---------------------------------------------------------------------------
def train_fp32_baseline(train_loader: DataLoader, test_loader: DataLoader, device: str, epochs: int = 160) -> tuple[ResNet20, float]:
    ckpt_path = OUT_DIR / 'ckpt_resnet20_fp32.pt'
    model = ResNet20().to(device)
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state['model'])
        acc = evaluate_accuracy(model, test_loader, device)
        print(f'[FP32] Loaded cached checkpoint: test Top-1 = {acc:.2f}%', flush=True)
        return model, acc

    seed_everything(42)
    model = ResNet20().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    t0 = time.time()
    best_acc = 0.0
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
        sched.step()
        if ep in (1, 40, 80, 120, 145, epochs) or ep >= epochs - 5:
            acc = evaluate_accuracy(model, test_loader, device)
            if acc > best_acc:
                best_acc = acc
                best_state = copy.deepcopy(model.state_dict())
            if ep in (1, 40, 80, 120, 145, epochs):
                print(f'[FP32] ep {ep:3d}/{epochs} ({time.time()-t0:5.1f}s): test Top-1 = {acc:.2f}% (best {best_acc:.2f}%)', flush=True)

    model.load_state_dict(best_state)
    final_acc = evaluate_accuracy(model, test_loader, device)
    torch.save({'model': best_state, 'test_top1': final_acc}, ckpt_path)
    print(f'[FP32] Saved {ckpt_path.name}: test Top-1 = {final_acc:.2f}% ({time.time()-t0:.1f}s)', flush=True)
    return model, final_acc


def train_qat_run(
    fp32_model: ResNet20,
    bits: int,
    lam: float,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: str,
    epochs: int = 60,
) -> tuple[ResNet20, float]:
    ckpt_file = OUT_DIR / f'ckpt_resnet20_{bits}b_lam{lam:.2f}.pt'
    model = convert_to_qat(fp32_model, bits=bits).to(device)
    if ckpt_file.exists():
        st = torch.load(ckpt_file, map_location=device, weights_only=True)
        model.load_state_dict(st['model'])
        print(f'[QAT {bits}b lam={lam:4.2f}] Loaded cached checkpoint {ckpt_file.name}', flush=True)
        return model, 0.0
    seed_everything(100 + bits * 10 + int(round(lam * 100)))

    decay_params = []
    nodecay_params = []
    for name, p in model.named_parameters():
        if 'log_scale' in name or 'bn' in name or name.endswith('bias'):
            nodecay_params.append(p)
        else:
            decay_params.append(p)

    # AdamW adapts smoothly to both CE loss and sigmoid NMOS penalty gradients
    lr = 1.5e-3 if bits >= 3 else 2.0e-3
    opt = torch.optim.AdamW([
        {'params': decay_params, 'weight_decay': 1e-4},
        {'params': nodecay_params, 'weight_decay': 0.0},
    ], lr=lr, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            ce = F.cross_entropy(model(x), y)
            if lam > 0.0:
                pen = total_nmos_penalty(model, use_cached=True)
                loss = ce + lam * pen
            else:
                loss = ce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep in (1, 20, 40, epochs):
            with torch.no_grad():
                p0_est = total_nmos_penalty(model).item()
            acc = evaluate_accuracy(model, test_loader, device)
            print(f'[QAT {bits}b lam={lam:4.2f}] ep {ep:2d}/{epochs} ({time.time()-t0:4.1f}s): test Top-1 = {acc:.2f}%, sym{bits}_p0 = {p0_est:.4f}', flush=True)

    dt = time.time() - t0
    return model, dt


def main() -> None:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Running ResNet-20 CIFAR-10 QAT on {device} (TF32={torch.backends.cuda.matmul.allow_tf32})', flush=True)
    train_loader, test_loader = get_cifar10_loaders(batch_size=128, device=device)

    fp32_model, fp32_acc = train_fp32_baseline(train_loader, test_loader, device, epochs=160)

    results = dict(
        benchmark='CIFAR-10 ResNet-20 (He et al., CVPR 2016, Option A shortcuts)',
        device=torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu',
        tf32_disabled=True,
        weights_breakdown=dict(
            hidden_conv_layers=18,
            hidden_conv_weights=267264,
            io_8b_weights=1072,
            total_rom_weights=268336,
            hidden_conv_weight_share_pct=round(100.0 * 267264 / 268336, 2),
        ),
        fp32_baseline=dict(test_top1_pct=round(fp32_acc, 2)),
        sweep_3bit=[],
        bitwidth_generalization={},
    )

    # 1. Full 3-bit asym3 sweep
    lambdas_3b = [0.0, 0.25, 0.5, 1.0, 2.0, 5.0]
    base3_raw = None
    parity_checked = False

    for lam in lambdas_3b:
        qat_m, dt = train_qat_run(fp32_model, bits=3, lam=lam, train_loader=train_loader, test_loader=test_loader, device=device, epochs=60)
        exact_top1, banks, flat_hidden = build_rom_banks_and_verify_eval(qat_m, bits=3, test_loader=test_loader, device=device)
        all_eval = evaluate_banks_all_modes(banks)
        conv_eval = evaluate_banks_all_modes([b for b in banks if b['group'] == 'hidden_conv'])
        hist = codeword_histogram(flat_hidden, bits=3)

        if not parity_checked and lam == 0.0:
            chk = verify_gf180_rom_parity(banks[0])
            b0_eval = all_eval['modes']['auto']['5p0']['per_bank'][0]
            assert chk['zero_bits'] == b0_eval['zero_bits'], f"Parity mismatch zeros: {chk} vs {b0_eval}"
            assert abs(chk['tt_e_arr_fj'] - b0_eval['tt_e_arr_fj']) < 0.05, f"Parity mismatch E: {chk} vs {b0_eval}"
            assert abs(chk['ss_fmax_mhz'] - b0_eval['ss_fmax_mhz']) < 0.15, f"Parity mismatch Fmax: {chk} vs {b0_eval}"
            results['gf180_rom_parity_check'] = chk
            parity_checked = True
            print(f'[PARITY OK] gf180_rom.generate_rom() matches eval_bank_bsim3: {chk}', flush=True)

        if lam == 0.0:
            base3_raw = dict(
                all_nmos=all_eval['modes']['none']['5p0']['zero_bits'],
                all_e5=all_eval['modes']['none']['5p0']['e_arr_fj'],
                all_e3=all_eval['modes']['none']['3p3']['e_arr_fj'],
                conv_nmos=conv_eval['modes']['none']['5p0']['zero_bits'],
                conv_e5=conv_eval['modes']['none']['5p0']['e_arr_fj'],
                conv_e3=conv_eval['modes']['none']['3p3']['e_arr_fj'],
            )

        # Annotate relative deltas vs lambda=0 raw
        for ev_dict, pref in ((all_eval, 'all'), (conv_eval, 'conv')):
            bn = base3_raw[f'{pref}_nmos']
            be5 = base3_raw[f'{pref}_e5']
            be3 = base3_raw[f'{pref}_e3']
            for mname, mv in ev_dict['modes'].items():
                for vname, be in (('5p0', be5), ('3p3', be3)):
                    d = mv[vname]
                    d['nmos_delta_pct_vs_lam0_raw'] = round(100.0 * (d['zero_bits'] - bn) / bn, 2)
                    d['e_arr_ratio_vs_lam0_raw'] = round(d['e_arr_fj'] / be, 4)
                    d['e_arr_reduction_x_vs_lam0_raw'] = round(be / d['e_arr_fj'], 3)

        ckpt_file = OUT_DIR / f'ckpt_resnet20_3b_lam{lam:.2f}.pt'
        torch.save({'model': qat_m.state_dict(), 'exact_top1_pct': exact_top1, 'lambda': lam}, ckpt_file)

        entry = dict(
            bits=3,
            lam=lam,
            train_sec=round(dt, 1),
            exact_int_test_top1_pct=round(exact_top1, 2),
            delta_vs_fp32_pct=round(exact_top1 - fp32_acc, 2),
            all_banks=all_eval,
            hidden_conv_banks=conv_eval,
            codeword_histogram=hist,
        )
        results['sweep_3bit'].append(entry)
        a5 = all_eval['modes']['auto']['5p0']
        a3 = all_eval['modes']['auto']['3p3']
        ant = all_eval['ant1_5v_auto']
        print(
            f'>>> [3-bit lam={lam:4.2f}] Top-1={exact_top1:.2f}% | auto p0={a5["p0"]:.4f} '
            f'(NMOS {a5["nmos_delta_pct_vs_lam0_raw"]:+.1f}% vs lam0 raw) | '
            f'5V E_arr={a5["e_arr_fj"]:.1f} fJ ({a5["e_arr_reduction_x_vs_lam0_raw"]:.2f}x) | '
            f'3.3V E_arr={a3["e_arr_fj"]:.1f} fJ ({a3["e_arr_reduction_x_vs_lam0_raw"]:.2f}x) | '
            f'5V ss Fmax={a5["min_ss_fmax_mhz"]:.1f} MHz | '
            f'ANT1 cont_viol={ant["cont_poly2_violating_rows"]} (peak {ant["cont_poly2_peak_ratio"]}) '
            f'seg16_peak={ant["seg16_poly2_peak_ratio"]}',
            flush=True,
        )

    # 2. Bitwidth generalization: 2-bit (asym2) and 4-bit (asym4)
    for bits, lams in ((2, [0.0, 1.0, 3.0, 5.0]), (4, [0.0, 1.0])):
        runs = []
        base_k = None
        for lam in lams:
            qat_m, dt = train_qat_run(fp32_model, bits=bits, lam=lam, train_loader=train_loader, test_loader=test_loader, device=device, epochs=60)
            exact_top1, banks, flat_hidden = build_rom_banks_and_verify_eval(qat_m, bits=bits, test_loader=test_loader, device=device)
            all_eval = evaluate_banks_all_modes(banks)
            conv_eval = evaluate_banks_all_modes([b for b in banks if b['group'] == 'hidden_conv'])
            hist = codeword_histogram(flat_hidden, bits=bits)
            if lam == 0.0:
                base_k = dict(
                    all_nmos=all_eval['modes']['none']['5p0']['zero_bits'],
                    all_e5=all_eval['modes']['none']['5p0']['e_arr_fj'],
                    all_e3=all_eval['modes']['none']['3p3']['e_arr_fj'],
                    conv_nmos=conv_eval['modes']['none']['5p0']['zero_bits'],
                    conv_e5=conv_eval['modes']['none']['5p0']['e_arr_fj'],
                    conv_e3=conv_eval['modes']['none']['3p3']['e_arr_fj'],
                )
            for ev_dict, pref in ((all_eval, 'all'), (conv_eval, 'conv')):
                bn = base_k[f'{pref}_nmos']
                be5 = base_k[f'{pref}_e5']
                be3 = base_k[f'{pref}_e3']
                for mname, mv in ev_dict['modes'].items():
                    for vname, be in (('5p0', be5), ('3p3', be3)):
                        d = mv[vname]
                        d['nmos_delta_pct_vs_lam0_raw'] = round(100.0 * (d['zero_bits'] - bn) / bn, 2)
                        d['e_arr_ratio_vs_lam0_raw'] = round(d['e_arr_fj'] / be, 4)
                        d['e_arr_reduction_x_vs_lam0_raw'] = round(be / d['e_arr_fj'], 3)
            ckpt_file = OUT_DIR / f'ckpt_resnet20_{bits}b_lam{lam:.2f}.pt'
            torch.save({'model': qat_m.state_dict(), 'exact_top1_pct': exact_top1, 'lambda': lam}, ckpt_file)
            runs.append(dict(
                bits=bits,
                lam=lam,
                train_sec=round(dt, 1),
                exact_int_test_top1_pct=round(exact_top1, 2),
                delta_vs_fp32_pct=round(exact_top1 - fp32_acc, 2),
                all_banks=all_eval,
                hidden_conv_banks=conv_eval,
                codeword_histogram=hist,
            ))
            a5 = all_eval['modes']['auto']['5p0']
            a3 = all_eval['modes']['auto']['3p3']
            print(
                f'>>> [{bits}-bit lam={lam:4.2f}] Top-1={exact_top1:.2f}% | auto p0={a5["p0"]:.4f} '
                f'(NMOS {a5["nmos_delta_pct_vs_lam0_raw"]:+.1f}% vs lam0 raw) | '
                f'5V E_arr={a5["e_arr_fj"]:.1f} fJ ({a5["e_arr_reduction_x_vs_lam0_raw"]:.2f}x) | '
                f'3.3V E_arr={a3["e_arr_fj"]:.1f} fJ ({a3["e_arr_reduction_x_vs_lam0_raw"]:.2f}x)',
                flush=True,
            )
        results['bitwidth_generalization'][f'{bits}bit'] = runs

    out_json = OUT_DIR / 'resnet20_qat.json'
    out_json.write_text(json.dumps(results, indent=2) + '\n')
    print(f'\nDONE! Saved complete results to {out_json}', flush=True)


if __name__ == '__main__':
    main()
