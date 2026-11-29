"""Prepare the canonical driving dataset from comma.ai comma2k19 (Chunk 1).

python driving_data.py    writes data/driving-train.bin and data/driving-valid.bin

Decodes real 20 Hz road-facing dashcam video (1164x874 HEVC) from comma2k19,
crops the road ROI (1044x440 at x=60, y=300), area-downsamples to 32x16 signed
int8 grayscale (512 inputs in [-128, 127]), and pairs each frame with its exact
ground-truth future ego-frame lateral path (in centimeters, FRD +Y = right) at
6 lookahead horizons: +0.5s, +1.0s, +1.5s, +2.0s, +2.5s, +3.0s (10..60 frames).

Segments are grouped into contiguous 100-frame (5-second) clips and split
strictly by driving route (18 train routes vs. 3 held-out unseen routes) so
there is zero route/frame leakage between train and valid.

Binary record layout (524 bytes/frame, 100 frames/clip):
  - bytes   0..511 : 512 signed int8 road pixels (row-major 16x32, pixel - 128)
  - bytes 512..523 : 6 little-endian int16 future lateral waypoints in cm
"""
import hashlib
import io
import subprocess
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / 'data'
ZIP_PATH = DATA / 'comma2k19_raw' / 'raw_data' / 'Chunk_1.zip'
URL = 'https://huggingface.co/datasets/commaai/comma2k19/resolve/main/raw_data/Chunk_1.zip'

IMG_W, IMG_H = 32, 16
INPUT_DIM = IMG_W * IMG_H  # 512
HORIZONS = (10, 20, 30, 40, 50, 60)  # +0.5s .. +3.0s at 20 Hz
NUM_TARGETS = len(HORIZONS)          # 6
CLIP_LEN = 100                       # 5.0 seconds per contiguous clip
MAX_CM = 1500                        # clamp lateral path to +/- 15.0 m
FRAME_DTYPE = np.dtype([('x', np.int8, INPUT_DIM), ('y', '<i2', NUM_TARGETS)])
FRAME_BYTES = FRAME_DTYPE.itemsize   # 524 bytes

# 3 unseen routes held out for validation (mix of daytime & evening highway drives)
VALID_ROUTES = frozenset({
    'b0c9d2329ad1606b|2018-08-14--20-41-07',
    'b0c9d2329ad1606b|2018-08-15--09-01-03',
    'b0c9d2329ad1606b|2018-08-17--14-17-47',
})
SHA256 = {
    'train': '1985f38c9ae98b163a5f53906f81d4b68cb5952b8097f965d0179746ee35797a',
    'valid': 'a41933359602149e87f3879278e2403da5879e0e5c98bab3843d68d7bc197edb',
}


def quat2rot(q):
    """Hamilton quaternion [w, x, y, z] -> rotation matrix (..., 3, 3)."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - z * w)
    R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w)
    R[..., 2, 1] = 2 * (y * z + x * w)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def _process_segment(seg):
    """Extract contiguous 100-frame clips from one comma2k19 segment inside Chunk_1.zip."""
    with zipfile.ZipFile(ZIP_PATH) as zf:
        try:
            pos = np.load(io.BytesIO(zf.read(f'{seg}/global_pose/frame_positions')))
            ori = np.load(io.BytesIO(zf.read(f'{seg}/global_pose/frame_orientations')))
            hevc = zf.read(f'{seg}/video.hevc')
        except KeyError:
            return seg, b''

    with tempfile.NamedTemporaryFile(suffix='.hevc') as tmp:
        tmp.write(hevc)
        tmp.flush()
        proc = subprocess.run(
            ['ffmpeg', '-v', 'error', '-i', tmp.name,
             '-vf', f'crop=1044:440:60:300,scale={IMG_W}:{IMG_H}:flags=area,format=gray',
             '-f', 'rawvideo', '-pix_fmt', 'gray', 'pipe:1'],
            capture_output=True, check=True,
        )
    raw = proc.stdout
    n_vid = len(raw) // INPUT_DIM
    n = min(n_vid, len(pos), len(ori))
    max_h = max(HORIZONS)
    if n < CLIP_LEN + max_h:
        return seg, b''

    frames = np.frombuffer(raw[:n * INPUT_DIM], dtype=np.uint8).reshape(n, INPUT_DIM)
    frames_i8 = (frames.astype(np.int16) - 128).astype(np.int8)

    # Rotate ECEF displacement into ego FRD frame (R.T maps ECEF -> local FRD, verified +X forward).
    R = quat2rot(ori[:n])
    m = n - max_h
    targets = np.empty((m, NUM_TARGETS), dtype=np.float64)
    for k, h in enumerate(HORIZONS):
        dp = pos[h:h + m] - pos[:m]
        # Local Y component is dot(R[:, :, 1], dp)
        targets[:, k] = np.einsum('ni,ni->n', R[:m, :, 1], dp) * 100.0  # meters -> cm

    if not np.isfinite(targets).all():
        return seg, b''

    n_clips = m // CLIP_LEN
    usable = n_clips * CLIP_LEN
    recs = np.empty(usable, dtype=FRAME_DTYPE)
    recs['x'] = frames_i8[:usable]
    recs['y'] = np.clip(np.rint(targets[:usable]), -MAX_CM, MAX_CM).astype('<i2')
    return seg, recs.tobytes()


def load_clips(path):
    """Load driving-{train,valid}.bin as (x[N_clips, 100, 512] int8, y[N_clips, 100, 6] int16)."""
    recs = np.frombuffer(Path(path).read_bytes(), dtype=FRAME_DTYPE).reshape(-1, CLIP_LEN)
    return recs['x'].copy(), recs['y'].copy()


def build_dataset():
    DATA.mkdir(exist_ok=True)
    if not ZIP_PATH.exists():
        import urllib.request
        ZIP_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, ZIP_PATH)

    with zipfile.ZipFile(ZIP_PATH) as zf:
        segs = sorted({'/'.join(n.split('/')[:3]) for n in zf.namelist() if n.endswith('video.hevc')})

    print(f'Decoding {len(segs)} comma2k19 segments in parallel...', flush=True)
    train_chunks, valid_chunks = [], []
    with ProcessPoolExecutor() as pool:
        for i, (seg, blob) in enumerate(pool.map(_process_segment, segs), 1):
            if not blob:
                continue
            route = seg.split('/')[1]
            (valid_chunks if route in VALID_ROUTES else train_chunks).append(blob)
            if i % 25 == 0 or i == len(segs):
                print(f'  {i:3d}/{len(segs)} segments decoded', flush=True)

    train_bytes = b''.join(train_chunks)
    valid_bytes = b''.join(valid_chunks)
    (DATA / 'driving-train.bin').write_bytes(train_bytes)
    (DATA / 'driving-valid.bin').write_bytes(valid_bytes)

    for name, b in (('train', train_bytes), ('valid', valid_bytes)):
        recs = np.frombuffer(b, dtype=FRAME_DTYPE).reshape(-1, CLIP_LEN)
        sha = hashlib.sha256(b).hexdigest()
        zero_mae = float(np.abs(recs['y']).mean())
        print(f'driving-{name}.bin: {len(recs):,} clips ({len(recs)*CLIP_LEN:,} frames), '
              f'{len(b):,} bytes, zero-steer MAE={zero_mae:.1f} cm, SHA-256={sha}')


if __name__ == '__main__':
    build_dataset()
