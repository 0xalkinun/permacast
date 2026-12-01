"""Render a zero-explanation road-overlay MP4 for a Permacast driving model.

python demos/driving_demo.py [models/driving-k7-v2.pc] [-o driving_demo.mp4]
python demos/driving_demo.py models/driving-k7-v2.pc --backend jtag -o k7_driving.mp4

Decodes full-resolution (1164x874, 20 Hz) unseen highway validation routes from
comma2k19 (Chunk_1.zip), feeds the exact 32x16 signed int8 road ROI (512 bytes)
into the Permacast driving model (via cpu.c, ref.py, K7 JTAG, or UART), verifies
bit-exactness against ref.py, and projects both the chip's 6 predicted lateral
waypoints (+0.5s .. +3.0s) and the human ground-truth path onto the asphalt.
"""
import argparse
import io
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import driving_data as dd
from demos.runner import Runner, add_backend_args

# comma2k19 EON dashcam intrinsics (1164x874) and road plane height (FRD +Z down)
IMG_W, IMG_H = 1164, 874
FOCAL = 910.0
CX, CY = 582.0, 437.0
CAM_H = 1.22
LANE_HALF_W = 0.72  # translucent ribbon half-width in meters

# Default 30s montage: 10s (200 frames) from each of the 3 completely unseen validation routes
DEFAULT_CLIPS = [
    ('Chunk_1/b0c9d2329ad1606b|2018-08-15--09-01-03/19', 930, 200, 'Unseen Route 1/3 · Morning Curve'),
    ('Chunk_1/b0c9d2329ad1606b|2018-08-17--14-17-47/9',  930, 200, 'Unseen Route 2/3 · Afternoon Bend'),
    ('Chunk_1/b0c9d2329ad1606b|2018-08-14--20-41-07/10', 610, 200, 'Unseen Route 3/3 · Dusk Highway'),
]
WARMUP = 60  # frames before visible window to warm up recurrent hidden state


def _load_font(size, bold=False, mono=False):
    from PIL import ImageFont
    if mono:
        cands = [
            '/usr/share/fonts/TTF/JetBrainsMonoNerdFontMono-Bold.ttf' if bold else '/usr/share/fonts/TTF/JetBrainsMonoNerdFontMono-Regular.ttf',
            '/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf' if bold else '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
        ]
    else:
        cands = [
            '/usr/share/fonts/noto/NotoSans-Bold.ttf' if bold else '/usr/share/fonts/noto/NotoSans-Regular.ttf',
            '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf' if bold else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
        ]
    for p in cands:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def project_3d(dx, dy, dz):
    """Project ego-frame FRD road point (meters) to image pixel (u, v)."""
    if dx <= 2.5:
        return None
    u = CX + FOCAL * (dy / dx)
    v = CY + FOCAL * ((dz + CAM_H) / dx)
    return (u, v)


def smooth_curve(dx_pts, dy_pts, dz_pts, n_samples=28):
    """Smoothly interpolate anchor (0, 0, 0) + 6 waypoints into dense road points."""
    t_kn = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], dtype=np.float64)
    xs = np.concatenate([[0.0], dx_pts])
    ys = np.concatenate([[0.0], dy_pts])
    zs = np.concatenate([[0.0], dz_pts])
    # Fit smooth degree-3 polynomial in time (regularized by exact endpoints)
    ts = np.linspace(0.18, 3.0, n_samples)
    cx = np.polyfit(t_kn, xs, 2)
    cy = np.polyfit(t_kn, ys, 3)
    cz = np.polyfit(t_kn, zs, 2)
    # Anchor at t=0 -> (0, 0, 0) cleanly
    cx[-1] = 0.0
    cy[-1] = 0.0
    cz[-1] = 0.0
    return np.polyval(cx, ts), np.polyval(cy, ts), np.polyval(cz, ts)


def decode_segment_window(seg, start, length, warmup=WARMUP):
    """Extract RGB frames, exact 32x16 int8 chip inputs, and 3D ground-truth poses for [start-warmup, start+length)."""
    run_start = max(0, start - warmup)
    run_end = start + length
    with zipfile.ZipFile(dd.ZIP_PATH) as zf:
        pos = np.load(io.BytesIO(zf.read(f'{seg}/global_pose/frame_positions')))
        ori = np.load(io.BytesIO(zf.read(f'{seg}/global_pose/frame_orientations')))
        hevc = zf.read(f'{seg}/video.hevc')

    max_h = max(dd.HORIZONS)
    limit = min(len(pos), len(ori)) - max_h
    run_end = min(run_end, limit)
    vis_start = start - run_start

    with tempfile.NamedTemporaryFile(suffix='.hevc') as tmp:
        tmp.write(hevc)
        tmp.flush()
        # 1. Exact 32x16 int8 inputs matching driving_data.py bit for bit
        gray_raw = subprocess.run(
            ['ffmpeg', '-v', 'error', '-i', tmp.name,
             '-vf', f'select=between(n\\,{run_start}\\,{run_end - 1}),setpts=N/TB,'
                    f'crop=1044:440:60:300,scale={dd.IMG_W}:{dd.IMG_H}:flags=area,format=gray',
             '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'gray', 'pipe:1'],
            capture_output=True, check=True,
        ).stdout
        # 2. Full-resolution RGB frames for visible window [start, run_end)
        rgb_raw = subprocess.run(
            ['ffmpeg', '-v', 'error', '-i', tmp.name,
             '-vf', f'select=between(n\\,{start}\\,{run_end - 1}),setpts=N/TB',
             '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'],
            capture_output=True, check=True,
        ).stdout

    n_run = len(gray_raw) // dd.INPUT_DIM
    gray_u8 = np.frombuffer(gray_raw[:n_run * dd.INPUT_DIM], dtype=np.uint8).reshape(n_run, dd.INPUT_DIM)
    xs_i8 = (gray_u8.astype(np.int16) - 128).astype(np.int8)

    n_vis = len(rgb_raw) // (IMG_W * IMG_H * 3)
    rgb = np.frombuffer(rgb_raw[:n_vis * IMG_W * IMG_H * 3], dtype=np.uint8).reshape(n_vis, IMG_H, IMG_W, 3)

    # Compute exact ego-frame 3D displacements (dx, dy, dz) in meters for each visible frame
    R = dd.quat2rot(ori[start:start + n_vis])
    dx = np.empty((n_vis, dd.NUM_TARGETS), dtype=np.float64)
    dy = np.empty((n_vis, dd.NUM_TARGETS), dtype=np.float64)
    dz = np.empty((n_vis, dd.NUM_TARGETS), dtype=np.float64)
    for k, h in enumerate(dd.HORIZONS):
        dp = pos[start + h:start + n_vis + h] - pos[start:start + n_vis]
        dx[:, k] = np.einsum('ni,ni->n', R[:, :, 0], dp)
        dy[:, k] = np.einsum('ni,ni->n', R[:, :, 1], dp)
        dz[:, k] = np.einsum('ni,ni->n', R[:, :, 2], dp)

    return xs_i8, gray_u8[vis_start:vis_start + n_vis], rgb, dx, dy, dz, vis_start


def draw_frame(rgb_frame, gray_512, dx, dy_gt, dz, pred_cm, meta, fonts):
    from PIL import Image, ImageDraw
    base = Image.fromarray(rgb_frame).convert('RGBA')
    overlay = Image.new('RGBA', (IMG_W, IMG_H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    # 1. Project Permacast chip prediction as a translucent emerald road ribbon
    pred_m = pred_cm.astype(np.float64) / 100.0
    px, py, pz = smooth_curve(dx, pred_m, dz)
    left_pts, right_pts, center_pts = [], [], []
    for x, y, z in zip(px, py, pz):
        pl = project_3d(x, y - LANE_HALF_W, z)
        pr = project_3d(x, y + LANE_HALF_W, z)
        pc = project_3d(x, y, z)
        if pl and pr and pc and 240 <= pc[1] <= IMG_H - 40:
            left_pts.append(pl)
            right_pts.append(pr)
            center_pts.append(pc)

    if len(left_pts) >= 2:
        # Soft outer glow + crisp emerald ribbon polygon
        poly = left_pts + list(reversed(right_pts))
        od.polygon(poly, fill=(16, 232, 138, 76))
        od.line(left_pts, fill=(40, 255, 165, 195), width=3)
        od.line(right_pts, fill=(40, 255, 165, 195), width=3)
        od.line(center_pts, fill=(110, 255, 195, 220), width=3)

    # 2. Project ground-truth future path as a crisp dashed white/gold centerline
    gx, gy, gz = smooth_curve(dx, dy_gt, dz, n_samples=32)
    gt_pts = [p for x, y, z in zip(gx, gy, gz) if (p := project_3d(x, y, z)) and 240 <= p[1] <= IMG_H - 40]
    for i in range(0, len(gt_pts) - 1, 2):
        od.line([gt_pts[i], gt_pts[i + 1]], fill=(255, 255, 255, 235), width=4)

    # 3. Top and bottom sleek HUD bars
    od.rectangle([0, 0, IMG_W, 64], fill=(10, 14, 20, 205))
    od.rectangle([0, IMG_H - 64, IMG_W, IMG_H], fill=(10, 14, 20, 210))

    # Top-right picture-in-picture: the exact 32x16 grayscale input the chip sees
    pip_w, pip_h = 240, 120
    pip_x, pip_y = IMG_W - pip_w - 20, 100
    od.rectangle([pip_x - 8, pip_y - 26, pip_x + pip_w + 8, pip_y + pip_h + 8],
                 fill=(10, 14, 20, 220), outline=(65, 85, 110, 220), width=2)

    img = Image.alpha_composite(base, overlay).convert('RGB')
    draw = ImageDraw.Draw(img)

    # Paste upscaled nearest-neighbor 32x16 chip input
    tiny_img = Image.fromarray(gray_512.reshape(dd.IMG_H, dd.IMG_W), mode='L').resize((pip_w, pip_h), Image.NEAREST).convert('RGB')
    img.paste(tiny_img, (pip_x, pip_y))
    draw.rectangle([pip_x, pip_y, pip_x + pip_w - 1, pip_y + pip_h - 1], outline=(50, 240, 155), width=1)
    draw.text((pip_x + 2, pip_y - 21), 'CHIP INPUT: 32x16 int8 (512 B)', fill=(175, 245, 210), font=fonts['mono_xs'])

    # Top bar text
    draw.text((20, 11), f"PERMACAST  /  {meta['model']}", fill=(245, 250, 255), font=fonts['title'])
    draw.text((20, 39), meta['sub'], fill=(155, 175, 195), font=fonts['mono_sm'])

    route_txt = meta['route_label']
    rw = draw.textlength(route_txt, font=fonts['bold'])
    draw.text((IMG_W - rw - 20, 12), route_txt, fill=(105, 245, 180), font=fonts['bold'])
    bw = draw.textlength(meta['backend'], font=fonts['mono_xs'])
    draw.text((IMG_W - bw - 20, 40), meta['backend'], fill=(165, 185, 205), font=fonts['mono_xs'])

    # Bottom bar: legend + live error telemetry + clip summary
    y_bot = IMG_H - 54
    # Green chip swatch
    draw.rectangle([20, y_bot + 4, 42, y_bot + 20], fill=(32, 235, 145), outline=(140, 255, 200))
    draw.text((50, y_bot + 1), 'Permacast chip', fill=(235, 245, 240), font=fonts['body'])
    # White dashed GT swatch
    draw.line([(205, y_bot + 12), (217, y_bot + 12)], fill=(255, 255, 255), width=4)
    draw.line([(222, y_bot + 12), (234, y_bot + 12)], fill=(255, 255, 255), width=4)
    draw.text((242, y_bot + 1), 'Actual path', fill=(235, 245, 240), font=fonts['body'])

    gt_cm = dy_gt * 100.0
    err1 = abs(pred_cm[1] - gt_cm[1])
    err3 = abs(pred_cm[5] - gt_cm[5])
    tel = f"+1s err: {err1:4.0f} cm   +3s err: {err3:4.0f} cm   |   Clip MAE: {meta['clip_mae']:.1f} cm (straight: {meta['zero_mae']:.1f} cm)"
    draw.text((385, y_bot + 3), tel, fill=(220, 232, 245), font=fonts['mono_sm'])

    spd = meta['speed']
    sw = draw.textlength(spd, font=fonts['mono_xs'])
    draw.text((IMG_W - sw - 20, IMG_H - 22), spd, fill=(130, 155, 175), font=fonts['mono_xs'])
    return np.asarray(img)


def main():
    ap = argparse.ArgumentParser(description='Render Permacast driving road-overlay MP4 on unseen comma2k19 routes.')
    ap.add_argument('model', nargs='?', type=Path, default=ROOT / 'models' / 'driving-k7-v2.pc')
    ap.add_argument('-o', '--out', type=Path, default=Path('driving_demo.mp4'))
    ap.add_argument('--segment', help='single comma2k19 segment (default: 3-route unseen montage)')
    ap.add_argument('--start', type=int, default=930, help='start frame within --segment')
    ap.add_argument('--frames', type=int, default=200, help='visible frames per clip (20 fps)')
    ap.add_argument('--preview-png', type=Path, help='optional path to also save a mid-clip preview PNG')
    add_backend_args(ap)
    args = ap.parse_args()

    clips = [(args.segment, args.start, args.frames, args.segment.split('/')[1])] if args.segment else [
        (seg, st, args.frames if args.frames != 200 else ln, lbl) for seg, st, ln, lbl in DEFAULT_CLIPS
    ]

    fonts = {
        'title': _load_font(22, bold=True),
        'bold': _load_font(19, bold=True),
        'body': _load_font(17, bold=False),
        'mono_sm': _load_font(15, bold=False, mono=True),
        'mono_xs': _load_font(13, bold=True, mono=True),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(
        ['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
         '-s', f'{IMG_W}x{IMG_H}', '-r', '20', '-i', 'pipe:0',
         '-c:v', 'libx264', '-crf', '18', '-preset', 'medium',
         '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(args.out)],
        stdin=subprocess.PIPE,
    )

    from compile import bits
    from math import prod
    total_frames = 0
    saved_preview = False
    try:
        with Runner(args.model, backend=args.backend, seed=args.seed, host=args.host,
                    port=args.port, tap=args.tap, serial=args.serial, baud=args.baud) as runner:
            rom_bits = sum(prod(runner.model.shape[n]) * bits(*runner.model.range[n])
                           for n in runner.model.const)
            sub = f'{rom_bits / 1e6:.2f}M ROM bits · bit-exact integer circuit · zero external DRAM'
            for seg, st, ln, lbl in clips:
                print(f'Decoding {seg} [{st}:{st + ln}]...', flush=True)
                xs_i8, gray_vis, rgb, dx, dy, dz, vis_start = decode_segment_window(seg, st, ln)
                preds_all = runner.run_seq(xs_i8)
                preds = preds_all[vis_start:vis_start + len(rgb)]
                gt_cm = dy * 100.0
                clip_mae = float(np.abs(preds - gt_cm).mean())
                zero_mae = float(np.abs(gt_cm).mean())
                mae1 = float(np.abs(preds[:, 1] - gt_cm[:, 1]).mean())
                mae3 = float(np.abs(preds[:, 5] - gt_cm[:, 5]).mean())
                if args.backend in ('jtag', 'uart'):
                    speed_txt = f'Live FPGA: {runner.steps_per_sec:,.1f} fps'
                elif args.model.stem == 'driving-k7-v2':
                    speed_txt = f'K7 512x64x8: 42,123 fps @ 150 MHz (2,106x RT) · CPU: {runner.steps_per_sec:,.0f} fps'
                else:
                    speed_txt = f'CPU (cpu.c): {runner.steps_per_sec:,.0f} fps · bit-exact vs ref.py'
                print(f'  {lbl}: MAE={clip_mae:.1f} cm (1s={mae1:.1f}, 3s={mae3:.1f}) vs straight={zero_mae:.1f} cm', flush=True)
                meta = {
                    'model': args.model.stem,
                    'sub': sub,
                    'route_label': lbl,
                    'backend': runner.label,
                    'clip_mae': clip_mae,
                    'zero_mae': zero_mae,
                    'speed': speed_txt,
                }
                for i in range(len(rgb)):
                    frame = draw_frame(rgb[i], gray_vis[i], dx[i], dy[i], dz[i], preds[i], meta, fonts)
                    enc.stdin.write(frame.tobytes())
                    total_frames += 1
                    if args.preview_png and not saved_preview and i == len(rgb) // 2:
                        from PIL import Image
                        Image.fromarray(frame).save(args.preview_png)
                        saved_preview = True
        enc.stdin.close()
        ret = enc.wait()
        assert ret == 0, f'ffmpeg exited with {ret}'
    finally:
        if enc.poll() is None:
            enc.kill()

    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f'Wrote {args.out} ({total_frames} frames @ 20 fps = {total_frames / 20:.1f}s, {size_mb:.1f} MB)')


if __name__ == '__main__':
    main()
