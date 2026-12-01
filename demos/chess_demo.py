"""Interactive zero-search chess CLI, Stockfish match runner, and MP4 replay renderer.

Examples (run with a Python that has python-chess, e.g. .venv/bin/python):
  # Play against chess-k7 in your terminal (CPU now, or --backend jtag on K7 day 1):
  .venv/bin/python demos/chess_demo.py models/chess-k7.pc --play --color white

  # Play Stockfish 19 Elo 1700, print live moves, and save the best game as PGN:
  .venv/bin/python demos/chess_demo.py models/chess-k7.pc --vs-stockfish /path/to/stockfish --elo 1700 --games 20 --save-pgn out/chess-k7.pgn

  # Replay a PGN in the terminal, or render a zero-explanation 720p MP4 replay:
  .venv/bin/python demos/chess_demo.py models/chess-k7.pc --replay out/chess-k7.pgn --render-mp4 out/chess-k7-demo.mp4
"""
import argparse
import io
import math
import random
import subprocess
import sys
import time
from math import prod
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chess_data as cd
from compile import bits
from demos.runner import Runner, add_backend_args

try:
    import chess
    import chess.engine
    import chess.pgn
except ImportError:
    sys.exit('python-chess is required for demos/chess_demo.py (try: .venv/bin/python demos/chess_demo.py ...)')

UNI_PIECES = {
    'K': '♔', 'Q': '♕', 'R': '♖', 'B': '♗', 'N': '♘', 'P': '♙',
    'k': '♚', 'q': '♛', 'r': '♜', 'b': '♝', 'n': '♞', 'p': '♟',
}
# Solid filled glyphs render cleaner on colored video squares (we color White vs Black explicitly).
SOLID_PIECES = {
    'K': '♚', 'Q': '♛', 'R': '♜', 'B': '♝', 'N': '♞', 'P': '♟',
    'k': '♚', 'q': '♛', 'r': '♜', 'b': '♝', 'n': '♞', 'p': '♟',
}


def pick_chip_move(runner, score_model, board):
    """Query the Permacast chess chip (1 step = 1 move, zero tree search).

    Returns (move, raw_legal, raw_uci, top5_list, latency_ms) where top5_list is
    [(san_or_uci, prob_pct, is_legal), ...] derived from exact integer logits y.
    """
    fen = board.fen()
    sq, _, _, black = cd.parse_fen(fen)
    x = cd.encode_fen(fen)
    legal_map = {m.uci(): m for m in board.legal_moves}

    t0 = time.perf_counter()
    out = runner.step_vec(x)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    # Exact integer scores y (for top-5 readout and legal-move fallback if raw argmax is illegal)
    scores = score_model.step(x) if score_model is not None else np.asarray(out, dtype=np.int64)
    if runner.out_len == 1:
        top_id = int(out[0])
        if score_model is not None:
            assert top_id == int(np.argmax(scores)), f'argmax mismatch: {top_id} != {int(np.argmax(scores))}'
    else:
        top_id = int(np.argmax(scores))

    raw_uci = cd.id_to_uci(top_id, black, sq)
    raw_legal = raw_uci in legal_map
    if raw_legal:
        chosen = legal_map[raw_uci]
    else:
        chosen = max(legal_map.values(), key=lambda m: int(scores[cd.uci_to_id(m.uci(), black)]))

    # Softmax probabilities over exact integer logits (SCALE = 256) for top-5 intuition display
    s_f = scores.astype(np.float64) / 256.0
    s_f -= s_f.max()
    probs = np.exp(s_f)
    probs /= probs.sum()
    top_ids = np.argsort(scores)[-5:][::-1]
    top5 = []
    for mid in top_ids:
        u = cd.id_to_uci(int(mid), black, sq)
        is_leg = u in legal_map
        lbl = board.san(legal_map[u]) if is_leg else f'{u}*'
        top5.append((lbl, float(probs[int(mid)] * 100.0), is_leg))
    return chosen, raw_legal, raw_uci, top5, dt_ms


def render_ansi_board(board, last_move=None, flip=False):
    """Render a crisp ANSI-colored Unicode chess board for the terminal."""
    ranks = range(8) if flip else range(7, -1, -1)
    files = range(7, -1, -1) if flip else range(8)
    hl = {last_move.from_square, last_move.to_square} if last_move else set()
    lines = []
    for r in ranks:
        row = [f'\033[90m{r + 1}\033[0m ']
        for f in files:
            sq = chess.square(f, r)
            light = (r + f) % 2 == 1
            if sq in hl:
                bg = '\033[48;5;65m' if light else '\033[48;5;29m'
            else:
                bg = '\033[48;5;250m' if light else '\033[48;5;240m'
            p = board.piece_at(sq)
            if p is None:
                cell = '   '
            else:
                fg = '\033[97;1m' if p.color == chess.WHITE else '\033[30;1m'
                cell = f' {UNI_PIECES[p.symbol()]} '
                cell = f'{fg}{cell}'
            row.append(f'{bg}{cell}\033[0m')
        lines.append(''.join(row))
    hdr = '   ' + ''.join(f' {cd.FILES[f]} ' for f in files)
    lines.append(f'\033[90m{hdr}\033[0m')
    return '\n'.join(lines)


def play_interactive(runner, score_model, human_white=True):
    board = chess.Board()
    last_move = None
    raw_ok = raw_tot = 0
    print(f'\n=== Permacast Zero-Search Chess ({runner.model_path.stem} · {runner.label}) ===')
    print(f'You play {"White" if human_white else "Black"}. Enter moves in SAN (e4, Nf3, O-O) or UCI (e2e4), or "quit".\n')

    while not board.is_game_over(claim_draw=True):
        print(render_ansi_board(board, last_move, flip=not human_white))
        human_turn = (board.turn == chess.WHITE) == human_white
        if human_turn:
            while True:
                try:
                    raw = input(f'\nMove {board.fullmove_number} ({"White" if board.turn else "Black"}) > ').strip()
                except (EOFError, KeyboardInterrupt):
                    print('\nGoodbye.')
                    return
                if raw.lower() in ('q', 'quit', 'exit'):
                    return
                try:
                    mv = board.parse_san(raw)
                except ValueError:
                    try:
                        mv = chess.Move.from_uci(raw)
                        if mv not in board.legal_moves:
                            raise ValueError
                    except ValueError:
                        print('Illegal move. Legal:', ', '.join(board.san(m) for m in list(board.legal_moves)[:16]))
                        continue
                board.push(mv)
                last_move = mv
                break
        else:
            mv, ok, raw_uci, top5, dt_ms = pick_chip_move(runner, score_model, board)
            san = board.san(mv)
            raw_ok += int(ok)
            raw_tot += 1
            board.push(mv)
            last_move = mv
            tag = 'raw legal ✓' if ok else f'fallback (raw={raw_uci})'
            t5 = ', '.join(f'{lbl} {p:.0f}%' for lbl, p, _ in top5[:4])
            print(f'\nChip plays \033[92;1m{san}\033[0m  [{tag} · {dt_ms:.1f} ms · raw_legal={raw_ok}/{raw_tot}]')
            print(f'  Top-4 logits: {t5}\n')

    print(render_ansi_board(board, last_move, flip=not human_white))
    print(f'\nGame over: {board.result(claim_draw=True)} ({board.outcome(claim_draw=True).termination.name})')


def play_vs_stockfish(runner, score_model, sf_path, elo=1700, games=20, move_time=0.02,
                      seed=0, save_pgn=None, quiet=False):
    engine = chess.engine.SimpleEngine.popen_uci(str(sf_path))
    if elo is not None:
        engine.configure({'UCI_LimitStrength': True, 'UCI_Elo': elo})
    rng = random.Random(seed)
    wins = draws = losses = 0
    raw_ok_all = raw_tot_all = 0
    best_game = None  # (priority, pgn_game, info_dict)

    try:
        for g in range(games):
            board = chess.Board()
            # 4-ply random opening book for diverse real games (matches GOLF.md eval)
            for _ in range(4):
                if board.is_game_over():
                    break
                board.push(rng.choice(list(board.legal_moves)))
            chip_white = (g % 2 == 0)
            raw_ok = raw_tot = 0
            while not board.is_game_over(claim_draw=True) and len(board.move_stack) < 200:
                if (board.turn == chess.WHITE) == chip_white:
                    mv, ok, _, _, _ = pick_chip_move(runner, score_model, board)
                    raw_ok += int(ok)
                    raw_tot += 1
                    board.push(mv)
                else:
                    board.push(engine.play(board, chess.engine.Limit(time=move_time)).move)
            raw_ok_all += raw_ok
            raw_tot_all += raw_tot
            res = board.result(claim_draw=True)
            won = (res == '1-0' and chip_white) or (res == '0-1' and not chip_white)
            lost = (res == '1-0' and not chip_white) or (res == '0-1' and chip_white)
            if won:
                wins += 1
                outcome = 'WIN'
                prio = (2, -len(board.move_stack), raw_ok / max(raw_tot, 1))
            elif lost:
                losses += 1
                outcome = 'LOSS'
                prio = (0, len(board.move_stack), 0)
            else:
                draws += 1
                outcome = 'DRAW'
                prio = (1, raw_ok / max(raw_tot, 1), -abs(len(board.move_stack) - 90))

            if not quiet:
                print(f'game {g + 1:2d}/{games}: {outcome:4s} ({res:7s})  '
                      f'chip={"White" if chip_white else "Black"}  plies={len(board.move_stack):3d}  '
                      f'raw_legal={raw_ok}/{raw_tot} ({100 * raw_ok / max(raw_tot, 1):.0f}%)', flush=True)

            if best_game is None or prio > best_game[0]:
                pgn = chess.pgn.Game.from_board(board)
                chip_name = f'Permacast {runner.model_path.stem}'
                sf_name = f'Stockfish 19 (Elo {elo})' if elo else 'Stockfish 19'
                pgn.headers['Event'] = f'Permacast Zero-Search vs {sf_name}'
                pgn.headers['White'] = chip_name if chip_white else sf_name
                pgn.headers['Black'] = sf_name if chip_white else chip_name
                pgn.headers['Result'] = res
                pgn.headers['ChipSide'] = 'White' if chip_white else 'Black'
                pgn.headers['ChipRawLegal'] = f'{raw_ok}/{raw_tot}'
                best_game = (prio, pgn, {'outcome': outcome, 'plies': len(board.move_stack)})
    finally:
        engine.quit()

    pct = 100.0 * raw_ok_all / max(raw_tot_all, 1)
    print(f'\nMatch vs Stockfish 19 (Elo {elo}): {wins}W-{draws}D-{losses}L  '
          f'(raw legal {raw_ok_all}/{raw_tot_all} = {pct:.1f}%)', flush=True)
    if save_pgn and best_game is not None:
        save_pgn.parent.mkdir(parents=True, exist_ok=True)
        save_pgn.write_text(str(best_game[1]) + '\n')
        print(f'Saved best game ({best_game[2]["outcome"]}, {best_game[2]["plies"]} plies) to {save_pgn}', flush=True)


def _import_pil():
    try:
        from PIL import Image, ImageDraw, ImageFont
        return Image, ImageDraw, ImageFont
    except ImportError:
        import site
        ver = f'python{sys.version_info.major}.{sys.version_info.minor}'
        for cand in (site.getusersitepackages(), f'/usr/lib/{ver}/site-packages', f'/usr/lib/{ver}/dist-packages'):
            if cand and Path(cand).exists() and cand not in sys.path:
                sys.path.append(cand)
        from PIL import Image, ImageDraw, ImageFont
        return Image, ImageDraw, ImageFont


def _load_fonts(ImageFont):
    def pick(cands, size):
        for p in cands:
            if Path(p).exists():
                return ImageFont.truetype(p, size)
        return ImageFont.load_default()

    sans_b = ['/usr/share/fonts/noto/NotoSans-Bold.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf']
    sans_r = ['/usr/share/fonts/noto/NotoSans-Regular.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']
    mono_b = ['/usr/share/fonts/TTF/JetBrainsMonoNerdFontMono-Bold.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf']
    mono_r = ['/usr/share/fonts/TTF/JetBrainsMonoNerdFontMono-Regular.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf']
    chess_f = ['/usr/share/fonts/noto/NotoSansSymbols2-Regular.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']
    return {
        'title': pick(sans_b, 26),
        'h2': pick(sans_b, 19),
        'body': pick(sans_r, 16),
        'mono_b': pick(mono_b, 16),
        'mono': pick(mono_r, 14),
        'mono_xs': pick(mono_r, 12),
        'piece': pick(chess_f, 58),
    }


def render_pgn_mp4(runner, score_model, pgn_path, out_mp4, sf_path=None, preview_png=None,
                   fps=20, hold_sec=0.55):
    """Render a zero-explanation 1280x720 H.264 MP4 replay of a saved PGN game."""
    Image, ImageDraw, ImageFont = _import_pil()
    fonts = _load_fonts(ImageFont)

    game = chess.pgn.read_game(io.StringIO(Path(pgn_path).read_text()))
    assert game is not None, f'Could not read PGN from {pgn_path}'
    white_name = game.headers.get('White', 'White')
    black_name = game.headers.get('Black', 'Black')
    result = game.headers.get('Result', '*')
    chip_side = game.headers.get('ChipSide', 'White' if 'Permacast' in white_name else 'Black')
    chip_white = (chip_side.lower() == 'white')

    rom_bits = sum(prod(runner.model.shape[n]) * bits(*runner.model.range[n]) for n in runner.model.const)
    moves = list(game.mainline_moves())

    # Optionally compute Stockfish centipawn evaluation per ply for the live eval bar
    engine = chess.engine.SimpleEngine.popen_uci(str(sf_path)) if sf_path and Path(sf_path).exists() else None

    W, H = 1280, 720
    SQ = 76
    BOARD_PX = SQ * 8  # 608
    BX, BY = 60, 56
    BAR_X, BAR_W = 24, 22
    PX = BX + BOARD_PX + 36  # right panel x = 704
    PW = W - PX - 28         # right panel width = 548

    def draw_board_frame(board, last_move, last_is_chip, chip_info, san_history, eval_cp, status_badge):
        img = Image.new('RGB', (W, H), (14, 18, 24))
        draw = ImageDraw.Draw(img)

        # 1. Vertical Stockfish eval bar (matches board orientation: bottom player fills from bottom)
        draw.rectangle([BAR_X, BY, BAR_X + BAR_W, BY + BOARD_PX], fill=(38, 44, 54), outline=(70, 82, 98))
        white_frac = 1.0 / (1.0 + math.exp(-max(-1000, min(1000, eval_cp)) / 260.0))
        if chip_white:
            split_y = BY + int(round((1.0 - white_frac) * BOARD_PX))
            draw.rectangle([BAR_X + 1, split_y, BAR_X + BAR_W - 1, BY + BOARD_PX - 1], fill=(235, 240, 246))
        else:
            split_y = BY + int(round(white_frac * BOARD_PX))
            draw.rectangle([BAR_X + 1, BY + 1, BAR_X + BAR_W - 1, split_y], fill=(235, 240, 246))
        draw.line([(BAR_X, BY + BOARD_PX // 2), (BAR_X + BAR_W, BY + BOARD_PX // 2)], fill=(100, 115, 130), width=1)

        # 2. Chess board (8x8)
        hl = {last_move.from_square, last_move.to_square} if last_move else set()
        for r in range(8):
            for f in range(8):
                vr = (7 - r) if chip_white else r
                vf = f if chip_white else (7 - f)
                x0, y0 = BX + vf * SQ, BY + vr * SQ
                sq = chess.square(f, r)
                light = (r + f) % 2 == 1
                if sq in hl:
                    if last_is_chip:
                        col = (72, 186, 128) if light else (44, 138, 92)
                    else:
                        col = (212, 186, 98) if light else (168, 142, 62)
                else:
                    col = (224, 228, 232) if light else (112, 128, 146)
                draw.rectangle([x0, y0, x0 + SQ - 1, y0 + SQ - 1], fill=col)

                p = board.piece_at(sq)
                if p is not None:
                    glyph = SOLID_PIECES[p.symbol()]
                    bbox = draw.textbbox((0, 0), glyph, font=fonts['piece'])
                    gw, gh = bbox[2] - bbox[0], bbox[3] - bbox[1]
                    tx = x0 + (SQ - gw) // 2 - bbox[0]
                    ty = y0 + (SQ - gh) // 2 - bbox[1] - 2
                    if p.color == chess.WHITE:
                        # Crisp dark outline + bright white fill
                        for ox, oy in ((-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1), (-1, 1), (1, -1)):
                            draw.text((tx + ox, ty + oy), glyph, fill=(22, 26, 32), font=fonts['piece'])
                        draw.text((tx, ty), glyph, fill=(252, 252, 255), font=fonts['piece'])
                    else:
                        for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            draw.text((tx + ox, ty + oy), glyph, fill=(235, 240, 245), font=fonts['piece'])
                        draw.text((tx, ty), glyph, fill=(18, 22, 28), font=fonts['piece'])

        draw.rectangle([BX - 1, BY - 1, BX + BOARD_PX, BY + BOARD_PX], outline=(75, 90, 110), width=2)
        # Board coordinates + player names
        for idx in range(8):
            r_lbl = str(8 - idx) if chip_white else str(idx + 1)
            f_lbl = cd.FILES[idx] if chip_white else cd.FILES[7 - idx]
            draw.text((BX - 15, BY + idx * SQ + SQ // 2 - 7), r_lbl, fill=(130, 145, 165), font=fonts['mono_xs'])
            draw.text((BX + idx * SQ + SQ // 2 - 4, BY + BOARD_PX + 6), f_lbl, fill=(130, 145, 165), font=fonts['mono_xs'])

        top_player = black_name if chip_white else white_name
        bot_player = white_name if chip_white else black_name
        top_fill = (35, 42, 52) if chip_white else (238, 242, 248)
        bot_fill = (238, 242, 248) if chip_white else (35, 42, 52)
        draw.ellipse([BX, 29, BX + 14, 43], fill=top_fill, outline=(140, 155, 175), width=2)
        draw.text((BX + 22, 24), top_player, fill=(195, 208, 224), font=fonts['h2'])
        draw.ellipse([BX, BY + BOARD_PX + 29, BX + 14, BY + BOARD_PX + 43], fill=bot_fill, outline=(95, 242, 175), width=2)
        draw.text((BX + 22, BY + BOARD_PX + 24), bot_player, fill=(95, 242, 175), font=fonts['h2'])

        # 3. Right telemetry panel
        draw.text((PX, 24), f'PERMACAST  /  {runner.model_path.stem}', fill=(245, 250, 255), font=fonts['title'])
        draw.text((PX, 56), f'{rom_bits / 1e6:.2f}M ROM bits · bit-exact integer circuit · ZERO TREE SEARCH',
                  fill=(145, 168, 190), font=fonts['mono'])
        draw.text((PX, 78), f'1 forward pass = 1 move · {runner.label}', fill=(115, 140, 165), font=fonts['mono_xs'])

        # Status / matchup pill
        draw.rounded_rectangle([PX, 106, PX + PW, 152], radius=8, fill=(22, 30, 40), outline=(52, 68, 88), width=1)
        draw.text((PX + 14, 118), status_badge, fill=(105, 245, 180), font=fonts['mono_b'])

        # Chip top-5 intuition card
        draw.rounded_rectangle([PX, 168, PX + PW, 368], radius=8, fill=(20, 26, 35), outline=(48, 62, 80), width=1)
        draw.text((PX + 14, 180), 'CHIP MOVE INTUITION (1-STEP INTEGER LOGITS)', fill=(165, 185, 208), font=fonts['mono_xs'])
        if chip_info:
            san_c, raw_leg, raw_u, top5, raw_ok, raw_tot = chip_info
            leg_txt = f'Played {san_c}  ·  Raw top-1 legal ✓ ({raw_ok}/{raw_tot})' if raw_leg else f'Played {san_c}  ·  Fallback (raw={raw_u}, {raw_ok}/{raw_tot})'
            draw.text((PX + 14, 202), leg_txt, fill=(95, 242, 175) if raw_leg else (245, 200, 95), font=fonts['mono_b'])
            for k, (lbl, prob, is_leg) in enumerate(top5[:5]):
                ry = 234 + k * 25
                draw.text((PX + 14, ry), f'{k + 1}. {lbl:7s}', fill=(235, 242, 250) if is_leg else (150, 130, 130), font=fonts['mono'])
                bx0, bw_max = PX + 125, PW - 205
                draw.rectangle([bx0, ry + 3, bx0 + bw_max, ry + 15], fill=(32, 40, 52))
                fill_w = max(2, int(bw_max * min(1.0, prob / 100.0)))
                bar_col = (40, 228, 142) if k == 0 and is_leg else (78, 150, 215) if is_leg else (180, 90, 90)
                draw.rectangle([bx0, ry + 3, bx0 + fill_w, ry + 15], fill=bar_col)
                draw.text((bx0 + bw_max + 10, ry), f'{prob:5.1f}%', fill=(185, 200, 218), font=fonts['mono'])
        else:
            draw.text((PX + 14, 215), 'Opening book position (4-ply start)', fill=(140, 158, 178), font=fonts['mono'])

        # Scrolling SAN move history card
        draw.rounded_rectangle([PX, 384, PX + PW, 646], radius=8, fill=(20, 26, 35), outline=(48, 62, 80), width=1)
        draw.text((PX + 14, 396), f'GAME MOVES  ({len(san_history)} plies)', fill=(165, 185, 208), font=fonts['mono_xs'])
        pairs = []
        for i in range(0, len(san_history), 2):
            w_m = san_history[i]
            b_m = san_history[i + 1] if i + 1 < len(san_history) else ''
            pairs.append(f'{i // 2 + 1:2d}. {w_m:7s} {b_m:7s}')
        # Show latest 22 move pairs in 2 neat columns
        shown = pairs[-22:]
        for idx, txt in enumerate(shown):
            col_i, row_i = divmod(idx, 11)
            mx = PX + 16 + col_i * (PW // 2 - 8)
            my = 420 + row_i * 20
            is_last = (idx == len(shown) - 1)
            draw.text((mx, my), txt, fill=(245, 250, 255) if is_last else (180, 194, 210), font=fonts['mono'])

        # Footer speed & honesty line
        if runner.model_path.stem == 'chess-k7':
            draw.text((PX, 666), 'K7 512x64x8: 48,670 moves/s @ 150 MHz (20.5 us/move) · zero DRAM',
                      fill=(130, 152, 174), font=fonts['mono_xs'])
            draw.text((PX, 686), '40-game Elo benchmark: 1W-11D-28L vs SF-19 1700 · 38W-2D-0L vs random',
                      fill=(110, 130, 150), font=fonts['mono_xs'])
        else:
            draw.text((PX, 666), 'Standalone SPEC.md integer circuit · zero tree search · zero external DRAM',
                      fill=(130, 152, 174), font=fonts['mono_xs'])
            draw.text((PX, 686), 'Verified bit-exact against ref.py · see BENCH.md & GOLF.md for benchmarks',
                      fill=(110, 130, 150), font=fonts['mono_xs'])
        return np.asarray(img)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(
        ['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
         '-s', f'{W}x{H}', '-r', str(fps), '-i', 'pipe:0',
         '-c:v', 'libx264', '-crf', '18', '-preset', 'medium',
         '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out_mp4)],
        stdin=subprocess.PIPE,
    )

    hold_frames = max(1, int(round(fps * hold_sec)))
    board = game.board()
    san_history = []
    chip_info = None
    raw_ok = raw_tot = 0
    eval_cp = 0
    total_frames = 0
    preview_done = False

    try:
        # Initial frame
        f0 = draw_board_frame(board, None, False, None, san_history, 0, f'{white_name} vs {black_name}')
        for _ in range(fps):
            enc.stdin.write(f0.tobytes())
            total_frames += 1

        for ply, mv in enumerate(moves):
            is_chip = ((board.turn == chess.WHITE) == chip_white) and (ply >= 4)
            san = board.san(mv)
            if is_chip:
                # Re-verify chip intuition & bit-exact step on every chip turn!
                chosen, ok, raw_u, top5, _ = pick_chip_move(runner, score_model, board)
                raw_ok += int(ok)
                raw_tot += 1
                chip_info = (san, ok, raw_u, top5, raw_ok, raw_tot)
            board.push(mv)
            san_history.append(san)

            if engine is not None:
                info = engine.analyse(board, chess.engine.Limit(depth=10))
                sc = info['score'].white()
                eval_cp = sc.score(mate_score=1000)

            move_num = (ply // 2) + 1
            who = 'Permacast chip' if is_chip else ('Opening book' if ply < 4 else 'Stockfish 19')
            badge = f'Move {move_num} · {who}: {san}  |  Eval: {eval_cp / 100:+.2f}'
            if ply == len(moves) - 1:
                badge = f'FINAL: {result}  ·  {len(moves)} plies  ·  Raw legal {raw_ok}/{raw_tot}'

            frame = draw_board_frame(board, mv, is_chip, chip_info, san_history, eval_cp, badge)
            n_rep = fps * 3 if ply == len(moves) - 1 else (hold_frames if ply >= 4 else max(2, hold_frames // 2))
            for _ in range(n_rep):
                enc.stdin.write(frame.tobytes())
                total_frames += 1
            if preview_png and not preview_done and ply >= max(20, len(moves) // 2) and is_chip:
                Image.fromarray(frame).save(preview_png)
                preview_done = True

        enc.stdin.close()
        ret = enc.wait()
        assert ret == 0, f'ffmpeg exited with {ret}'
    finally:
        if engine is not None:
            engine.quit()
        if enc.poll() is None:
            enc.kill()

    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f'Wrote {out_mp4} ({len(moves)} plies, {total_frames / fps:.1f}s @ {fps} fps, {size_mb:.1f} MB)')


def replay_terminal(pgn_path, delay=0.35):
    game = chess.pgn.read_game(io.StringIO(Path(pgn_path).read_text()))
    assert game is not None, f'Could not read PGN from {pgn_path}'
    chip_side = game.headers.get('ChipSide', 'White')
    flip = chip_side.lower() == 'black'
    board = game.board()
    print(f'\n=== {game.headers.get("White")} vs {game.headers.get("Black")} ({game.headers.get("Result")}) ===')
    for ply, mv in enumerate(game.mainline_moves()):
        san = board.san(mv)
        board.push(mv)
        print(f'\nMove {ply // 2 + 1}{"." if ply % 2 == 0 else "..."} {san}')
        print(render_ansi_board(board, mv, flip=flip))
        if delay > 0:
            time.sleep(delay)
    print(f'\nResult: {game.headers.get("Result")}')


def main():
    ap = argparse.ArgumentParser(description='Interactive Permacast zero-search chess CLI, Stockfish match, and MP4 replay.')
    ap.add_argument('model', nargs='?', type=Path, default=ROOT / 'models' / 'chess-k7.pc')
    ap.add_argument('--play', action='store_true', help='play interactively against the chip in your terminal')
    ap.add_argument('--color', choices=['white', 'black'], default='white', help='your color in --play mode')
    ap.add_argument('--vs-stockfish', type=Path, help='path to Stockfish binary to run a match')
    ap.add_argument('--elo', type=int, default=1700, help='Stockfish UCI_Elo strength (default 1700)')
    ap.add_argument('--games', type=int, default=20, help='number of games in --vs-stockfish mode')
    ap.add_argument('--time', type=float, default=0.02, help='Stockfish seconds per move')
    ap.add_argument('--save-pgn', type=Path, help='save best chip game from --vs-stockfish as PGN')
    ap.add_argument('--replay', type=Path, help='replay a PGN file in terminal (or render with --render-mp4)')
    ap.add_argument('--delay', type=float, default=0.35, help='seconds between plies in terminal --replay')
    ap.add_argument('--render-mp4', type=Path, help='render --replay (or --save-pgn) game as a 720p MP4')
    ap.add_argument('--eval-stockfish', type=Path, help='optional Stockfish binary for live eval bar in --render-mp4')
    ap.add_argument('--preview-png', type=Path, help='optional path to save a mid-game preview PNG')
    add_backend_args(ap)
    args = ap.parse_args()

    # For interactive/chess scoring, default cpu -> ref (3.9 ms/move with full logits)
    backend = 'ref' if args.backend == 'cpu' else args.backend
    if args.replay and not args.render_mp4:
        replay_terminal(args.replay, delay=args.delay)
        return

    with Runner(args.model, backend=backend, seed=args.seed, host=args.host,
                port=args.port, tap=args.tap, serial=args.serial, baud=args.baud) as runner:
        # Build exact logit-scoring ref model so top-5 intuition + legal fallback work across ALL backends
        score_model = Runner(args.model, backend='ref', seed=args.seed, stop_at='y').model
        if args.play:
            play_interactive(runner, score_model, human_white=(args.color == 'white'))
        elif args.vs_stockfish:
            play_vs_stockfish(runner, score_model, args.vs_stockfish, elo=args.elo,
                              games=args.games, move_time=args.time, seed=args.seed, save_pgn=args.save_pgn)
            if args.render_mp4 and args.save_pgn and args.save_pgn.exists():
                render_pgn_mp4(runner, score_model, args.save_pgn, args.render_mp4,
                               sf_path=args.eval_stockfish or args.vs_stockfish, preview_png=args.preview_png)
        elif args.replay and args.render_mp4:
            render_pgn_mp4(runner, score_model, args.replay, args.render_mp4,
                           sf_path=args.eval_stockfish, preview_png=args.preview_png)
        else:
            ap.print_help()


if __name__ == '__main__':
    main()
