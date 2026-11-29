"""Prepare the canonical chess dataset from Lichess Stockfish evaluations.

python chess_data.py    writes data/chess-train.bin and data/chess-valid.bin

Each position is normalized to the side-to-move perspective (vertical flip +
color swap when Black to move) and packed into 68 bytes:
  - bytes 0..63  : square 0..63 piece code (0=empty, 1..6=own PNBRQK, 7..12=opp pnbrqk)
  - byte  64     : castling bitmask (bit 0=own K, 1=own Q, 2=opp K, 3=opp Q)
  - byte  65     : en passant file (0=none, 1..8=files a..h)
  - bytes 66..67 : little-endian uint16 target move ID in 0..1857 (Stockfish PV #1)

Also defines the canonical 780-bit board vector encoding (in x 780 0 1) and
1,858-move UCI vocabulary used by train_chess.py and golf.py.
"""
import hashlib
import struct
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / 'data'
URL = 'https://huggingface.co/datasets/Lichess/chess-position-evaluations/resolve/main/data/data_0000.parquet'
RECORD_BYTES = 68
INPUT_DIM = 780  # 64 * 12 piece planes + 4 castling + 8 en-passant files
NUM_TRAIN = 8_000_000
NUM_VALID = 20_000
MIN_DEPTH = 18
SHA256 = {
    'train': 'ea90292d01b7e7dad9021554d07dd16aaa9875391f5b40dfbfcf39ab7c71d736',
    'valid': '3b5e7327a6567a403d681f8731f28de3a07ef70a9e88d267eda905677975cdf1',
}

# Canonical 1,858-move UCI vocabulary in side-to-move perspective:
# 1,456 queen rays + 336 knight jumps + 66 pawn underpromotions (r, b, n).
FILES = 'abcdefgh'
RANKS = '12345678'


def _build_moves():
    moves = []
    for f0 in range(64):
        r0, c0 = divmod(f0, 8)
        for f1 in range(64):
            if f0 == f1:
                continue
            r1, c1 = divmod(f1, 8)
            dr, dc = abs(r1 - r0), abs(c1 - c0)
            if dr == 0 or dc == 0 or dr == dc or (dr, dc) in ((1, 2), (2, 1)):
                moves.append(f'{FILES[c0]}{RANKS[r0]}{FILES[c1]}{RANKS[r1]}')
    for c0 in range(8):
        for dc in (-1, 0, 1):
            c1 = c0 + dc
            if 0 <= c1 < 8:
                for p in ('r', 'b', 'n'):
                    moves.append(f'{FILES[c0]}7{FILES[c1]}8{p}')
    return tuple(moves)


MOVES = _build_moves()
NUM_MOVES = len(MOVES)  # 1,858
MOVE_TO_ID = {m: i for i, m in enumerate(MOVES)}
WHITE_MAP = {'P': 1, 'N': 2, 'B': 3, 'R': 4, 'Q': 5, 'K': 6, 'p': 7, 'n': 8, 'b': 9, 'r': 10, 'q': 11, 'k': 12}
BLACK_MAP = {'p': 1, 'n': 2, 'b': 3, 'r': 4, 'q': 5, 'k': 6, 'P': 7, 'N': 8, 'B': 9, 'R': 10, 'Q': 11, 'K': 12}


def flip_uci(uci):
    """Flip a UCI move vertically (rank r -> 9 - r) for Black's perspective."""
    r0 = str(9 - int(uci[1]))
    r1 = str(9 - int(uci[3]))
    return uci[0] + r0 + uci[2] + r1 + uci[4:]


def uci_to_id(uci, black_to_move):
    """Map a standard UCI move to its canonical 0..1857 ID in side-to-move perspective."""
    m = flip_uci(uci) if black_to_move else uci
    if len(m) == 5 and m[4] == 'q':
        m = m[:4]
    return MOVE_TO_ID.get(m, -1)


def id_to_uci(move_id, black_to_move, board_pieces=None):
    """Map a canonical 0..1857 ID back to standard UCI (adding 'q' for pawn promotions)."""
    m = MOVES[move_id]
    if len(m) == 4 and m[1] == '7' and m[3] == '8' and board_pieces is not None:
        sq = 48 + (ord(m[0]) - ord('a'))
        if board_pieces[sq] == 1:  # own pawn reaching rank 8
            m = m + 'q'
    return flip_uci(m) if black_to_move else m


def parse_fen(fen):
    """Parse a FEN string into normalized (squares[64], castling, ep_file, black_to_move)."""
    parts = fen.split()
    board_str, side, castling_str, ep_str = parts[0], parts[1], parts[2], parts[3]
    black = side == 'b'
    pmap = BLACK_MAP if black else WHITE_MAP
    sq = bytearray(64)
    rank, file = 7, 0
    for ch in board_str:
        if ch == '/':
            rank -= 1
            file = 0
        elif '1' <= ch <= '8':
            file += ord(ch) - ord('0')
        else:
            r = (7 - rank) if black else rank
            sq[r * 8 + file] = pmap[ch]
            file += 1
    castling = 0
    if black:
        if 'k' in castling_str: castling |= 1
        if 'q' in castling_str: castling |= 2
        if 'K' in castling_str: castling |= 4
        if 'Q' in castling_str: castling |= 8
    else:
        if 'K' in castling_str: castling |= 1
        if 'Q' in castling_str: castling |= 2
        if 'k' in castling_str: castling |= 4
        if 'q' in castling_str: castling |= 8
    ep = (ord(ep_str[0]) - ord('a') + 1) if ep_str != '-' else 0
    return sq, castling, ep, black


def encode_fen(fen):
    """Encode a FEN string as the 780-element binary int64 vector for Permacast."""
    sq, castling, ep, _ = parse_fen(fen)
    x = np.zeros(INPUT_DIM, dtype=np.int64)
    for i, p in enumerate(sq):
        if p:
            x[i * 12 + (p - 1)] = 1
    for b in range(4):
        x[768 + b] = (castling >> b) & 1
    if ep:
        x[772 + ep - 1] = 1
    return x


def unpack_records(buf):
    """Unpack raw bytes (N * 68) into (x[N, 780] float/uint8, y[N] int64)."""
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(-1, RECORD_BYTES)
    n = len(arr)
    sq = arr[:, :64]
    castling = arr[:, 64]
    ep = arr[:, 65]
    y = arr[:, 66].astype(np.int64) | (arr[:, 67].astype(np.int64) << 8)
    x = np.zeros((n, INPUT_DIM), dtype=np.uint8)
    rows, cols = np.nonzero(sq)
    x[rows, cols * 12 + (sq[rows, cols].astype(np.int64) - 1)] = 1
    for b in range(4):
        x[:, 768 + b] = (castling >> b) & 1
    ep_rows = np.nonzero(ep)[0]
    x[ep_rows, 772 + ep[ep_rows].astype(np.int64) - 1] = 1
    return x, y


def build_dataset():
    import urllib.request
    import pyarrow.parquet as pq

    DATA.mkdir(exist_ok=True)
    raw = DATA / 'lichess_raw' / 'data' / 'data_0000.parquet'
    if not raw.exists():
        raw.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, raw)

    pf = pq.ParquetFile(raw)
    need = NUM_TRAIN + NUM_VALID
    out = bytearray(need * RECORD_BYTES)
    count = 0
    last_fen = None
    pack = struct.Struct('<64sBBH').pack_into

    # Sample evenly across all row groups so openings, middlegames, and endgames
    # are uniformly represented in both train and valid.
    for rg in range(pf.metadata.num_row_groups):
        if count >= need:
            break
        tbl = pf.read_row_group(rg, columns=['fen', 'line', 'depth'])
        fens = tbl['fen'].to_pylist()
        lines = tbl['line'].to_pylist()
        depths = tbl['depth'].to_pylist()
        for fen, line, depth in zip(fens, lines, depths):
            if fen == last_fen:
                continue
            last_fen = fen
            if depth is None or depth < MIN_DEPTH or not line:
                continue
            uci = line.split(' ', 1)[0]
            sq, castling, ep, black = parse_fen(fen)
            mid = uci_to_id(uci, black)
            if mid < 0:
                continue
            pack(out, count * RECORD_BYTES, bytes(sq), castling, ep, mid)
            count += 1
            if count >= need:
                break
        print(f'row group {rg:2d}/{pf.metadata.num_row_groups}: {count:,} / {need:,}', flush=True)

    assert count == need, f'only found {count:,} positions, needed {need:,}'
    # Deterministic permutation separating valid (first NUM_VALID) and train.
    records = np.frombuffer(out, dtype=np.uint8).reshape(need, RECORD_BYTES)
    perm = np.random.default_rng(0).permutation(need)
    valid_bytes = records[perm[:NUM_VALID]].tobytes()
    train_bytes = records[perm[NUM_VALID:]].tobytes()
    (DATA / 'chess-valid.bin').write_bytes(valid_bytes)
    (DATA / 'chess-train.bin').write_bytes(train_bytes)
    for name, b in (('valid', valid_bytes), ('train', train_bytes)):
        sha = hashlib.sha256(b).hexdigest()
        print(f'chess-{name}.bin: {len(b) // RECORD_BYTES:,} positions, {len(b):,} bytes, SHA-256={sha}')


if __name__ == '__main__':
    build_dataset()
