"""Talk to a Permacast chip on Kintex-7 over JTAG (BSCANE2 USER1 via OpenOCD).

Start OpenOCD with your JTAG adapter targeting the XC7K480T tap (default TCL
server on 127.0.0.1:6666), then run:

    python boards/k7_jtag.py --verify models/mingru7-units448-k7.pc --steps 400
    python boards/k7_jtag.py --verify models/chess-k7.pc --data data/chess-valid.bin --steps 20
    python boards/k7_jtag.py --verify models/driving-k7-v2.pc --data data/driving-valid.bin --steps 100

Protocol (16-bit DR scan on IR=0x02 / USER1):
  Host -> FPGA: bit 15 reset, bit 14 tx_valid, bit 13 rx_ack, bits 7:0 byte
  FPGA -> Host: bit 15 ready_tx, bit 14 out_valid, bit 13 seeded, bits 7:0 byte
"""
import argparse
import socket
import sys
import time
from math import prod
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

USER1_IR = 0x02
REQ_RESET = 1 << 15
REQ_TX = 1 << 14
REQ_ACK = 1 << 13
RESP_READY = 1 << 15
RESP_VALID = 1 << 14
CHUNK = 64


class OpenOCD:
    def __init__(self, host='127.0.0.1', port=6666, tap='xc7.tap'):
        self.sock = socket.create_connection((host, port), timeout=5.0)
        self.tap = tap
        self._cmd(f'irscan {self.tap} {USER1_IR}')

    def _cmd(self, line):
        self.sock.sendall(line.encode() + b'\x1a')
        buf = bytearray()
        while True:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise EOFError('OpenOCD closed connection')
            buf.extend(chunk)
            if buf.endswith(b'\x1a'):
                return buf[:-1].decode().strip()

    def scan16(self, word):
        out = self._cmd(f'drscan {self.tap} 16 0x{word:04x}')
        return int(out.split()[-1], 16)

    def scan16_batch(self, words):
        if len(words) == 1:
            return [self.scan16(words[0])]
        res = []
        for i in range(0, len(words), CHUNK):
            items = ' '.join(f'0x{w:04x}' for w in words[i:i + CHUNK])
            out = self._cmd(f'set _o ""; foreach _w {{{items}}} {{ append _o [drscan {self.tap} 16 $_w] " " }}; set _o')
            res.extend(int(tok, 16) for tok in out.split())
        return res

    def reset(self):
        self.scan16(REQ_RESET)

    def seed(self, value):
        self.reset()
        self.scan16_batch([REQ_TX | ((value >> s) & 0xFF) for s in (0, 8, 16, 24)])

    def wait_ready(self):
        while not (self.scan16(0) & RESP_READY):
            pass

    def send_bytes(self, payload):
        self.wait_ready()
        words = [REQ_TX | (b & 0xFF) for b in payload]
        resp = self.scan16_batch(words)
        if any(not (r & RESP_READY) for r in resp):
            raise RuntimeError('FPGA was not ready_tx during JTAG input burst')

    def read_bytes(self, count):
        out = bytearray()
        for _ in range(count):
            while True:
                r = self.scan16(0)
                if r & RESP_VALID:
                    out.append(r & 0xFF)
                    self.scan16(REQ_ACK)
                    break
        return bytes(out)

    def step(self, byte):
        self.scan16(REQ_TX | (byte & 0xFF))
        return self.read_bytes(1)[0]

    def step_vec(self, payload, out_total):
        self.send_bytes(payload)
        return self.read_bytes(out_total)

    def close(self):
        self.sock.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=6666)
    ap.add_argument('--tap', default='xc7.tap')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--steps', type=int, default=400)
    ap.add_argument('--verify', type=Path, help='optional .pc model to check bit-exactness against ref.py')
    ap.add_argument('--data', type=Path, help='chess-valid.bin, driving-valid.bin, or decimal rows')
    args = ap.parse_args()

    ref, text = None, None
    vec, out_len, out_bytes, out_signed = False, 1, 1, False
    if args.verify:
        from compile import out_bytes_for
        from ref import Model
        text = args.verify.read_text()
        ref = Model(text, args.seed)
        vec = bool(ref.shape[ref.input])
        out_len = prod(ref.shape[ref.output])
        out_lo, out_hi = ref.range[ref.output]
        out_bytes = out_bytes_for(out_lo, out_hi)
        out_signed = out_lo < 0

    link = OpenOCD(args.host, args.port, args.tap)
    try:
        link.seed(args.seed)
        t0 = time.perf_counter()
        if not vec and out_len == 1 and out_bytes == 1 and args.data is None:
            x = 0
            for i in range(args.steps):
                y = link.step(x)
                if ref is not None:
                    exp = int(ref.step(x)[0])
                    assert y == exp, f'step {i}: chip={y} != ref={exp}'
                sys.stdout.buffer.write(bytes([y]))
                sys.stdout.buffer.flush()
                x = y
            done = args.steps
        else:
            if ref is None:
                sys.exit('--verify model.pc is required for vector or multi-byte models')
            from host import decode_out, vector_stream
            from ref import Model
            chess_moves = None
            if prod(ref.shape[ref.input]) == 780 and out_len == 1:
                import chess_data as cd
                chess_moves = cd.MOVES
            done = 0
            for need_reset, x, label in vector_stream(ref, args.data, args.steps):
                if need_reset:
                    ref = Model(text, args.seed)
                    link.seed(args.seed)
                raw = link.step_vec(bytes(v & 0xFF for v in x), out_len * out_bytes)
                got = decode_out(raw, out_len, out_bytes, out_signed)
                exp = [int(v) for v in ref.step(x)]
                assert got == exp, f'step {done}: chip={got} != ref={exp}'
                shown = chess_moves[got[0]] if chess_moves and 0 <= got[0] < len(chess_moves) else got
                extra = f' ({label})' if label else ''
                print(f'step {done}: {shown}{extra} ok')
                done += 1
        dt = time.perf_counter() - t0
        tag = ' (bit-exact vs ref.py!)' if ref is not None else ''
        print(f'\n[{done} steps in {dt:.2f}s = {done / max(dt, 1e-9):,.1f} steps/s over JTAG{tag}]', file=sys.stderr)
    finally:
        link.close()


if __name__ == '__main__':
    main()
