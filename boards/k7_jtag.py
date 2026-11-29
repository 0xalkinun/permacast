"""Talk to a Permacast chip on Kintex-7 over JTAG (BSCANE2 USER1 via OpenOCD).

Start OpenOCD with your JTAG adapter targeting the XC7K480T tap (default TCL
server on 127.0.0.1:6666), then run:

    python boards/k7_jtag.py [--seed 1] [--steps 500] [--verify model.pc]

Protocol (16-bit DR scan on IR=0x02 / USER1):
  Host -> FPGA: bit 15 reset, bit 14 tx_valid, bit 13 rx_ack, bits 7:0 byte
  FPGA -> Host: bit 15 ready_tx, bit 14 out_valid, bit 13 seeded, bits 7:0 byte
"""
import argparse
import socket
import sys
import time
from pathlib import Path

USER1_IR = 0x02
REQ_RESET = 1 << 15
REQ_TX = 1 << 14
REQ_ACK = 1 << 13
RESP_READY = 1 << 15
RESP_VALID = 1 << 14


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

    def reset(self):
        self.scan16(REQ_RESET)

    def seed(self, value):
        self.reset()
        for shift in (0, 8, 16, 24):
            self.scan16(REQ_TX | ((value >> shift) & 0xFF))

    def step(self, byte):
        self.scan16(REQ_TX | (byte & 0xFF))
        while True:
            r = self.scan16(0)
            if r & RESP_VALID:
                self.scan16(REQ_ACK)
                return r & 0xFF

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
    args = ap.parse_args()

    ref = None
    if args.verify:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from ref import Model
        ref = Model(args.verify.read_text(), args.seed)

    link = OpenOCD(args.host, args.port, args.tap)
    try:
        link.seed(args.seed)
        x = 0
        t0 = time.perf_counter()
        for i in range(args.steps):
            y = link.step(x)
            if ref is not None:
                exp = int(ref.step(x)[0])
                assert y == exp, f'step {i}: chip={y} != ref={exp}'
            sys.stdout.buffer.write(bytes([y]))
            sys.stdout.buffer.flush()
            x = y
        dt = time.perf_counter() - t0
        tag = ' (bit-exact vs ref.py!)' if ref is not None else ''
        print(f'\n[{args.steps} steps in {dt:.2f}s = {args.steps / dt:,.1f} steps/s over JTAG{tag}]', file=sys.stderr)
    finally:
        link.close()


if __name__ == '__main__':
    main()
