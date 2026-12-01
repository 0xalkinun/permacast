// Permacast on Tiny Tapeout (IHP SG13G2 130 nm / Sky130 / GF180MCU).
//
// Wraps chip.v + permacast.v behind the standard Tiny Tapeout user-module
// pinout so any compiled --tiny model (Language, Chess, or Driving) drops
// directly into a Tiny Tapeout shuttle template and LibreLane/OpenLane flow.
//
// Pinout:
//   ui_in[0]  : UART rx (8N1, idle high; >2-byte low break resets the chip)
//   ui_in[1]  : loop mode (1 = autonomous generation from reset, scalar models)
//   uo_out[0] : UART tx (8N1)
//   uo_out[1] : activity indicator (!tx, drives an external LED / 7-seg dot)
//
// Compile first:
//   python compile.py models/chess-tiny-16k.pc out 1 1 --tiny
//
// Verified LibreLane 3.0.17 IHP SG13G2 GDSII slots (50 MHz, 0 DRC / 0 LVS):
//   Chess    (OUT_LEN=1, OUT_BYTES=2): chess-tiny-16k        -> 2x2 (68.7% util)
//   Driving  (OUT_LEN=6, OUT_BYTES=2): driving-tiny-16k-2x2  -> 3x2 (69.3%), driving-tiny-16k-v2 -> 4x2 (62.3%)
//   Language (OUT_LEN=1, OUT_BYTES=1): tiny-16k-2x2          -> 3x2 (72.9%), tiny-16k-v4         -> 4x2 (64.0%)
//
// Harden in a Tiny Tapeout IHP template (copy tt-ihp.v, chip.v, out/permacast.v into src/):
//   python tt/tt_tool.py --pdk ihp-sg13g2 --create-user-config --harden --print-stats --create-png
//
// Quick Yosys synthesis check (IHP SG13G2, e.g. Chess OUT_LEN=1 OUT_BYTES=2):
//   yosys -p 'read_liberty -lib sg13g2_stdcell_typ_1p20V_25C.lib;
//       read_verilog -DSYNTHESIS boards/tt-ihp.v chip.v out/permacast.v;
//       chparam -set OUT_LEN 1 -set OUT_BYTES 2 tt_um_permacast;
//       synth -top tt_um_permacast -flatten;
//       dfflibmap -liberty sg13g2_stdcell_typ_1p20V_25C.lib;
//       abc -liberty sg13g2_stdcell_typ_1p20V_25C.lib; opt_clean;
//       stat -liberty sg13g2_stdcell_typ_1p20V_25C.lib'
module tt_um_permacast #(
    parameter DIVIDE    = 434,  // 50 MHz / 115200 baud
    parameter OUT_LEN   = 1,
    parameter OUT_BYTES = 1
) (
    input  wire [7:0] ui_in,
    output wire [7:0] uo_out,
    input  wire [7:0] uio_in,
    output wire [7:0] uio_out,
    output wire [7:0] uio_oe,
    input  wire       ena,
    input  wire       clk,
    input  wire       rst_n
);
    wire tx;
    chip #(DIVIDE, OUT_LEN, OUT_BYTES) u_chip (
        .clk  (clk),
        .rst  (!rst_n),
        .loop (ui_in[1]),
        .rx   (ui_in[0]),
        .tx   (tx)
    );

    assign uo_out  = {6'd0, !tx, tx};
    assign uio_out = 8'd0;
    assign uio_oe  = 8'd0;

    wire _unused = &{ena, ui_in[7:2], uio_in, 1'b0};
endmodule
