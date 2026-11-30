// Permacast on a surplus Xilinx Kintex-7 XC7K480T PCIe card (YZCA-00338 /
// YPCB-00338-1P1, part XC7K480T-2FFG1156I), with the pins in k7-480t.xdc.
//
// Two top modules are provided:
//   - top      : Default day-1 wrapper using Xilinx BSCANE2 (JTAG USER1, IR=0x02)
//                as a full-duplex 16-bit byte bridge over the JTAG cable—needs
//                only the 5 verified board pins (no USB-UART wiring required).
//                Pair with boards/k7_jtag.py over OpenOCD, or set LOOP=1 for
//                autonomous generation from reset.
//   - top_uart : Optional UART wrapper using chip.v once rx/tx GPIO pins are
//                uncommented in k7-480t.xdc.
//
// Clocking: CLK_MHZ selects the fabric clock derived from the 50 MHz input
// (AA28). CLK_MHZ=50 bypasses the MMCM for minimal day-1 bring-up; CLK_MHZ=100,
// 150, or 200 instantiates MMCME2_BASE (1,200 MHz VCO) and holds reset until
// locked. Provide active fan airflow across the low-profile heatsink on a desk.
//
// Compile first (e.g. 512 64 8 for peak K7 throughput, or 512 16 4 for low-LUT bring-up):
//   python compile.py models/mingru7-units448-k7.pc out 512 64 8
//   (writes permacast.v plus mat.hex or split mat0.hex/mat1.hex, 0_c*.hex, 0_ep_*.hex)
//
// Build (Yosys + openXC7, inside the folder where compile.py wrote permacast.v):
//   Language (OUT_LEN=1, OUT_BYTES=1, default):
//     yosys -p 'read_verilog ../boards/k7-480t.v permacast.v;
//         chparam -set CLK_MHZ 150 top;
//         synth_xilinx -family xc7 -top top -json synth.json'
//   Chess   : add -set OUT_BYTES 2
//   Driving : add -set OUT_LEN 6 -set OUT_BYTES 2
//   nextpnr-xilinx --chipdb xc7k480t.bin --xdc ../boards/k7-480t.xdc \
//       --json synth.json --write pnr.json --fasm chip.fasm
//   fasm2frames --part xc7k480tffg1156-2 --db-root $PRJXRAY_DB_DIR/kintex7 \
//       chip.fasm > chip.frames
//   xc7frames2bit --part_file $PRJXRAY_DB_DIR/kintex7/xc7k480tffg1156-2/part.yaml \
//       --part_name xc7k480tffg1156-2 --frm_file chip.frames --output_file chip.bit
//   openFPGALoader -c ft2232 chip.bit
//
// Vivado (part xc7k480tffg1156-2): add boards/k7-480t.v, permacast.v, all generated
// .hex files (including split mat0.hex/mat1.hex and 0_ep_*.hex), and boards/k7-480t.xdc
// (plus chip.v if using top_uart), set top as top module, optionally override
// CLK_MHZ=100/150/200, and generate bitstream.

module k7_clock #(parameter CLK_MHZ = 50) (
    input  clk_in,
    output clk_out,
    output locked
);
    generate if (CLK_MHZ == 50) begin : gen_direct
        BUFG u_bufg (.I(clk_in), .O(clk_out));
        assign locked = 1'b1;
    end else begin : gen_mmcm
        wire clk_fb, clk_fb_buf, clk_raw;
        MMCME2_BASE #(
            .BANDWIDTH("OPTIMIZED"),
            .CLKIN1_PERIOD(20.0),         // 50 MHz AA28 input
            .DIVCLK_DIVIDE(1),
            .CLKFBOUT_MULT_F(24.0),       // 1,200 MHz VCO (mid-range for -2)
            .CLKOUT0_DIVIDE_F(1200.0 / CLK_MHZ)
        ) u_mmcm (
            .CLKIN1(clk_in),
            .CLKFBIN(clk_fb_buf),
            .CLKFBOUT(clk_fb),
            .CLKOUT0(clk_raw),
            .LOCKED(locked),
            .PWRDWN(1'b0),
            .RST(1'b0)
        );
        BUFG u_fb  (.I(clk_fb),  .O(clk_fb_buf));
        BUFG u_out (.I(clk_raw), .O(clk_out));
    end endgenerate
endmodule

// Minimal 16-bit full-duplex JTAG USER1 byte bridge for any permacast model
// (scalar or vector inputs up to 1 byte/element, OUT_LEN x OUT_BYTES LE output).
//
// Host -> FPGA (16-bit DR scan):
//   bit 15    : req_reset (reset seed & model state)
//   bit 14    : req_tx    (push bits [7:0] as next seed byte or input byte x)
//   bit 13    : req_ack   (consume pending output byte, advancing to next byte)
//   bits 7:0  : req_data  (byte payload)
//
// FPGA -> Host (returned in the same 16-bit DR scan):
//   bit 15    : ready_tx  (1 when ready for next seed/input byte)
//   bit 14    : out_valid (1 when bits [7:0] hold a fresh model output byte)
//   bit 13    : seeded    (1 once 4-byte seed has been loaded)
//   bits 7:0  : out_byte  (next output byte, little-endian per output element)
module k7_jtag_chip #(parameter LOOP = 0, parameter OUT_LEN = 1, parameter OUT_BYTES = 1) (
    input  clk, rst,
    output activity
);
    localparam OUT_W     = 8 * OUT_BYTES;
    localparam OUT_TOTAL = OUT_LEN * OUT_BYTES;
    localparam OUT_BITS  = 8 * OUT_TOTAL;
    localparam GOT_W     = (OUT_LEN > 1) ? $clog2(OUT_LEN) : 1;
    localparam REM_W     = $clog2(OUT_TOTAL + 1);

    wire jtag_capture, jtag_drck, jtag_reset, jtag_runtest;
    wire jtag_sel, jtag_shift, jtag_tck, jtag_tdi, jtag_tms, jtag_update;
    wire jtag_tdo;

    BSCANE2 #(.JTAG_CHAIN(1)) u_bscan (
        .CAPTURE(jtag_capture),
        .DRCK(jtag_drck),
        .RESET(jtag_reset),
        .RUNTEST(jtag_runtest),
        .SEL(jtag_sel),
        .SHIFT(jtag_shift),
        .TCK(jtag_tck),
        .TDI(jtag_tdi),
        .TMS(jtag_tms),
        .UPDATE(jtag_update),
        .TDO(jtag_tdo)
    );

    // Model control in fabric clock domain.
    reg [31:0] ticks = 0, seed = 0;
    reg [2:0]  have = 0;
    reg        seeded = 0, full = 0, start = 0;
    reg [7:0]  x = 0;
    reg [OUT_BITS-1:0] out_buf = 0;
    reg [GOT_W-1:0]    out_got = 0;
    reg [REM_W-1:0]    out_rem = 0;
    reg        out_latched = 0, out_valid = 0;
    reg        act_toggle = 0;
    wire       ready, valid;
    wire signed [31:0] y;

    permacast model (clk, !seeded, start, seed, {24'd0, x}, ready, valid, y);

    wire [OUT_BITS-1:0] out_push, out_shift;
    generate
        if (OUT_LEN == 1) assign out_push = y[OUT_W-1:0];
        else              assign out_push = {y[OUT_W-1:0], out_buf[OUT_BITS-1:OUT_W]};
        if (OUT_TOTAL == 1) assign out_shift = 0;
        else                assign out_shift = {8'd0, out_buf[OUT_BITS-1:8]};
    endgenerate
    wire [7:0] out_byte = out_buf[7:0];

    wire ready_tx = !seeded || (!full && ready && !start && out_rem == 0 && !out_latched);
    assign activity = act_toggle;

    // JTAG TCK domain: 16-bit shift register. out_valid rises one fabric cycle
    // after out_buf settles, so a CAPTURE observing out_valid=1 reads a settled
    // out_byte. shreg is static throughout UPDATE-DR.
    reg [15:0] shreg = 0;
    assign jtag_tdo = shreg[0];
    always @(posedge jtag_tck) begin
        if (jtag_sel && jtag_capture)
            shreg <= {ready_tx, out_valid, seeded, 5'd0, out_byte};
        else if (jtag_sel && jtag_shift)
            shreg <= {jtag_tdi, shreg[15:1]};
    end

    // Synchronize SEL && UPDATE into fabric clock (fab_clk >> TCK).
    wire jtag_upd = jtag_sel && jtag_update;
    reg [2:0] upd_sync = 0;
    wire got_cmd = upd_sync[1] && !upd_sync[2];
    wire cmd_rst = got_cmd && shreg[15];
    wire cmd_tx  = got_cmd && shreg[14];
    wire cmd_ack = got_cmd && shreg[13];
    wire [7:0] cmd_data = shreg[7:0];
    wire out_clear = (out_rem == 0) || (out_rem == 1 && out_valid && cmd_ack);

    always @(posedge clk) begin
        ticks <= ticks + 1;
        upd_sync <= {upd_sync[1:0], jtag_upd};
        start <= 0;
        if (rst || cmd_rst) begin
            have <= 0; seeded <= 0; full <= 0;
            out_got <= 0; out_rem <= 0;
            out_latched <= 0; out_valid <= 0;
        end else begin
            // Capture all OUT_LEN elements and stage out_valid 1 cycle after out_buf settles.
            if (valid) begin
                out_buf <= out_push;
                if (out_got == OUT_LEN - 1) begin
                    out_got <= 0;
                    out_rem <= OUT_TOTAL;
                    out_latched <= 1;
                    act_toggle <= !act_toggle;
                end else begin
                    out_got <= out_got + 1;
                end
            end else if (out_latched) begin
                out_valid <= 1;
                out_latched <= 0;
            end else if (cmd_ack && out_valid) begin
                out_valid <= 0;
                if (out_rem > 1) begin
                    out_buf <= out_shift;
                    out_rem <= out_rem - 1;
                    out_latched <= 1;
                end else begin
                    out_rem <= 0;
                end
            end

            if (!seeded) begin
                seeded <= have == 4;
                if (LOOP && have != 4) begin
                    seed <= ticks; have <= 4; x <= 0; full <= 1;
                end else if (cmd_tx && have != 4) begin
                    seed <= {cmd_data, seed[31:8]};
                    have <= have + 1;
                end
            end else begin
                if (LOOP) begin
                    if (valid) begin x <= y[7:0]; full <= 1; end
                    if (full && ready && !start && !valid) begin start <= 1; full <= 0; end
                end else begin
                    if (cmd_tx) begin x <= cmd_data; full <= 1; end
                    if (full && ready && !start && !valid && !out_latched && out_clear) begin
                        start <= 1; full <= 0;
                    end
                end
            end
        end
    end
endmodule

// Default YZCA-00338 top: 5 verified pins + BSCANE2 JTAG bridge + optional MMCM.
module top #(parameter LOOP = 0, parameter CLK_MHZ = 50, parameter OUT_LEN = 1, parameter OUT_BYTES = 1) (
    input  clk,
    output ac24, led_green, led_yellow, led_red
);
    wire fab_clk, locked, activity;
    k7_clock #(CLK_MHZ) u_clk (clk, fab_clk, locked);

    reg [3:0]  boot = 0;
    reg [26:0] beat = 0;
    always @(posedge fab_clk) begin
        if (!locked) boot <= 0;
        else if (boot != 15) boot <= boot + 1;
        beat <= beat + 1;
    end
    wire rst = !locked || (boot != 15);

    assign ac24 = 1'b1;            // prevent YZCA-00338 board reset on GTS release
    assign led_green = beat[25];   // ~0.75 Hz @ 50 MHz, ~2.2 Hz @ 150 MHz
    assign led_yellow = activity;  // toggles on every output step
    assign led_red = rst;          // on only during power-up / MMCM lock

    k7_jtag_chip #(LOOP, OUT_LEN, OUT_BYTES) u_jtag (fab_clk, rst, activity);
endmodule

// Optional GPIO UART top (requires chip.v and uncommented rx/tx pins in k7-480t.xdc).
module top_uart #(parameter LOOP = 0, parameter CLK_MHZ = 50, parameter DIVIDE = 0,
                  parameter OUT_LEN = 1, parameter OUT_BYTES = 1) (
    input  clk, rx,
    output tx, ac24, led_green, led_yellow, led_red
);
    localparam integer UART_DIV = (DIVIDE != 0) ? DIVIDE : (CLK_MHZ * 1000000 + 57600) / 115200;
    wire fab_clk, locked;
    k7_clock #(CLK_MHZ) u_clk (clk, fab_clk, locked);

    reg [3:0]  boot = 0;
    reg [26:0] beat = 0;
    always @(posedge fab_clk) begin
        if (!locked) boot <= 0;
        else if (boot != 15) boot <= boot + 1;
        beat <= beat + 1;
    end
    wire rst = !locked || (boot != 15);

    assign ac24 = 1'b1;
    assign led_green = beat[25];
    assign led_yellow = !tx;
    assign led_red = rst;

    chip #(UART_DIV, OUT_LEN, OUT_BYTES) u_chip (fab_clk, rst, LOOP != 0, rx, tx);
endmodule
