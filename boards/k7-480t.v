// The chip on a surplus Xilinx Kintex-7 XC7K480T PCIe card (YZCA-00338 /
// YPCB-00338-1P1, part XC7K480T-2FFG1156I), with the pins in k7-480t.xdc.
// Not yet tried on a board.
//
// Runs on the card's 50 MHz clock (AA28) with UART at 115200 baud (DIVIDE=434).
// Once verified on hardware, an MMCM driven from the 50 MHz or 200 MHz
// differential clock (AH28/AH27) can raise the fabric clock to 150-200+ MHz.
// With LOOP set to 1 the chip writes on its own from reset, with no host.
//
// Important YZCA-00338 bring-up notes:
//   - Pin AC24 is wired to a board reset line that pulls low if left floating;
//     this wrapper drives ac24 high and k7-480t.xdc sets UNUSEDPIN PULLUP.
//   - This server card has no onboard USB-UART IC: test clock/LED heartbeat
//     with LOOP=1 first, then wire a 3.3V USB-UART to verified GPIO pins (or
//     add a BSCANE2 JTAG bridge / PCIe host path during bring-up).
//   - Provide active fan airflow across the low-profile heatsink on an open
//     desk before prolonged runs.
//
// To synthesize with open tools (Yosys + openXC7), in the folder where
// compile.py wrote permacast.v and the .hex files:
//
//   yosys -p 'read_verilog ../boards/k7-480t.v ../chip.v permacast.v;
//       synth_xilinx -family xc7 -top top -json synth.json'
//   nextpnr-xilinx --chipdb xc7k480t.bin --xdc ../boards/k7-480t.xdc \
//       --json synth.json --write pnr.json --fasm chip.fasm
//   fasm2frames --part xc7k480tffg1156-2 --db-root $PRJXRAY_DB_DIR/kintex7 \
//       chip.fasm > chip.frames
//   xc7frames2bit --part_file $PRJXRAY_DB_DIR/kintex7/xc7k480tffg1156-2/part.yaml \
//       --part_name xc7k480tffg1156-2 --frm_file chip.frames --output_file chip.bit
//   openFPGALoader -c ft2232 chip.bit
//
// With Vivado (part xc7k480tffg1156-2), add boards/k7-480t.v, chip.v,
// permacast.v, the .hex files and boards/k7-480t.xdc, set top as the top
// module, and run synthesis, implementation and bitstream generation.
module top #(parameter LOOP = 0, parameter DIVIDE = 434) (
    input clk, rx,
    output tx, ac24, led_green, led_yellow, led_red
);
    reg [3:0] boot = 0;  // holds the chip in reset for its first ticks
    reg [25:0] beat = 0;
    always @(posedge clk) begin
        if (boot != 15) boot <= boot + 1;
        beat <= beat + 1;
    end
    assign ac24 = 1'b1;          // prevent YZCA-00338 board reset on GTS release
    assign led_green = beat[25]; // ~0.75 Hz heartbeat at 50 MHz
    assign led_yellow = !tx;     // blinks on serial transmit
    assign led_red = boot != 15; // on only during power-up reset
    chip #(DIVIDE) chip (clk, boot != 15, LOOP != 0, rx, tx);
endmodule
