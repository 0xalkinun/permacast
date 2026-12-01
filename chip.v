// The chip: a compiled model behind a serial port. It works with any model
// whose inputs fit in a byte per element (unsigned 0..255 or signed -128..127)
// and whose output is OUT_LEN elements of OUT_BYTES little-endian bytes each.
//
// The port carries bytes as 8 data bits, no parity and 1 stop bit, and one bit
// lasts DIVIDE clock cycles.
//
// After reset the first four bytes received are the seed, lowest byte first.
// For each step send the model's input bytes (1 byte for scalar models, or n
// bytes for vector models); the chip answers with OUT_LEN * OUT_BYTES bytes,
// lowest byte first for each output element. Wait for the full answer before
// sending the next step. A break, rx held low for longer than two bytes,
// resets the chip.
//
// With loop high (scalar 1-byte models only) the chip needs no host. Its seed
// is the number of clock cycles since power-up, its first input is 0, and it
// sends every output and takes it as the next input.
module chip #(parameter DIVIDE = 434, parameter OUT_LEN = 1, parameter OUT_BYTES = 1) (
    input clk, rst, loop, rx,
    output tx
);
    localparam OUT_W     = 8 * OUT_BYTES;
    localparam OUT_TOTAL = OUT_LEN * OUT_BYTES;
    localparam OUT_BITS  = 8 * OUT_TOTAL;
    localparam GOT_W     = (OUT_LEN > 1) ? $clog2(OUT_LEN) : 1;
    localparam REM_W     = $clog2(OUT_TOTAL + 1);
    localparam LOW_W     = $clog2(20 * DIVIDE + 1);
    localparam RWAIT_W   = $clog2(DIVIDE + DIVIDE / 2 + 1);
    localparam TWAIT_W   = (DIVIDE > 1) ? $clog2(DIVIDE) : 1;

    // Receiver. got is high for one cycle when data holds a new byte.
    reg [1:0] line = 3; // rx, brought onto the clock
    reg [LOW_W-1:0] low = 0; // cycles that rx has been low, up to a break
    wire reset = rst || low == 20 * DIVIDE;
    reg [RWAIT_W-1:0] rwait;   // cycles until the middle of the next bit
    reg [3:0] rbit;     // 0 when idle, 1 to 8 for the data bits, 9 for the stop bit
    reg [7:0] data;
    reg got;
    always @(posedge clk) begin
        line <= rst ? 2'b11 : {line[0], rx};
        low <= (rst || line[1]) ? 0 : reset ? low : low + 1;
        got <= 0;
        if (reset) begin rbit <= 0; rwait <= 0; end
        else if (rbit == 0) begin
            if (!line[1]) begin rbit <= 1; rwait <= DIVIDE + DIVIDE / 2 - 1; end
        end else if (rwait != 0) rwait <= rwait - 1;
        else begin
            rwait <= DIVIDE - 1;
            rbit <= rbit == 9 ? 0 : rbit + 1;
            if (rbit == 9) got <= line[1];
            else data <= {line[1], data[7:1]};
        end
    end

    // The model, and x, its next input, which is waiting while full is high.
    reg [31:0] ticks = 0, seed;
    reg [2:0] have;     // bytes of the seed received
    reg seeded, full, start;
    reg [7:0] x;
    wire ready, valid;
    wire signed [31:0] y;
    permacast model (clk, !seeded, start, seed, {24'd0, x}, ready, valid, y);

    // Output shift buffer and UART sender. Bits leave from the low end of send.
    reg [OUT_BITS-1:0] out_buf;
    reg [GOT_W-1:0] out_got;
    reg [REM_W-1:0] out_rem;
    wire [OUT_BITS-1:0] out_push, out_shift;
    generate
        if (OUT_LEN == 1) assign out_push = y[OUT_W-1:0];
        else              assign out_push = {y[OUT_W-1:0], out_buf[OUT_BITS-1:OUT_W]};
        if (OUT_TOTAL == 1) assign out_shift = 0;
        else                assign out_shift = {8'd0, out_buf[OUT_BITS-1:8]};
    endgenerate

    reg [TWAIT_W-1:0] twait;
    reg [3:0] tbit;     // bits still to send
    reg [8:0] send;
    assign tx = tbit == 0 || send[0];
    always @(posedge clk) begin
        if (reset) begin
            tbit <= 0; twait <= 0; out_got <= 0; out_rem <= 0; send <= 9'h1ff;
        end else begin
            if (valid) begin
                out_buf <= out_push;
                if (out_got == OUT_LEN - 1) begin out_got <= 0; out_rem <= OUT_TOTAL; end
                else out_got <= out_got + 1;
            end else if (tbit == 0 && out_rem != 0) begin
                send <= {out_buf[7:0], 1'b0};
                tbit <= 10; twait <= DIVIDE - 1;
                out_buf <= out_shift;
                out_rem <= out_rem - 1;
            end
            if (tbit != 0) begin
                if (twait != 0) twait <= twait - 1;
                else begin send <= {1'b1, send[8:1]}; tbit <= tbit - 1; twait <= DIVIDE - 1; end
            end
        end
    end

    always @(posedge clk) begin
        ticks <= ticks + 1;
        start <= 0;
        if (reset) begin
            have <= 0; seeded <= 0; full <= 0;
        end else if (!seeded) begin  // the model is held in reset until it has its seed
            seeded <= have == 4;
            if (loop && have != 4) begin seed <= ticks; have <= 4; x <= 0; full <= 1; end
            else if (got && have != 4) begin seed <= {data, seed[31:8]}; have <= have + 1; end
        end else begin
            if (loop ? valid : got) begin x <= loop ? y[7:0] : data; full <= 1; end
            if (full && ready && !start && tbit == 0 && out_rem == 0 && !valid) begin start <= 1; full <= 0; end
        end
    end
endmodule
