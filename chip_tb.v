// Testbench for the chip. It talks to the chip through its serial port, as a
// host would, and writes each step's output to a file in ref.py's format. Run
// it with +seed=NUMBER +out=FILE and one of:
//
// +in=FILE     Send a few bytes and a break, to show that a break resets the
//              chip. Then send the seed, and each step's input once the answer
//              to the step before has arrived. Add +vec=N when the model takes
//              a vector input of N space-separated decimal elements per step.
// +loop=COUNT  Hold reset for as many clock cycles as the seed, then leave the
//              chip to run alone until it has sent COUNT bytes. The first
//              line written is the seed the chip took.
//
// It drives rx with nonblocking assignments, so that the chip never sees rx
// change on the same clock edge it samples it.
/* verilator lint_off INITIALDLY */
module chip_tb #(parameter OUT_LEN = 1, parameter OUT_BYTES = 1, parameter OUT_SIGNED = 0);
    localparam DIVIDE = 8;
    reg clk = 0, rst = 1, loop = 0, rx = 1, listen = 0;
    wire tx;
    reg [31:0] seed;
    reg [8191:0] path;
    reg [7:0] b;
    reg [31:0] raw;
    integer in, out, c, count, n, k, vec, vi, v, heard = 0, b_idx = 0, e_idx = 0;
    integer signed sval;

    chip #(DIVIDE, OUT_LEN, OUT_BYTES) chip (clk, rst, loop, rx, tx);

    always #1 clk = ~clk;

    // Receive every byte the chip sends, assemble little-endian outputs, and
    // write one line per step while listening.
    always begin
        @(negedge tx);
        repeat (DIVIDE / 2) @(posedge clk);
        repeat (8) begin
            repeat (DIVIDE) @(posedge clk);
            b = {tx, b[7:1]};
        end
        repeat (DIVIDE) @(posedge clk);
        if (listen) begin
            raw[8 * b_idx +: 8] = b;
            if (b_idx == OUT_BYTES - 1) begin
                if (OUT_SIGNED) begin
                    if (OUT_BYTES == 1) sval = {{24{b[7]}}, b};
                    else if (OUT_BYTES == 2) sval = {{16{b[7]}}, raw[15:0]};
                    else sval = raw;
                    $fwrite(out, "%0d%s", sval, e_idx == OUT_LEN - 1 ? "\n" : " ");
                end else begin
                    if (OUT_BYTES == 1) raw = {24'd0, raw[7:0]};
                    else if (OUT_BYTES == 2) raw = {16'd0, raw[15:0]};
                    $fwrite(out, "%0d%s", raw, e_idx == OUT_LEN - 1 ? "\n" : " ");
                end
                b_idx = 0;
                if (e_idx == OUT_LEN - 1) begin
                    e_idx = 0;
                    heard = heard + 1;
                end else begin
                    e_idx = e_idx + 1;
                end
            end else begin
                b_idx = b_idx + 1;
            end
        end
    end

    task send(input [7:0] value);
        begin
            rx <= 0;
            repeat (DIVIDE) @(posedge clk);
            for (k = 0; k < 8; k = k + 1) begin
                rx <= value[k];
                repeat (DIVIDE) @(posedge clk);
            end
            rx <= 1;
            repeat (DIVIDE) @(posedge clk);
        end
    endtask

    initial begin
        if (!$value$plusargs("seed=%d", seed)) $finish;
        if (!$value$plusargs("out=%s", path)) $finish;
        out = $fopen(path, "w");
        if ($value$plusargs("loop=%d", count)) begin
            loop = 1;
            listen = 1;
            repeat (seed) @(posedge clk);
            rst <= 0;
            wait (chip.seeded);
            $fwrite(out, "%0d\n", chip.seed);
            wait (heard == count);
        end else begin
            if (!$value$plusargs("in=%s", path)) $finish;
            if (!$value$plusargs("vec=%d", vec)) vec = 0;
            in = $fopen(path, vec ? "r" : "rb");
            count = 0;
            repeat (4) @(posedge clk);
            rst <= 0;
            for (n = 0; n < 5; n = n + 1) send(n[7:0] + 8'h5a);
            rx <= 0;
            repeat (30 * DIVIDE) @(posedge clk);
            rx <= 1;
            repeat (DIVIDE) @(posedge clk);
            listen = 1;
            for (n = 0; n < 4; n = n + 1) send(seed[8 * n +: 8]);
            if (vec) begin
                while ($fscanf(in, "%d", v) == 1) begin
                    send(v[7:0]);
                    for (vi = 1; vi < vec; vi = vi + 1) begin
                        if ($fscanf(in, "%d", v) != 1) $finish;
                        send(v[7:0]);
                    end
                    wait (heard == count + 1);
                    count = count + 1;
                end
            end else begin
                for (c = $fgetc(in); c >= 0; c = $fgetc(in)) begin
                    send(c[7:0]);
                    wait (heard == count + 1);
                    count = count + 1;
                end
            end
        end
        $finish;
    end
endmodule
