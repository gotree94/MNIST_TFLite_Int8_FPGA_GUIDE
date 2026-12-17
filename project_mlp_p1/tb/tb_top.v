// P1 Small MLP - Basic Testbench (ModelSim)
// Purpose: load input/expected mem, drive DUT, print PASS/FAIL

`timescale 1ns/1ps

module tb_top;

    localparam integer IMG_SIZE    = 784;
    localparam integer NUM_SAMPLES = 10; // match golden_sim.py --num-samples

    reg clk;
    reg rst_n;
    reg start;

    wire busy;
    wire done;
    wire [3:0] pred_label;
    wire [31:0] sample_idx;
    wire [31:0] pass_count;
    wire [31:0] fail_count;

    // DUT
    top_mlp #(
        .IMG_SIZE(IMG_SIZE),
        .NUM_SAMPLES(NUM_SAMPLES),
        .INPUT_MEM("../data/input.mem"),
        .EXPECTED_MEM("../data/expected_label.mem"),
        .W1_MEM("../data/params/l1_w.mem"),
        .B1_MEM("../data/params/l1_b.mem"),
        .W2_MEM("../data/params/l2_w.mem"),
        .B2_MEM("../data/params/l2_b.mem"),
        .W3_MEM("../data/params/l3_w.mem"),
        .B3_MEM("../data/params/l3_b.mem")
    ) dut (
        .clk(clk),
        .rst_n(rst_n),
        .start(start),
        .busy(busy),
        .done(done),
        .pred_label(pred_label),
        .sample_idx(sample_idx),
        .pass_count(pass_count),
        .fail_count(fail_count)
    );

    // Clock: 100MHz
    initial begin
        clk = 1'b0;
        forever #5 clk = ~clk;
    end

    // Stimulus
    initial begin
        rst_n = 1'b0;
        start = 1'b0;

        repeat (5) @(posedge clk);
        rst_n = 1'b1;

        repeat (2) @(posedge clk);
        start = 1'b1;
        @(posedge clk);
        start = 1'b0;

        wait(done == 1'b1);
        @(posedge clk);

        $display("========================================");
        $display("P1 MLP TB RESULT");
        $display("samples   = %0d", NUM_SAMPLES);
        $display("pass_count= %0d", pass_count);
        $display("fail_count= %0d", fail_count);
        $display("========================================");

        if (fail_count == 0) begin
            $display("TEST PASS");
        end else begin
            $display("TEST FAIL");
        end

        repeat (5) @(posedge clk);
        $finish;
    end

    // Timeout watchdog
    initial begin
        #20_000_000;
        $display("[TIMEOUT] Simulation timeout");
        $finish;
    end

endmodule
