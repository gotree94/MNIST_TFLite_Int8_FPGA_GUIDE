// P2 Small CNN - Basic Testbench (ModelSim)
// Loads exported fixed-point params + golden input/labels and checks DUT outputs.

`timescale 1ns/1ps

module tb_top;

    localparam integer IMG_H       = 28;
    localparam integer IMG_W       = 28;
    localparam integer IMG_C       = 1;
    localparam integer NUM_SAMPLES = 10; // match make_golden_fixedpoint.py --num-samples

    reg clk;
    reg rst_n;
    reg start;

    wire busy;
    wire done;
    wire [3:0] pred_label;
    wire [31:0] sample_idx;
    wire [31:0] pass_count;
    wire [31:0] fail_count;

    top_cnn #(
        .IMG_H(IMG_H),
        .IMG_W(IMG_W),
        .IMG_C(IMG_C),
        .NUM_SAMPLES(NUM_SAMPLES),
        .INPUT_MEM("../data/input.mem"),
        .EXPECTED_MEM("../data/expected_label.mem"),
        .C1_W_MEM("../data/params/conv1_w.mem"),
        .C1_B_MEM("../data/params/conv1_b.mem"),
        .C2_W_MEM("../data/params/conv2_w.mem"),
        .C2_B_MEM("../data/params/conv2_b.mem"),
        .FC1_W_MEM("../data/params/fc1_w.mem"),
        .FC1_B_MEM("../data/params/fc1_b.mem"),
        .FC2_W_MEM("../data/params/fc2_w.mem"),
        .FC2_B_MEM("../data/params/fc2_b.mem"),
        .FC3_W_MEM("../data/params/out_w.mem"),
        .FC3_B_MEM("../data/params/out_b.mem")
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
        $display("P2 CNN TB RESULT");
        $display("samples   = %0d", NUM_SAMPLES);
        $display("pass_count= %0d", pass_count);
        $display("fail_count= %0d", fail_count);
        $display("========================================");

        if (fail_count == 0) $display("TEST PASS");
        else $display("TEST FAIL");

        repeat (5) @(posedge clk);
        $finish;
    end

    // Timeout watchdog (CNN is slower than MLP)
    initial begin
        #200_000_000;
        $display("[TIMEOUT] Simulation timeout");
        $finish;
    end

endmodule
