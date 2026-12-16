// P7 Linear SVM-style classifier - Basic Testbench (ModelSim)

`timescale 1ns/1ps

module tb_top;

    localparam integer NUM_SAMPLES = 10;

    reg clk;
    reg rst_n;
    reg start;

    wire busy;
    wire done;
    wire [3:0] pred_label;
    wire [31:0] sample_idx;
    wire [31:0] pass_count;
    wire [31:0] fail_count;

    top_svm #(
        .NUM_SAMPLES(NUM_SAMPLES),
        .INPUT_MEM("../data/input.mem"),
        .EXPECTED_MEM("../data/expected_label.mem"),
        .WEIGHT_MEM("../data/params/weights.mem"),
        .BIAS_MEM("../data/params/bias.mem")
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

        wait (done == 1'b1);
        @(posedge clk);

        $display("========================================");
        $display("P7 SVM TB RESULT");
        $display("samples   = %0d", NUM_SAMPLES);
        $display("pass_count= %0d", pass_count);
        $display("fail_count= %0d", fail_count);
        if (fail_count != 0) begin
            $display("FIRST_MISMATCH sample=%0d exp=%0d act=%0d",
                     dut.first_mismatch_sample,
                     dut.first_mismatch_expected,
                     dut.first_mismatch_actual);
        end
        $display("========================================");
        if (fail_count == 0) $display("TEST PASS");
        else $display("TEST FAIL");

        repeat (5) @(posedge clk);
        $finish;
    end

    initial begin
        #200_000_000;
        $display("[TIMEOUT] Simulation timeout");
        $finish;
    end

endmodule
