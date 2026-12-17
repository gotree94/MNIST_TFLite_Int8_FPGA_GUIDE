// P7 Linear SVM-style classifier (integer demo) - Verilog-2001
// x_q is signed int8 per line. W is signed int8 per line. bias is int32.

`timescale 1ns/1ps

module top_svm #(
    parameter integer INPUT_DIM   = 784,
    parameter integer NUM_CLASSES = 10,
    parameter integer NUM_SAMPLES = 10,
    parameter [1023:0] INPUT_MEM      = "../data/input.mem",
    parameter [1023:0] EXPECTED_MEM   = "../data/expected_label.mem",
    parameter [1023:0] WEIGHT_MEM     = "../data/params/weights.mem",
    parameter [1023:0] BIAS_MEM       = "../data/params/bias.mem"
) (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    output reg         busy,
    output reg         done,
    output reg  [3:0]  pred_label,
    output reg  [31:0] sample_idx,
    output reg  [31:0] pass_count,
    output reg  [31:0] fail_count
);

    localparam [2:0] S_IDLE        = 3'd0;
    localparam [2:0] S_LOAD_CLASS  = 3'd1;
    localparam [2:0] S_ACCUM       = 3'd2;
    localparam [2:0] S_CLASS_DONE  = 3'd3;
    localparam [2:0] S_SAMPLE_DONE = 3'd4;
    localparam [2:0] S_FINISH      = 3'd5;

    reg [2:0] state;

    reg signed [7:0]  input_mem  [0:INPUT_DIM*NUM_SAMPLES-1];
    reg signed [7:0]  weight_mem [0:NUM_CLASSES*INPUT_DIM-1];
    reg signed [31:0] bias_mem   [0:NUM_CLASSES-1];
    reg [3:0]         expected_mem [0:NUM_SAMPLES-1];

    integer class_idx;
    integer pix_idx;
    reg signed [31:0] score_acc;
    reg signed [31:0] best_score;
    reg [3:0] best_label;

    wire [31:0] sample_base;
    wire [31:0] weight_base;
    assign sample_base = sample_idx * INPUT_DIM;
    assign weight_base = class_idx * INPUT_DIM;

    wire signed [7:0] x_q;
    wire signed [7:0] w_q;
    wire signed [15:0] prod;
    assign x_q = input_mem[sample_base + pix_idx];
    assign w_q = weight_mem[weight_base + pix_idx];
    assign prod = x_q * w_q;

    reg [15:0] first_mismatch_sample;
    reg [3:0]  first_mismatch_expected;
    reg [3:0]  first_mismatch_actual;
    reg        mismatch_latched;

    initial begin
        $readmemh(INPUT_MEM, input_mem);
        $readmemh(EXPECTED_MEM, expected_mem);
        $readmemh(WEIGHT_MEM, weight_mem);
        $readmemh(BIAS_MEM, bias_mem);
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            busy <= 1'b0;
            done <= 1'b0;
            pred_label <= 4'd0;
            sample_idx <= 32'd0;
            pass_count <= 32'd0;
            fail_count <= 32'd0;
            class_idx <= 0;
            pix_idx <= 0;
            score_acc <= 0;
            best_score <= 0;
            best_label <= 4'd0;
            first_mismatch_sample <= 16'd0;
            first_mismatch_expected <= 4'd0;
            first_mismatch_actual <= 4'd0;
            mismatch_latched <= 1'b0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    busy <= 1'b0;
                    if (start) begin
                        busy <= 1'b1;
                        sample_idx <= 32'd0;
                        pass_count <= 32'd0;
                        fail_count <= 32'd0;
                        class_idx <= 0;
                        pix_idx <= 0;
                        mismatch_latched <= 1'b0;
                        state <= S_LOAD_CLASS;
                    end
                end

                S_LOAD_CLASS: begin
                    score_acc <= bias_mem[class_idx];
                    pix_idx <= 0;
                    state <= S_ACCUM;
                end

                S_ACCUM: begin
                    score_acc <= score_acc + {{16{prod[15]}}, prod};
                    if (pix_idx == INPUT_DIM - 1) state <= S_CLASS_DONE;
                    else pix_idx <= pix_idx + 1;
                end

                S_CLASS_DONE: begin
                    if ((class_idx == 0) || (score_acc > best_score)) begin
                        best_score <= score_acc;
                        best_label <= class_idx[3:0];
                    end
                    if (class_idx == NUM_CLASSES - 1) state <= S_SAMPLE_DONE;
                    else begin
                        class_idx <= class_idx + 1;
                        state <= S_LOAD_CLASS;
                    end
                end

                S_SAMPLE_DONE: begin
                    pred_label <= best_label;
                    if (best_label == expected_mem[sample_idx]) pass_count <= pass_count + 1;
                    else begin
                        fail_count <= fail_count + 1;
                        if (!mismatch_latched) begin
                            mismatch_latched <= 1'b1;
                            first_mismatch_sample <= sample_idx[15:0];
                            first_mismatch_expected <= expected_mem[sample_idx];
                            first_mismatch_actual <= best_label;
                        end
                    end

                    if (sample_idx == NUM_SAMPLES - 1) state <= S_FINISH;
                    else begin
                        sample_idx <= sample_idx + 1;
                        class_idx <= 0;
                        state <= S_LOAD_CLASS;
                    end
                end

                S_FINISH: begin
                    busy <= 1'b0;
                    done <= 1'b1;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
