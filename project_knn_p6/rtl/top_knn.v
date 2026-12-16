// P6 mini k-NN (k=1, L1 distance) - Verilog-2001
//
// Sequential search over 50 prototypes x 784 pixels.
// Pixel rule: raw uint8 (0..255).
// Distance rule: L1 = sum(abs(sample_pixel - proto_pixel)).
// Tie rule: strict '<' keeps the smaller prototype index.

`timescale 1ns/1ps

module top_knn #(
    parameter integer INPUT_DIM   = 784,
    parameter integer NUM_PROTOS  = 50,
    parameter integer NUM_SAMPLES = 10,
    parameter [1023:0] INPUT_MEM         = "../data/input.mem",
    parameter [1023:0] EXPECTED_MEM      = "../data/expected_label.mem",
    parameter [1023:0] EXPECTED_DIST_MEM = "../data/expected_dist.mem",
    parameter [1023:0] PROTO_MEM         = "../data/prototypes.mem",
    parameter [1023:0] PROTO_LABEL_MEM   = "../data/prototype_labels.mem"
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

    localparam [2:0] S_IDLE       = 3'd0;
    localparam [2:0] S_RESET_PRO  = 3'd1;
    localparam [2:0] S_ACCUM      = 3'd2;
    localparam [2:0] S_PROTO_DONE = 3'd3;
    localparam [2:0] S_SAMPLE_DONE= 3'd4;
    localparam [2:0] S_FINISH     = 3'd5;

    reg [2:0] state;

    reg [7:0]  input_mem [0:INPUT_DIM*NUM_SAMPLES-1];
    reg [7:0]  proto_mem [0:INPUT_DIM*NUM_PROTOS-1];
    reg [3:0]  proto_label_mem [0:NUM_PROTOS-1];
    reg [3:0]  expected_mem [0:NUM_SAMPLES-1];
    reg [31:0] expected_dist_mem [0:NUM_SAMPLES-1];

    integer proto_idx;
    integer pix_idx;
    reg [31:0] dist_acc;
    reg [31:0] min_dist;
    reg [15:0] min_idx;
    reg [3:0]  best_label;

    reg [15:0] first_mismatch_sample;
    reg [3:0]  first_mismatch_expected;
    reg [3:0]  first_mismatch_actual;
    reg [31:0] first_mismatch_exp_dist;
    reg [31:0] first_mismatch_act_dist;
    reg        mismatch_latched;

    wire [31:0] sample_base;
    wire [31:0] proto_base;
    assign sample_base = sample_idx * INPUT_DIM;
    assign proto_base  = proto_idx * INPUT_DIM;

    wire [7:0] in_px;
    wire [7:0] pr_px;
    assign in_px = input_mem[sample_base + pix_idx];
    assign pr_px = proto_mem[proto_base + pix_idx];

    wire [8:0] diff_u;
    assign diff_u = (in_px >= pr_px) ? ({1'b0, in_px} - {1'b0, pr_px})
                                     : ({1'b0, pr_px} - {1'b0, in_px});

    initial begin
        $readmemh(INPUT_MEM, input_mem);
        $readmemh(EXPECTED_MEM, expected_mem);
        $readmemh(EXPECTED_DIST_MEM, expected_dist_mem);
        $readmemh(PROTO_MEM, proto_mem);
        $readmemh(PROTO_LABEL_MEM, proto_label_mem);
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
            proto_idx <= 0;
            pix_idx <= 0;
            dist_acc <= 32'd0;
            min_dist <= 32'hFFFFFFFF;
            min_idx <= 16'd0;
            best_label <= 4'd0;
            first_mismatch_sample <= 16'd0;
            first_mismatch_expected <= 4'd0;
            first_mismatch_actual <= 4'd0;
            first_mismatch_exp_dist <= 32'd0;
            first_mismatch_act_dist <= 32'd0;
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
                        proto_idx <= 0;
                        pix_idx <= 0;
                        dist_acc <= 32'd0;
                        min_dist <= 32'hFFFFFFFF;
                        min_idx <= 16'd0;
                        best_label <= 4'd0;
                        mismatch_latched <= 1'b0;
                        state <= S_RESET_PRO;
                    end
                end

                S_RESET_PRO: begin
                    dist_acc <= 32'd0;
                    pix_idx <= 0;
                    state <= S_ACCUM;
                end

                S_ACCUM: begin
                    dist_acc <= dist_acc + {23'd0, diff_u};
                    if (pix_idx == INPUT_DIM - 1) begin
                        state <= S_PROTO_DONE;
                    end else begin
                        pix_idx <= pix_idx + 1;
                    end
                end

                S_PROTO_DONE: begin
                    // Strict minimum keeps earlier prototype on ties.
                    if (dist_acc < min_dist) begin
                        min_dist <= dist_acc;
                        min_idx <= proto_idx[15:0];
                        best_label <= proto_label_mem[proto_idx];
                    end

                    if (proto_idx == NUM_PROTOS - 1) begin
                        state <= S_SAMPLE_DONE;
                    end else begin
                        proto_idx <= proto_idx + 1;
                        state <= S_RESET_PRO;
                    end
                end

                S_SAMPLE_DONE: begin
                    pred_label <= best_label;

                    if ((best_label == expected_mem[sample_idx]) &&
                        (min_dist == expected_dist_mem[sample_idx])) begin
                        pass_count <= pass_count + 1;
                    end else begin
                        fail_count <= fail_count + 1;
                        if (!mismatch_latched) begin
                            mismatch_latched <= 1'b1;
                            first_mismatch_sample <= sample_idx[15:0];
                            first_mismatch_expected <= expected_mem[sample_idx];
                            first_mismatch_actual <= best_label;
                            first_mismatch_exp_dist <= expected_dist_mem[sample_idx];
                            first_mismatch_act_dist <= min_dist;
                        end
                    end

                    if (sample_idx == NUM_SAMPLES - 1) begin
                        state <= S_FINISH;
                    end else begin
                        sample_idx <= sample_idx + 1;
                        proto_idx <= 0;
                        min_dist <= 32'hFFFFFFFF;
                        min_idx <= 16'd0;
                        best_label <= 4'd0;
                        state <= S_RESET_PRO;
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
