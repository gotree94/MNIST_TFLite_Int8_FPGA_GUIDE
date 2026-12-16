// P4 Decision Tree (single tree) - Verilog-2001
// Node format (4 x 32-bit words per node):
//   word0: [31]=valid, [30]=is_leaf, [7:0]=class label
//   word1: feature index (0..783)
//   word2: threshold (0..255)
//   word3: [15:0]=left index, [31:16]=right index
// Rule: if pixel[feature] <= threshold -> left else right

`timescale 1ns/1ps

module top_tree #(
    parameter integer INPUT_DIM   = 784,
    parameter integer MAX_NODES   = 256,
    parameter integer NUM_SAMPLES = 10,
    parameter [1023:0] INPUT_MEM      = "../data/input.mem",
    parameter [1023:0] EXPECTED_MEM   = "../data/expected_label.mem",
    parameter [1023:0] NODES_MEM      = "../data/params/nodes.mem"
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
    localparam [2:0] S_LOAD_NODE  = 3'd1;
    localparam [2:0] S_EVAL       = 3'd2;
    localparam [2:0] S_NEXT       = 3'd3;
    localparam [2:0] S_SAMPLE_DONE= 3'd4;
    localparam [2:0] S_FINISH     = 3'd5;

    reg [2:0] state;

    reg [7:0]  input_mem [0:INPUT_DIM*NUM_SAMPLES-1];
    reg [31:0] nodes_mem [0:MAX_NODES*4-1];
    reg [3:0]  expected_mem [0:NUM_SAMPLES-1];

    reg [15:0] node_idx;
    reg [31:0] step_count;

    reg [31:0] w0;
    reg [31:0] w1;
    reg [31:0] w2;
    reg [31:0] w3;

    wire is_leaf;
    wire [3:0] leaf_label;
    wire [15:0] feature_idx;
    wire [7:0] threshold;
    wire [15:0] left_idx;
    wire [15:0] right_idx;

    assign is_leaf     = w0[30];
    assign leaf_label  = w0[3:0];
    assign feature_idx = w1[15:0];
    assign threshold   = w2[7:0];
    assign left_idx    = w3[15:0];
    assign right_idx   = w3[31:16];

    wire [31:0] sample_base;
    assign sample_base = sample_idx * INPUT_DIM;

    wire [7:0] pixel_val;
    assign pixel_val = input_mem[sample_base + feature_idx];

    reg [15:0] first_mismatch_sample;
    reg [3:0]  first_mismatch_expected;
    reg [3:0]  first_mismatch_actual;
    reg        mismatch_latched;

    initial begin
        $readmemh(INPUT_MEM, input_mem);
        $readmemh(EXPECTED_MEM, expected_mem);
        $readmemh(NODES_MEM, nodes_mem);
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
            node_idx <= 16'd0;
            step_count <= 32'd0;
            w0 <= 32'd0;
            w1 <= 32'd0;
            w2 <= 32'd0;
            w3 <= 32'd0;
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
                        node_idx <= 16'd0;
                        step_count <= 32'd0;
                        mismatch_latched <= 1'b0;
                        state <= S_LOAD_NODE;
                    end
                end

                S_LOAD_NODE: begin
                    w0 <= nodes_mem[{node_idx, 2'b00}];
                    w1 <= nodes_mem[{node_idx, 2'b01}];
                    w2 <= nodes_mem[{node_idx, 2'b10}];
                    w3 <= nodes_mem[{node_idx, 2'b11}];
                    step_count <= step_count + 1;
                    state <= S_EVAL;
                end

                S_EVAL: begin
                    if (is_leaf) begin
                        pred_label <= leaf_label;
                        state <= S_SAMPLE_DONE;
                    end else begin
                        // Compare using registered w1/w2/w3 and combinational pixel read.
                        if (pixel_val <= threshold)
                            node_idx <= left_idx;
                        else
                            node_idx <= right_idx;
                        state <= S_NEXT;
                    end
                end

                S_NEXT: begin
                    // Guard against malformed trees.
                    if (step_count > 32'd4096) begin
                        pred_label <= 4'd0;
                        state <= S_SAMPLE_DONE;
                    end else begin
                        state <= S_LOAD_NODE;
                    end
                end

                S_SAMPLE_DONE: begin
                    if (pred_label == expected_mem[sample_idx]) begin
                        pass_count <= pass_count + 1;
                    end else begin
                        fail_count <= fail_count + 1;
                        if (!mismatch_latched) begin
                            mismatch_latched <= 1'b1;
                            first_mismatch_sample <= sample_idx[15:0];
                            first_mismatch_expected <= expected_mem[sample_idx];
                            first_mismatch_actual <= pred_label;
                        end
                    end

                    if (sample_idx == NUM_SAMPLES - 1) begin
                        state <= S_FINISH;
                    end else begin
                        sample_idx <= sample_idx + 1;
                        node_idx <= 16'd0;
                        step_count <= 32'd0;
                        state <= S_LOAD_NODE;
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
