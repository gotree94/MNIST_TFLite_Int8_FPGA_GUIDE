// P3 BNN - integer/bitwise inference RTL (sequential)
 // Network: 784(bin) -> 128(bin) -> 64(bin) -> 10(score) -> argmax
 // Rule:
 //  - bit 1 => +1, bit 0 => -1
 //  - dot = 2*popcount(xnor(x,w_bits)) - N
 //  - hidden: y = (dot + bias >= 0) ? 1 : 0
 //  - output: score = dot + bias

`timescale 1ns/1ps

module top_bnn #(
    parameter integer IN_DIM      = 784,
    parameter integer FC1_OUT     = 128,
    parameter integer FC2_OUT     = 64,
    parameter integer FC3_OUT     = 10,
    parameter integer NUM_SAMPLES = 10,
    parameter INPUT_MEM  = "../data/input.mem",
    parameter EXPECTED_MEM = "../data/expected_label.mem",
    parameter FC1_W_MEM  = "../data/params/fc1_w.mem",
    parameter FC1_B_MEM  = "../data/params/fc1_b.mem",
    parameter FC2_W_MEM  = "../data/params/fc2_w.mem",
    parameter FC2_B_MEM  = "../data/params/fc2_b.mem",
    parameter FC3_W_MEM  = "../data/params/fc3_w.mem",
    parameter FC3_B_MEM  = "../data/params/fc3_b.mem"
)(
    input  wire clk,
    input  wire rst_n,
    input  wire start,
    output reg  busy,
    output reg  done,
    output reg  [3:0] pred_label,
    output reg  [31:0] sample_idx,
    output reg  [31:0] pass_count,
    output reg  [31:0] fail_count
);

    localparam integer IN_BYTES  = (IN_DIM + 7) / 8;      // 98
    localparam integer FC1_BYTES = (IN_DIM + 7) / 8;      // 98 per neuron
    localparam integer FC2_BYTES = (FC1_OUT + 7) / 8;     // 16
    localparam integer FC3_BYTES = (FC2_OUT + 7) / 8;     // 8

    reg [7:0]  input_mem [0:(IN_BYTES*NUM_SAMPLES)-1];
    reg [3:0]  expected_mem [0:NUM_SAMPLES-1];

    reg [7:0]  fc1_w_mem [0:(FC1_OUT*FC1_BYTES)-1];
    reg signed [31:0] fc1_b_mem [0:FC1_OUT-1];
    reg [7:0]  fc2_w_mem [0:(FC2_OUT*FC2_BYTES)-1];
    reg signed [31:0] fc2_b_mem [0:FC2_OUT-1];
    reg [7:0]  fc3_w_mem [0:(FC3_OUT*FC3_BYTES)-1];
    reg signed [31:0] fc3_b_mem [0:FC3_OUT-1];

    reg [0:FC1_OUT-1] h1_bits;
    reg [0:FC2_OUT-1] h2_bits;

    integer i;
    initial begin
        for (i = 0; i < IN_BYTES*NUM_SAMPLES; i = i + 1) input_mem[i] = 8'h00;
        for (i = 0; i < NUM_SAMPLES; i = i + 1) expected_mem[i] = 4'd0;
        for (i = 0; i < FC1_OUT*FC1_BYTES; i = i + 1) fc1_w_mem[i] = 0;
        for (i = 0; i < FC2_OUT*FC2_BYTES; i = i + 1) fc2_w_mem[i] = 0;
        for (i = 0; i < FC3_OUT*FC3_BYTES; i = i + 1) fc3_w_mem[i] = 0;
        for (i = 0; i < FC1_OUT; i = i + 1) fc1_b_mem[i] = 0;
        for (i = 0; i < FC2_OUT; i = i + 1) fc2_b_mem[i] = 0;
        for (i = 0; i < FC3_OUT; i = i + 1) fc3_b_mem[i] = 0;
        h1_bits = {FC1_OUT{1'b0}};
        h2_bits = {FC2_OUT{1'b0}};

        $readmemh(INPUT_MEM, input_mem);
        $readmemh(EXPECTED_MEM, expected_mem);
        $readmemh(FC1_W_MEM, fc1_w_mem);
        $readmemh(FC1_B_MEM, fc1_b_mem);
        $readmemh(FC2_W_MEM, fc2_w_mem);
        $readmemh(FC2_B_MEM, fc2_b_mem);
        $readmemh(FC3_W_MEM, fc3_w_mem);
        $readmemh(FC3_B_MEM, fc3_b_mem);
    end

    localparam [3:0]
        S_IDLE      = 4'd0,
        S_L1_INIT   = 4'd1,
        S_L1_MAC    = 4'd2,
        S_L1_ACT    = 4'd3,
        S_L2_INIT   = 4'd4,
        S_L2_MAC    = 4'd5,
        S_L2_ACT    = 4'd6,
        S_L3_INIT   = 4'd7,
        S_L3_MAC    = 4'd8,
        S_L3_ARG    = 4'd9,
        S_COMPARE   = 4'd10,
        S_NEXT      = 4'd11,
        S_DONE      = 4'd12;

    reg [3:0] state;
    reg [31:0] n_idx;
    reg [31:0] bit_idx;
    reg [31:0] byte_idx;
    reg [2:0]  bit_in_byte;
    reg signed [31:0] popcount_eq;
    reg signed [31:0] dot_val;
    reg signed [31:0] score_val;
    reg signed [31:0] best_score;
    reg [3:0] best_label;

    function integer popcount8;
        input [7:0] v;
        integer k;
        begin
            popcount8 = 0;
            for (k = 0; k < 8; k = k + 1)
                popcount8 = popcount8 + v[k];
        end
    endfunction

    function [7:0] xnor_byte;
        input [7:0] a;
        input [7:0] b;
        begin
            xnor_byte = ~(a ^ b);
        end
    endfunction

    wire [7:0] in_byte_cur = input_mem[sample_idx * IN_BYTES + byte_idx];
    wire [7:0] fc1_w_byte_cur = fc1_w_mem[n_idx * FC1_BYTES + byte_idx];
    wire [7:0] fc2_w_byte_cur = fc2_w_mem[n_idx * FC2_BYTES + byte_idx];
    wire [7:0] fc3_w_byte_cur = fc3_w_mem[n_idx * FC3_BYTES + byte_idx];

    wire x_in_bit = in_byte_cur[7 - bit_in_byte];
    wire w1_bit   = fc1_w_byte_cur[7 - bit_in_byte];
    wire h1_bit   = h1_bits[bit_idx];
    wire w2_bit   = fc2_w_byte_cur[7 - bit_in_byte];
    wire h2_bit   = h2_bits[bit_idx];
    wire w3_bit   = fc3_w_byte_cur[7 - bit_in_byte];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            busy <= 0; done <= 0;
            pred_label <= 0; sample_idx <= 0; pass_count <= 0; fail_count <= 0;
            n_idx <= 0; bit_idx <= 0; byte_idx <= 0; bit_in_byte <= 0;
            popcount_eq <= 0; dot_val <= 0; score_val <= 0; best_score <= 0; best_label <= 0;
            h1_bits <= {FC1_OUT{1'b0}};
            h2_bits <= {FC2_OUT{1'b0}};
        end else begin
            case (state)
                S_IDLE: begin
                    done <= 1'b0;
                    if (start) begin
                        busy <= 1'b1;
                        sample_idx <= 0;
                        pass_count <= 0;
                        fail_count <= 0;
                        n_idx <= 0;
                        state <= S_L1_INIT;
                    end
                end

                // Layer 1: 784 -> 128
                S_L1_INIT: begin
                    bit_idx <= 0;
                    byte_idx <= 0;
                    bit_in_byte <= 0;
                    popcount_eq <= 0;
                    state <= S_L1_MAC;
                end
                S_L1_MAC: begin
                    // process one bit per cycle (simple, deterministic)
                    popcount_eq <= popcount_eq + ((x_in_bit == w1_bit) ? 1 : 0);
                    if (bit_idx == IN_DIM - 1) begin
                        state <= S_L1_ACT;
                    end else begin
                        bit_idx <= bit_idx + 1;
                        if (bit_in_byte == 3'd7) begin
                            bit_in_byte <= 0;
                            byte_idx <= byte_idx + 1;
                        end else begin
                            bit_in_byte <= bit_in_byte + 1;
                        end
                    end
                end
                S_L1_ACT: begin
                    dot_val = (2 * popcount_eq) - IN_DIM;
                    score_val = dot_val + fc1_b_mem[n_idx];
                    h1_bits[n_idx] <= (score_val >= 0);
                    if (n_idx == FC1_OUT - 1) begin
                        n_idx <= 0;
                        state <= S_L2_INIT;
                    end else begin
                        n_idx <= n_idx + 1;
                        state <= S_L1_INIT;
                    end
                end

                // Layer 2: 128 -> 64
                S_L2_INIT: begin
                    bit_idx <= 0;
                    byte_idx <= 0;
                    bit_in_byte <= 0;
                    popcount_eq <= 0;
                    state <= S_L2_MAC;
                end
                S_L2_MAC: begin
                    popcount_eq <= popcount_eq + ((h1_bit == w2_bit) ? 1 : 0);
                    if (bit_idx == FC1_OUT - 1) begin
                        state <= S_L2_ACT;
                    end else begin
                        bit_idx <= bit_idx + 1;
                        if (bit_in_byte == 3'd7) begin
                            bit_in_byte <= 0;
                            byte_idx <= byte_idx + 1;
                        end else begin
                            bit_in_byte <= bit_in_byte + 1;
                        end
                    end
                end
                S_L2_ACT: begin
                    dot_val = (2 * popcount_eq) - FC1_OUT;
                    score_val = dot_val + fc2_b_mem[n_idx];
                    h2_bits[n_idx] <= (score_val >= 0);
                    if (n_idx == FC2_OUT - 1) begin
                        n_idx <= 0;
                        state <= S_L3_INIT;
                    end else begin
                        n_idx <= n_idx + 1;
                        state <= S_L2_INIT;
                    end
                end

                // Layer 3: 64 -> 10 (scores)
                S_L3_INIT: begin
                    bit_idx <= 0;
                    byte_idx <= 0;
                    bit_in_byte <= 0;
                    popcount_eq <= 0;
                    state <= S_L3_MAC;
                end
                S_L3_MAC: begin
                    popcount_eq <= popcount_eq + ((h2_bit == w3_bit) ? 1 : 0);
                    if (bit_idx == FC2_OUT - 1) begin
                        state <= S_L3_ARG;
                    end else begin
                        bit_idx <= bit_idx + 1;
                        if (bit_in_byte == 3'd7) begin
                            bit_in_byte <= 0;
                            byte_idx <= byte_idx + 1;
                        end else begin
                            bit_in_byte <= bit_in_byte + 1;
                        end
                    end
                end
                S_L3_ARG: begin
                    dot_val = (2 * popcount_eq) - FC2_OUT;
                    score_val = dot_val + fc3_b_mem[n_idx];
                    if (n_idx == 0) begin
                        best_score <= score_val;
                        best_label <= 0;
                    end else if (score_val > best_score) begin
                        best_score <= score_val;
                        best_label <= n_idx[3:0];
                    end

                    if (n_idx == FC3_OUT - 1) begin
                        state <= S_COMPARE;
                    end else begin
                        n_idx <= n_idx + 1;
                        state <= S_L3_INIT;
                    end
                end

                S_COMPARE: begin
                    pred_label <= best_label;
                    if (best_label == expected_mem[sample_idx]) pass_count <= pass_count + 1;
                    else fail_count <= fail_count + 1;
                    state <= S_NEXT;
                end

                S_NEXT: begin
                    if (sample_idx == NUM_SAMPLES - 1) begin
                        state <= S_DONE;
                    end else begin
                        sample_idx <= sample_idx + 1;
                        n_idx <= 0;
                        state <= S_L1_INIT;
                    end
                end

                S_DONE: begin
                    busy <= 1'b0;
                    done <= 1'b1;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
