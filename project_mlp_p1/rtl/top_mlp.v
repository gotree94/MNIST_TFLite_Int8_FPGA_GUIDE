// P1 Small MLP - integer inference RTL (sequential MAC)
// Architecture: 784 -> 64 -> 32 -> 10
// Integer rule (matches python/make_simple_golden.py):
//   acc = bias + sum(input * weight)
//   hidden: relu(acc) -> arithmetic right shift -> saturate to int8
//   output: argmax(acc_int32)

`timescale 1ns/1ps

module top_mlp #(
    parameter integer IMG_SIZE      = 784,
    parameter integer L1_OUT        = 64,
    parameter integer L2_OUT        = 32,
    parameter integer L3_OUT        = 10,
    parameter integer NUM_SAMPLES   = 10,
    parameter INPUT_MEM      = "../data/input.mem",
    parameter EXPECTED_MEM   = "../data/expected_label.mem",
    parameter W1_MEM         = "../data/params/l1_w.mem",
    parameter B1_MEM         = "../data/params/l1_b.mem",
    parameter W2_MEM         = "../data/params/l2_w.mem",
    parameter B2_MEM         = "../data/params/l2_b.mem",
    parameter W3_MEM         = "../data/params/l3_w.mem",
    parameter B3_MEM         = "../data/params/l3_b.mem",
    parameter [31:0] SHIFT1  = 8,
    parameter [31:0] SHIFT2  = 8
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

    // Memories
    reg signed [7:0]  input_mem    [0:(IMG_SIZE*NUM_SAMPLES)-1];
    reg [3:0]         expected_mem [0:NUM_SAMPLES-1];
    reg signed [7:0]  w1_mem [0:(L1_OUT*IMG_SIZE)-1];
    reg signed [31:0] b1_mem [0:L1_OUT-1];
    reg signed [7:0]  w2_mem [0:(L2_OUT*L1_OUT)-1];
    reg signed [31:0] b2_mem [0:L2_OUT-1];
    reg signed [7:0]  w3_mem [0:(L3_OUT*L2_OUT)-1];
    reg signed [31:0] b3_mem [0:L3_OUT-1];

    reg signed [7:0]  l1_act [0:L1_OUT-1];
    reg signed [7:0]  l2_act [0:L2_OUT-1];

    integer i;
    initial begin
        for (i = 0; i < IMG_SIZE*NUM_SAMPLES; i = i + 1) input_mem[i] = 8'sd0;
        for (i = 0; i < NUM_SAMPLES; i = i + 1) expected_mem[i] = 4'd0;
        for (i = 0; i < L1_OUT*IMG_SIZE; i = i + 1) w1_mem[i] = 0;
        for (i = 0; i < L1_OUT; i = i + 1) begin b1_mem[i] = 0; l1_act[i] = 0; end
        for (i = 0; i < L2_OUT*L1_OUT; i = i + 1) w2_mem[i] = 0;
        for (i = 0; i < L2_OUT; i = i + 1) begin b2_mem[i] = 0; l2_act[i] = 0; end
        for (i = 0; i < L3_OUT*L2_OUT; i = i + 1) w3_mem[i] = 0;
        for (i = 0; i < L3_OUT; i = i + 1) b3_mem[i] = 0;
        $readmemh(INPUT_MEM, input_mem);
        $readmemh(EXPECTED_MEM, expected_mem);
        $readmemh(W1_MEM, w1_mem);
        $readmemh(B1_MEM, b1_mem);
        $readmemh(W2_MEM, w2_mem);
        $readmemh(B2_MEM, b2_mem);
        $readmemh(W3_MEM, w3_mem);
        $readmemh(B3_MEM, b3_mem);
    end

    localparam [3:0]
        S_IDLE    = 4'd0,
        S_L1_INIT = 4'd1,
        S_L1_MAC  = 4'd2,
        S_L1_ACT  = 4'd3,
        S_L2_INIT = 4'd4,
        S_L2_MAC  = 4'd5,
        S_L2_ACT  = 4'd6,
        S_L3_INIT = 4'd7,
        S_L3_MAC  = 4'd8,
        S_L3_ARG  = 4'd9,
        S_COMPARE = 4'd10,
        S_NEXT    = 4'd11,
        S_DONE    = 4'd12;

    reg [3:0] state;
    reg [31:0] n_idx;
    reg [31:0] k_idx;
    reg signed [31:0] acc;
    reg signed [31:0] best_score;
    reg [3:0] best_label;
    reg signed [31:0] shifted;
    reg signed [7:0] sat8;

    function signed [7:0] sat_int8;
        input signed [31:0] v;
        begin
            if (v > 127) sat_int8 = 8'sd127;
            else if (v < -128) sat_int8 = -8'sd128;
            else sat_int8 = v[7:0];
        end
    endfunction

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            busy <= 1'b0;
            done <= 1'b0;
            pred_label <= 0;
            sample_idx <= 0;
            pass_count <= 0;
            fail_count <= 0;
            n_idx <= 0;
            k_idx <= 0;
            acc <= 0;
            best_score <= 0;
            best_label <= 0;
            shifted <= 0;
            sat8 <= 0;
        end else begin
            case (state)
                S_IDLE: begin
                    busy <= 0; done <= 0;
                    if (start) begin
                        busy <= 1;
                        sample_idx <= 0;
                        pass_count <= 0;
                        fail_count <= 0;
                        n_idx <= 0; k_idx <= 0; acc <= 0;
                        state <= S_L1_INIT;
                    end
                end

                S_L1_INIT: begin
                    acc <= b1_mem[n_idx];
                    k_idx <= 0;
                    state <= S_L1_MAC;
                end
                S_L1_MAC: begin
                    acc <= acc + $signed(input_mem[sample_idx*IMG_SIZE + k_idx]) * $signed(w1_mem[n_idx*IMG_SIZE + k_idx]);
                    if (k_idx + 1 >= IMG_SIZE) state <= S_L1_ACT;
                    else k_idx <= k_idx + 1;
                end
                S_L1_ACT: begin
                    if (acc < 0) shifted = 0;
                    else shifted = (acc >>> SHIFT1);
                    sat8 = sat_int8(shifted);
                    l1_act[n_idx] <= sat8;
                    if (n_idx + 1 >= L1_OUT) begin
                        n_idx <= 0; state <= S_L2_INIT;
                    end else begin
                        n_idx <= n_idx + 1; state <= S_L1_INIT;
                    end
                end

                S_L2_INIT: begin
                    acc <= b2_mem[n_idx];
                    k_idx <= 0;
                    state <= S_L2_MAC;
                end
                S_L2_MAC: begin
                    acc <= acc + $signed(l1_act[k_idx]) * $signed(w2_mem[n_idx*L1_OUT + k_idx]);
                    if (k_idx + 1 >= L1_OUT) state <= S_L2_ACT;
                    else k_idx <= k_idx + 1;
                end
                S_L2_ACT: begin
                    if (acc < 0) shifted = 0;
                    else shifted = (acc >>> SHIFT2);
                    sat8 = sat_int8(shifted);
                    l2_act[n_idx] <= sat8;
                    if (n_idx + 1 >= L2_OUT) begin
                        n_idx <= 0; state <= S_L3_INIT;
                    end else begin
                        n_idx <= n_idx + 1; state <= S_L2_INIT;
                    end
                end

                S_L3_INIT: begin
                    acc <= b3_mem[n_idx];
                    k_idx <= 0;
                    state <= S_L3_MAC;
                end
                S_L3_MAC: begin
                    acc <= acc + $signed(l2_act[k_idx]) * $signed(w3_mem[n_idx*L2_OUT + k_idx]);
                    if (k_idx + 1 >= L2_OUT) state <= S_L3_ARG;
                    else k_idx <= k_idx + 1;
                end
                S_L3_ARG: begin
                    if (n_idx == 0) begin
                        best_score <= acc;
                        best_label <= 0;
                    end else if (acc > best_score) begin
                        best_score <= acc;
                        best_label <= n_idx[3:0];
                    end

                    if (n_idx + 1 >= L3_OUT) begin
                        pred_label <= (n_idx == 0) ? 4'd0 : ((acc > best_score) ? n_idx[3:0] : best_label);
                        state <= S_COMPARE;
                    end else begin
                        n_idx <= n_idx + 1;
                        state <= S_L3_INIT;
                    end
                end

                S_COMPARE: begin
                    if (pred_label == expected_mem[sample_idx]) pass_count <= pass_count + 1;
                    else begin
                        fail_count <= fail_count + 1;
                        $display("[MISMATCH] sample=%0d expected=%0d actual=%0d", sample_idx, expected_mem[sample_idx], pred_label);
                    end
                    state <= S_NEXT;
                end

                S_NEXT: begin
                    if (sample_idx + 1 >= NUM_SAMPLES) state <= S_DONE;
                    else begin
                        sample_idx <= sample_idx + 1;
                        n_idx <= 0;
                        k_idx <= 0;
                        state <= S_L1_INIT;
                    end
                end

                S_DONE: begin
                    busy <= 0; done <= 1;
                    state <= S_DONE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
