// P2 Small CNN (LeNet-5 style, valid conv) - integer inference RTL (sequential)
 // 28x28x1 -> Conv1(5x5,6) -> ReLU+Shift -> AvgPool(2x2)
 //         -> Conv2(5x5,16)-> ReLU+Shift -> AvgPool(2x2)
 //         -> FC(120) -> ReLU+Shift -> FC(84) -> ReLU+Shift -> FC(10) -> Argmax
 //
 // Quantization rule (matches python export/golden):
 // - input int8
 // - hidden: acc=int32 bias + sum(int8*int8), ReLU, arithmetic >> shift, saturate int8
 // - avgpool: integer average of 2x2 window (sum/4)
 // - output: argmax(int32 score)

`timescale 1ns/1ps

module top_cnn #(
    parameter integer IMG_H        = 28,
    parameter integer IMG_W        = 28,
    parameter integer IMG_C        = 1,
    parameter integer CONV1_OUT    = 6,
    parameter integer CONV1_K      = 5,
    parameter integer CONV2_OUT    = 16,
    parameter integer CONV2_K      = 5,
    parameter integer FC1_OUT      = 120,
    parameter integer FC2_OUT      = 84,
    parameter integer FC3_OUT      = 10,
    parameter integer NUM_SAMPLES  = 10,
    parameter INPUT_MEM     = "../data/input.mem",
    parameter EXPECTED_MEM  = "../data/expected_label.mem",
    parameter C1_W_MEM      = "../data/params/conv1_w.mem",
    parameter C1_B_MEM      = "../data/params/conv1_b.mem",
    parameter C2_W_MEM      = "../data/params/conv2_w.mem",
    parameter C2_B_MEM      = "../data/params/conv2_b.mem",
    parameter FC1_W_MEM     = "../data/params/fc1_w.mem",
    parameter FC1_B_MEM     = "../data/params/fc1_b.mem",
    parameter FC2_W_MEM     = "../data/params/fc2_w.mem",
    parameter FC2_B_MEM     = "../data/params/fc2_b.mem",
    parameter FC3_W_MEM     = "../data/params/out_w.mem",
    parameter FC3_B_MEM     = "../data/params/out_b.mem",
    parameter [31:0] SHIFT1 = 8,
    parameter [31:0] SHIFT2 = 8,
    parameter [31:0] SHIFT3 = 8,
    parameter [31:0] SHIFT4 = 8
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

    localparam integer IMG_SIZE = IMG_H * IMG_W * IMG_C; // 784
    localparam integer C1_H = IMG_H - CONV1_K + 1;       // 24
    localparam integer C1_W = IMG_W - CONV1_K + 1;       // 24
    localparam integer P1_H = C1_H / 2;                  // 12
    localparam integer P1_W = C1_W / 2;                  // 12
    localparam integer C2_H = P1_H - CONV2_K + 1;        // 8
    localparam integer C2_W = P1_W - CONV2_K + 1;        // 8
    localparam integer P2_H = C2_H / 2;                  // 4
    localparam integer P2_W = C2_W / 2;                  // 4
    localparam integer FLAT_SIZE = P2_H * P2_W * CONV2_OUT; // 256

    // Memories / params
    reg signed [7:0]  input_mem [0:(IMG_SIZE*NUM_SAMPLES)-1];
    reg [3:0]         expected_mem [0:NUM_SAMPLES-1];

    reg signed [7:0]  c1_w_mem [0:(CONV1_OUT*CONV1_K*CONV1_K*IMG_C)-1];
    reg signed [31:0] c1_b_mem [0:CONV1_OUT-1];
    reg signed [7:0]  c2_w_mem [0:(CONV2_OUT*CONV2_K*CONV2_K*CONV1_OUT)-1];
    reg signed [31:0] c2_b_mem [0:CONV2_OUT-1];
    reg signed [7:0]  fc1_w_mem [0:(FC1_OUT*FLAT_SIZE)-1];
    reg signed [31:0] fc1_b_mem [0:FC1_OUT-1];
    reg signed [7:0]  fc2_w_mem [0:(FC2_OUT*FC1_OUT)-1];
    reg signed [31:0] fc2_b_mem [0:FC2_OUT-1];
    reg signed [7:0]  fc3_w_mem [0:(FC3_OUT*FC2_OUT)-1];
    reg signed [31:0] fc3_b_mem [0:FC3_OUT-1];

    // Feature maps / activations
    reg signed [7:0] c1_act  [0:(C1_H*C1_W*CONV1_OUT)-1]; // 3456
    reg signed [7:0] p1_act  [0:(P1_H*P1_W*CONV1_OUT)-1]; // 864
    reg signed [7:0] c2_act  [0:(C2_H*C2_W*CONV2_OUT)-1]; // 1024
    reg signed [7:0] p2_act  [0:(P2_H*P2_W*CONV2_OUT)-1]; // 256
    reg signed [7:0] fc1_act [0:FC1_OUT-1];
    reg signed [7:0] fc2_act [0:FC2_OUT-1];

    integer i;
    initial begin
        for (i = 0; i < IMG_SIZE*NUM_SAMPLES; i = i + 1) input_mem[i] = 8'sd0;
        for (i = 0; i < NUM_SAMPLES; i = i + 1) expected_mem[i] = 4'd0;
        for (i = 0; i < CONV1_OUT*CONV1_K*CONV1_K*IMG_C; i = i + 1) c1_w_mem[i] = 0;
        for (i = 0; i < CONV1_OUT; i = i + 1) c1_b_mem[i] = 0;
        for (i = 0; i < CONV2_OUT*CONV2_K*CONV2_K*CONV1_OUT; i = i + 1) c2_w_mem[i] = 0;
        for (i = 0; i < CONV2_OUT; i = i + 1) c2_b_mem[i] = 0;
        for (i = 0; i < FC1_OUT*FLAT_SIZE; i = i + 1) fc1_w_mem[i] = 0;
        for (i = 0; i < FC1_OUT; i = i + 1) begin fc1_b_mem[i] = 0; fc1_act[i] = 0; end
        for (i = 0; i < FC2_OUT*FC1_OUT; i = i + 1) fc2_w_mem[i] = 0;
        for (i = 0; i < FC2_OUT; i = i + 1) begin fc2_b_mem[i] = 0; fc2_act[i] = 0; end
        for (i = 0; i < FC3_OUT*FC2_OUT; i = i + 1) fc3_w_mem[i] = 0;
        for (i = 0; i < FC3_OUT; i = i + 1) fc3_b_mem[i] = 0;
        for (i = 0; i < C1_H*C1_W*CONV1_OUT; i = i + 1) c1_act[i] = 0;
        for (i = 0; i < P1_H*P1_W*CONV1_OUT; i = i + 1) p1_act[i] = 0;
        for (i = 0; i < C2_H*C2_W*CONV2_OUT; i = i + 1) c2_act[i] = 0;
        for (i = 0; i < P2_H*P2_W*CONV2_OUT; i = i + 1) p2_act[i] = 0;

        $readmemh(INPUT_MEM, input_mem);
        $readmemh(EXPECTED_MEM, expected_mem);
        $readmemh(C1_W_MEM, c1_w_mem);
        $readmemh(C1_B_MEM, c1_b_mem);
        $readmemh(C2_W_MEM, c2_w_mem);
        $readmemh(C2_B_MEM, c2_b_mem);
        $readmemh(FC1_W_MEM, fc1_w_mem);
        $readmemh(FC1_B_MEM, fc1_b_mem);
        $readmemh(FC2_W_MEM, fc2_w_mem);
        $readmemh(FC2_B_MEM, fc2_b_mem);
        $readmemh(FC3_W_MEM, fc3_w_mem);
        $readmemh(FC3_B_MEM, fc3_b_mem);
    end

    localparam [4:0]
        S_IDLE      = 5'd0,
        S_C1_INIT   = 5'd1,
        S_C1_MAC    = 5'd2,
        S_C1_WRITE  = 5'd3,
        S_P1        = 5'd4,
        S_C2_INIT   = 5'd5,
        S_C2_MAC    = 5'd6,
        S_C2_WRITE  = 5'd7,
        S_P2        = 5'd8,
        S_FC1_INIT  = 5'd9,
        S_FC1_MAC   = 5'd10,
        S_FC1_ACT   = 5'd11,
        S_FC2_INIT  = 5'd12,
        S_FC2_MAC   = 5'd13,
        S_FC2_ACT   = 5'd14,
        S_FC3_INIT  = 5'd15,
        S_FC3_MAC   = 5'd16,
        S_FC3_ARG   = 5'd17,
        S_COMPARE   = 5'd18,
        S_NEXT      = 5'd19,
        S_DONE      = 5'd20;

    reg [4:0] state;
    reg [31:0] oc, oy, ox, ky, kx, ic;
    reg [31:0] n_idx;
    reg signed [31:0] acc;
    reg signed [31:0] best_score;
    reg [3:0] best_label;
    reg signed [31:0] shifted;
    reg signed [7:0] sat8;
    reg signed [31:0] pool_sum;

    function signed [7:0] sat_int8;
        input signed [31:0] v;
        begin
            if (v > 127) sat_int8 = 8'sd127;
            else if (v < -128) sat_int8 = -8'sd128;
            else sat_int8 = v[7:0];
        end
    endfunction

    function integer c1_w_idx;
        input integer oc_i; input integer ky_i; input integer kx_i; input integer ic_i;
        begin c1_w_idx = ((oc_i * CONV1_K + ky_i) * CONV1_K + kx_i) * IMG_C + ic_i; end
    endfunction
    function integer c2_w_idx;
        input integer oc_i; input integer ky_i; input integer kx_i; input integer ic_i;
        begin c2_w_idx = ((oc_i * CONV2_K + ky_i) * CONV2_K + kx_i) * CONV1_OUT + ic_i; end
    endfunction
    function integer in_idx;
        input integer sample_i; input integer y_i; input integer x_i; input integer c_i;
        begin in_idx = ((sample_i * IMG_H + y_i) * IMG_W + x_i) * IMG_C + c_i; end
    endfunction
    function integer c1_idx;
        input integer y_i; input integer x_i; input integer c_i;
        begin c1_idx = (y_i * C1_W + x_i) * CONV1_OUT + c_i; end
    endfunction
    function integer p1_idx;
        input integer y_i; input integer x_i; input integer c_i;
        begin p1_idx = (y_i * P1_W + x_i) * CONV1_OUT + c_i; end
    endfunction
    function integer c2_idx;
        input integer y_i; input integer x_i; input integer c_i;
        begin c2_idx = (y_i * C2_W + x_i) * CONV2_OUT + c_i; end
    endfunction
    function integer p2_idx;
        input integer y_i; input integer x_i; input integer c_i;
        begin p2_idx = (y_i * P2_W + x_i) * CONV2_OUT + c_i; end
    endfunction

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            busy <= 1'b0; done <= 1'b0;
            pred_label <= 0; sample_idx <= 0; pass_count <= 0; fail_count <= 0;
            oc <= 0; oy <= 0; ox <= 0; ky <= 0; kx <= 0; ic <= 0; n_idx <= 0;
            acc <= 0; best_score <= 0; best_label <= 0; shifted <= 0; sat8 <= 0; pool_sum <= 0;
        end else begin
            case (state)
                S_IDLE: begin
                    done <= 1'b0;
                    if (start) begin
                        busy <= 1'b1;
                        sample_idx <= 0; pass_count <= 0; fail_count <= 0;
                        oc <= 0; oy <= 0; ox <= 0; ky <= 0; kx <= 0; ic <= 0;
                        state <= S_C1_INIT;
                    end
                end

                // Conv1: (28x28x1) valid 5x5 -> 24x24x6
                S_C1_INIT: begin
                    acc <= c1_b_mem[oc];
                    ky <= 0; kx <= 0; ic <= 0;
                    state <= S_C1_MAC;
                end
                S_C1_MAC: begin
                    acc <= acc + $signed(input_mem[in_idx(sample_idx, oy + ky, ox + kx, ic)]) * $signed(c1_w_mem[c1_w_idx(oc, ky, kx, ic)]);
                    if (ic == IMG_C - 1 && kx == CONV1_K - 1 && ky == CONV1_K - 1) begin
                        state <= S_C1_WRITE;
                    end else begin
                        if (ic == IMG_C - 1) begin
                            ic <= 0;
                            if (kx == CONV1_K - 1) begin kx <= 0; ky <= ky + 1; end
                            else begin kx <= kx + 1; end
                        end else begin
                            ic <= ic + 1;
                        end
                    end
                end
                S_C1_WRITE: begin
                    shifted = (acc < 0) ? 0 : (acc >>> SHIFT1);
                    sat8 = sat_int8(shifted);
                    c1_act[c1_idx(oy, ox, oc)] <= sat8;
                    if (ox == C1_W - 1 && oy == C1_H - 1 && oc == CONV1_OUT - 1) begin
                        oc <= 0; oy <= 0; ox <= 0; ic <= 0;
                        state <= S_P1;
                    end else begin
                        if (ox == C1_W - 1) begin
                            ox <= 0;
                            if (oy == C1_H - 1) begin oy <= 0; oc <= oc + 1; end
                            else begin oy <= oy + 1; end
                        end else begin
                            ox <= ox + 1;
                        end
                        state <= S_C1_INIT;
                    end
                end

                // AvgPool1: 24x24x6 -> 12x12x6
                S_P1: begin
                    pool_sum = $signed(c1_act[c1_idx(oy*2,     ox*2,     ic)]) +
                               $signed(c1_act[c1_idx(oy*2,     ox*2 + 1, ic)]) +
                               $signed(c1_act[c1_idx(oy*2 + 1, ox*2,     ic)]) +
                               $signed(c1_act[c1_idx(oy*2 + 1, ox*2 + 1, ic)]);
                    p1_act[p1_idx(oy, ox, ic)] <= sat_int8(pool_sum / 4);
                    if (ic == CONV1_OUT - 1 && ox == P1_W - 1 && oy == P1_H - 1) begin
                        oc <= 0; oy <= 0; ox <= 0; ky <= 0; kx <= 0; ic <= 0;
                        state <= S_C2_INIT;
                    end else begin
                        if (ic == CONV1_OUT - 1) begin
                            ic <= 0;
                            if (ox == P1_W - 1) begin ox <= 0; oy <= oy + 1; end
                            else begin ox <= ox + 1; end
                        end else begin
                            ic <= ic + 1;
                        end
                    end
                end

                // Conv2: 12x12x6 valid 5x5 -> 8x8x16
                S_C2_INIT: begin
                    acc <= c2_b_mem[oc];
                    ky <= 0; kx <= 0; ic <= 0;
                    state <= S_C2_MAC;
                end
                S_C2_MAC: begin
                    acc <= acc + $signed(p1_act[p1_idx(oy + ky, ox + kx, ic)]) * $signed(c2_w_mem[c2_w_idx(oc, ky, kx, ic)]);
                    if (ic == CONV1_OUT - 1 && kx == CONV2_K - 1 && ky == CONV2_K - 1) begin
                        state <= S_C2_WRITE;
                    end else begin
                        if (ic == CONV1_OUT - 1) begin
                            ic <= 0;
                            if (kx == CONV2_K - 1) begin kx <= 0; ky <= ky + 1; end
                            else begin kx <= kx + 1; end
                        end else begin
                            ic <= ic + 1;
                        end
                    end
                end
                S_C2_WRITE: begin
                    shifted = (acc < 0) ? 0 : (acc >>> SHIFT2);
                    sat8 = sat_int8(shifted);
                    c2_act[c2_idx(oy, ox, oc)] <= sat8;
                    if (ox == C2_W - 1 && oy == C2_H - 1 && oc == CONV2_OUT - 1) begin
                        oc <= 0; oy <= 0; ox <= 0; ic <= 0;
                        state <= S_P2;
                    end else begin
                        if (ox == C2_W - 1) begin
                            ox <= 0;
                            if (oy == C2_H - 1) begin oy <= 0; oc <= oc + 1; end
                            else begin oy <= oy + 1; end
                        end else begin
                            ox <= ox + 1;
                        end
                        state <= S_C2_INIT;
                    end
                end

                // AvgPool2: 8x8x16 -> 4x4x16
                S_P2: begin
                    pool_sum = $signed(c2_act[c2_idx(oy*2,     ox*2,     ic)]) +
                               $signed(c2_act[c2_idx(oy*2,     ox*2 + 1, ic)]) +
                               $signed(c2_act[c2_idx(oy*2 + 1, ox*2,     ic)]) +
                               $signed(c2_act[c2_idx(oy*2 + 1, ox*2 + 1, ic)]);
                    p2_act[p2_idx(oy, ox, ic)] <= sat_int8(pool_sum / 4);
                    if (ic == CONV2_OUT - 1 && ox == P2_W - 1 && oy == P2_H - 1) begin
                        n_idx <= 0; oc <= 0;
                        state <= S_FC1_INIT;
                    end else begin
                        if (ic == CONV2_OUT - 1) begin
                            ic <= 0;
                            if (ox == P2_W - 1) begin ox <= 0; oy <= oy + 1; end
                            else begin ox <= ox + 1; end
                        end else begin
                            ic <= ic + 1;
                        end
                    end
                end

                // FC1: 256 -> 120
                S_FC1_INIT: begin
                    acc <= fc1_b_mem[n_idx];
                    kx <= 0;
                    state <= S_FC1_MAC;
                end
                S_FC1_MAC: begin
                    acc <= acc + $signed(p2_act[kx]) * $signed(fc1_w_mem[n_idx * FLAT_SIZE + kx]);
                    if (kx == FLAT_SIZE - 1) state <= S_FC1_ACT;
                    else kx <= kx + 1;
                end
                S_FC1_ACT: begin
                    shifted = (acc < 0) ? 0 : (acc >>> SHIFT3);
                    fc1_act[n_idx] <= sat_int8(shifted);
                    if (n_idx == FC1_OUT - 1) begin
                        n_idx <= 0;
                        state <= S_FC2_INIT;
                    end else begin
                        n_idx <= n_idx + 1;
                        state <= S_FC1_INIT;
                    end
                end

                // FC2: 120 -> 84
                S_FC2_INIT: begin
                    acc <= fc2_b_mem[n_idx];
                    kx <= 0;
                    state <= S_FC2_MAC;
                end
                S_FC2_MAC: begin
                    acc <= acc + $signed(fc1_act[kx]) * $signed(fc2_w_mem[n_idx * FC1_OUT + kx]);
                    if (kx == FC1_OUT - 1) state <= S_FC2_ACT;
                    else kx <= kx + 1;
                end
                S_FC2_ACT: begin
                    shifted = (acc < 0) ? 0 : (acc >>> SHIFT4);
                    fc2_act[n_idx] <= sat_int8(shifted);
                    if (n_idx == FC2_OUT - 1) begin
                        n_idx <= 0;
                        state <= S_FC3_INIT;
                    end else begin
                        n_idx <= n_idx + 1;
                        state <= S_FC2_INIT;
                    end
                end

                // FC3/Output: 84 -> 10 + argmax
                S_FC3_INIT: begin
                    acc <= fc3_b_mem[n_idx];
                    kx <= 0;
                    state <= S_FC3_MAC;
                end
                S_FC3_MAC: begin
                    acc <= acc + $signed(fc2_act[kx]) * $signed(fc3_w_mem[n_idx * FC2_OUT + kx]);
                    if (kx == FC2_OUT - 1) state <= S_FC3_ARG;
                    else kx <= kx + 1;
                end
                S_FC3_ARG: begin
                    if (n_idx == 0) begin
                        best_score <= acc;
                        best_label <= 0;
                    end else if (acc > best_score) begin
                        best_score <= acc;
                        best_label <= n_idx[3:0];
                    end

                    if (n_idx == FC3_OUT - 1) begin
                        state <= S_COMPARE;
                    end else begin
                        n_idx <= n_idx + 1;
                        state <= S_FC3_INIT;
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
                        oc <= 0; oy <= 0; ox <= 0; ky <= 0; kx <= 0; ic <= 0;
                        state <= S_C1_INIT;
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
