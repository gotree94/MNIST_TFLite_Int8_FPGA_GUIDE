// P8 SNN (simple LIF rate-coded demo) - Verilog-2001
// Integer LIF:
//   for each timestep t:
//     leak = membrane >>> LEAK_SHIFT (arithmetic)
//     membrane = membrane - leak
//     membrane += sum(W[class,pixel] * spike_in(pixel,t)) + bias[class]
//     if (membrane >= THRESHOLD): spike_count[class]++; membrane -= THRESHOLD
// Input encoding:
//   spike_in(pixel,t) = 1 if pixel > (t*16) else 0, t=0..T_STEPS-1

`timescale 1ns/1ps

module top_snn #(
    parameter integer INPUT_DIM   = 784,
    parameter integer NUM_CLASSES = 10,
    parameter integer NUM_SAMPLES = 10,
    parameter integer T_STEPS     = 16,
    parameter integer LEAK_SHIFT  = 3,
    parameter integer THRESHOLD   = 64,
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
    localparam [2:0] S_RESET_STATE = 3'd1;
    localparam [2:0] S_LEAK_BIAS   = 3'd2;
    localparam [2:0] S_INTEGRATE   = 3'd3;
    localparam [2:0] S_FIRE       = 3'd4;
    localparam [2:0] S_NEXT_STEP   = 3'd5;
    localparam [2:0] S_SAMPLE_DONE = 3'd6;
    localparam [2:0] S_FINISH      = 3'd7;

    reg [2:0] state;

    reg [7:0]         input_mem  [0:INPUT_DIM*NUM_SAMPLES-1];
    reg signed [7:0]  weight_mem [0:NUM_CLASSES*INPUT_DIM-1];
    reg signed [31:0] bias_mem   [0:NUM_CLASSES-1];
    reg [3:0]         expected_mem [0:NUM_SAMPLES-1];

    reg signed [31:0] membrane [0:NUM_CLASSES-1];
    reg [31:0] spike_count [0:NUM_CLASSES-1];

    integer t_step;
    integer class_idx;
    integer pix_idx;

    wire [31:0] sample_base;
    assign sample_base = sample_idx * INPUT_DIM;

    wire [7:0] pixel_val;
    assign pixel_val = input_mem[sample_base + pix_idx];

    wire spike_in;
    assign spike_in = (pixel_val > (t_step * 16));

    wire signed [7:0] w_q;
    assign w_q = weight_mem[class_idx * INPUT_DIM + pix_idx];

    wire signed [31:0] contrib;
    assign contrib = spike_in ? {{24{w_q[7]}}, w_q} : 32'sd0;

    reg [3:0] best_label;
    reg [31:0] best_count;

    reg [15:0] first_mismatch_sample;
    reg [3:0]  first_mismatch_expected;
    reg [3:0]  first_mismatch_actual;
    reg        mismatch_latched;

    integer i;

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
            t_step <= 0;
            class_idx <= 0;
            pix_idx <= 0;
            best_label <= 4'd0;
            best_count <= 32'd0;
            first_mismatch_sample <= 16'd0;
            first_mismatch_expected <= 4'd0;
            first_mismatch_actual <= 4'd0;
            mismatch_latched <= 1'b0;
            for (i = 0; i < NUM_CLASSES; i = i + 1) begin
                membrane[i] <= 0;
                spike_count[i] <= 0;
            end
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
                        mismatch_latched <= 1'b0;
                        state <= S_RESET_STATE;
                    end
                end

                S_RESET_STATE: begin
                    for (i = 0; i < NUM_CLASSES; i = i + 1) begin
                        membrane[i] <= 0;
                        spike_count[i] <= 0;
                    end
                    t_step <= 0;
                    class_idx <= 0;
                    pix_idx <= 0;
                    state <= S_LEAK_BIAS;
                end

                S_LEAK_BIAS: begin
                    // Apply leak and bias for all classes at timestep start.
                    for (i = 0; i < NUM_CLASSES; i = i + 1) begin
                        membrane[i] <= (membrane[i] - (membrane[i] >>> LEAK_SHIFT)) + bias_mem[i];
                    end
                    class_idx <= 0;
                    pix_idx <= 0;
                    state <= S_INTEGRATE;
                end

                S_INTEGRATE: begin
                    // Accumulate one (class,pixel) contribution per cycle.
                    membrane[class_idx] <= membrane[class_idx] + contrib;
                    if (pix_idx == INPUT_DIM - 1) begin
                        pix_idx <= 0;
                        if (class_idx == NUM_CLASSES - 1) begin
                            class_idx <= 0;
                            state <= S_FIRE;
                        end else begin
                            class_idx <= class_idx + 1;
                        end
                    end else begin
                        pix_idx <= pix_idx + 1;
                    end
                end

                S_FIRE: begin
                    // Fire/soft-reset one class per cycle.
                    if (membrane[class_idx] >= THRESHOLD) begin
                        spike_count[class_idx] <= spike_count[class_idx] + 1;
                        membrane[class_idx] <= membrane[class_idx] - THRESHOLD;
                    end
                    if (class_idx == NUM_CLASSES - 1) begin
                        state <= S_NEXT_STEP;
                    end else begin
                        class_idx <= class_idx + 1;
                    end
                end

                S_NEXT_STEP: begin
                    if (t_step == T_STEPS - 1) begin
                        // Argmax over spike counts.
                        best_label <= 4'd0;
                        best_count <= spike_count[0];
                        class_idx <= 1;
                        state <= S_SAMPLE_DONE;
                    end else begin
                        t_step <= t_step + 1;
                        state <= S_LEAK_BIAS;
                    end
                end

                S_SAMPLE_DONE: begin
                    // Scan argmax (class_idx starts at 1 from S_NEXT_STEP).
                    if (class_idx < NUM_CLASSES) begin
                        if (spike_count[class_idx] > best_count) begin
                            best_count <= spike_count[class_idx];
                            best_label <= class_idx[3:0];
                        end
                        class_idx <= class_idx + 1;
                    end else begin
                        pred_label <= best_label;
                        if (best_label == expected_mem[sample_idx]) begin
                            pass_count <= pass_count + 1;
                        end else begin
                            fail_count <= fail_count + 1;
                            if (!mismatch_latched) begin
                                mismatch_latched <= 1'b1;
                                first_mismatch_sample <= sample_idx[15:0];
                                first_mismatch_expected <= expected_mem[sample_idx];
                                first_mismatch_actual <= best_label;
                            end
                        end

                        if (sample_idx == NUM_SAMPLES - 1) begin
                            state <= S_FINISH;
                        end else begin
                            sample_idx <= sample_idx + 1;
                            state <= S_RESET_STATE;
                        end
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
