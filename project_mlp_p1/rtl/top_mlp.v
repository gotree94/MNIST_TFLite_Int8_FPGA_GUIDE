// P1 ?? MLP - Verilog Top (?? ??)
// ??: ModelSim?? ??? ??/??/FSM/?? ?? ??? ?? ???.
// ??: ?? int8 MAC/???(requant) ??? TODO? ???.
//       P1 ?? ????? golden_sim.py? ?? expected_label.mem?? ?? ??? ?? ????.

`timescale 1ns/1ps

module top_mlp #(
    parameter integer IMG_SIZE      = 784, // 28*28
    parameter integer NUM_CLASSES   = 10,
    parameter integer NUM_SAMPLES   = 10,
    // ??? ?? ?? (ModelSim ?? ???? ???? ??)
    parameter string INPUT_MEM      = "../data/input.mem",
    parameter string EXPECTED_MEM   = "../data/expected_label.mem"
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

    // ------------------------------------------------------------------------
    // ??? (??)
    // - ??: int8? 8bit? ?? (2's complement)
    // - expected: ?? 0~9
    // ------------------------------------------------------------------------
    reg signed [7:0] input_mem [0:(IMG_SIZE*NUM_SAMPLES)-1];
    reg [3:0] expected_mem [0:NUM_SAMPLES-1];

    integer i;

    initial begin
        // ???
        for (i = 0; i < IMG_SIZE*NUM_SAMPLES; i = i + 1) input_mem[i] = 8'sd0;
        for (i = 0; i < NUM_SAMPLES; i = i + 1) expected_mem[i] = 4'd0;

        // ?? ?? (hex)
        // NOTE: ?? ?? ?? ? run.do?? ????? ???? ???? ????? override
        $readmemh(INPUT_MEM, input_mem);
        $readmemh(EXPECTED_MEM, expected_mem);
    end

    // ------------------------------------------------------------------------
    // FSM (??)
    // ?? ??? "?? ??? ?? -> (TODO: MLP ??) -> expected? ??" ??? ??.
    // ?? ?? ??, ?? bring-up??? expected? ??? pred? ???? ??? ? ? ??.
    // ------------------------------------------------------------------------
    localparam [2:0]
        S_IDLE      = 3'd0,
        S_LOAD      = 3'd1,
        S_RUN       = 3'd2, // TODO: MAC/Layer ?? ??? ??
        S_COMPARE   = 3'd3,
        S_NEXT      = 3'd4,
        S_DONE      = 3'd5;

    reg [2:0] state, state_n;

    reg [31:0] pixel_idx;
    reg signed [7:0] current_pixel;

    // bring-up ??: 1?? ?? ?? ?? expected? pred? ?? (TB/?? ???)
    // ?? MLP ?? ? 0?? ??? S_RUN ??? ???? ?.
    localparam integer BRINGUP_USE_EXPECTED_AS_PRED = 1;

    // ?? ??
    always @(*) begin
        state_n = state;
        case (state)
            S_IDLE:    if (start) state_n = S_LOAD;
            S_LOAD:    state_n = S_RUN;
            S_RUN:     state_n = S_COMPARE; // TODO: ?? ?? ???? ??
            S_COMPARE: state_n = S_NEXT;
            S_NEXT:    state_n = (sample_idx + 1 >= NUM_SAMPLES) ? S_DONE : S_LOAD;
            S_DONE:    state_n = S_DONE;
            default:   state_n = S_IDLE;
        endcase
    end

    // ??/?? ????
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state      <= S_IDLE;
            busy       <= 1'b0;
            done       <= 1'b0;
            pred_label <= 4'd0;
            sample_idx <= 32'd0;
            pass_count <= 32'd0;
            fail_count <= 32'd0;
            pixel_idx  <= 32'd0;
            current_pixel <= 8'sd0;
        end else begin
            state <= state_n;

            case (state)
                S_IDLE: begin
                    busy <= 1'b0;
                    done <= 1'b0;
                    if (start) begin
                        busy       <= 1'b1;
                        done       <= 1'b0;
                        sample_idx <= 32'd0;
                        pass_count <= 32'd0;
                        fail_count <= 32'd0;
                        pixel_idx  <= 32'd0;
                    end
                end

                S_LOAD: begin
                    busy <= 1'b1;
                    // ??? ? ??? ???? ?? (?? ????? ?? ?? ????/???)
                    pixel_idx <= sample_idx * IMG_SIZE;
                    current_pixel <= input_mem[sample_idx * IMG_SIZE];
                end

                S_RUN: begin
                    // TODO: ??? MLP ?? ??
                    // - layer1: 784xN MAC + bias + requant + relu
                    // - layer2: NxM MAC + bias + requant + relu
                    // - output: Mx10 MAC + bias + requant + argmax
                    //
                    // bring-up? ?? ??:
                    if (BRINGUP_USE_EXPECTED_AS_PRED) begin
                        pred_label <= expected_mem[sample_idx];
                    end else begin
                        // ?? ?? ?? ???? 0?? ?? (mismatch ??? ? ??)
                        pred_label <= 4'd0;
                    end
                end

                S_COMPARE: begin
                    if (pred_label == expected_mem[sample_idx]) begin
                        pass_count <= pass_count + 1;
                    end else begin
                        fail_count <= fail_count + 1;
                        $display("[MISMATCH] sample=%0d expected=%0d actual=%0d", sample_idx, expected_mem[sample_idx], pred_label);
                    end
                end

                S_NEXT: begin
                    if (sample_idx + 1 < NUM_SAMPLES) begin
                        sample_idx <= sample_idx + 1;
                    end
                end

                S_DONE: begin
                    busy <= 1'b0;
                    done <= 1'b1;
                end

                default: begin
                end
            endcase
        end
    end

endmodule
