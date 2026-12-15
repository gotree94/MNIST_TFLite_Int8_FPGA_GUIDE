library verilog;
use verilog.vl_types.all;
entity top_bnn is
    generic(
        IN_DIM          : integer := 784;
        FC1_OUT         : integer := 128;
        FC2_OUT         : integer := 64;
        FC3_OUT         : integer := 10;
        NUM_SAMPLES     : integer := 10;
        INPUT_MEM       : string  := "../data/input.mem";
        EXPECTED_MEM    : string  := "../data/expected_label.mem";
        FC1_W_MEM       : string  := "../data/params/fc1_w.mem";
        FC1_B_MEM       : string  := "../data/params/fc1_b.mem";
        FC2_W_MEM       : string  := "../data/params/fc2_w.mem";
        FC2_B_MEM       : string  := "../data/params/fc2_b.mem";
        FC3_W_MEM       : string  := "../data/params/fc3_w.mem";
        FC3_B_MEM       : string  := "../data/params/fc3_b.mem"
    );
    port(
        clk             : in     vl_logic;
        rst_n           : in     vl_logic;
        start           : in     vl_logic;
        busy            : out    vl_logic;
        done            : out    vl_logic;
        pred_label      : out    vl_logic_vector(3 downto 0);
        sample_idx      : out    vl_logic_vector(31 downto 0);
        pass_count      : out    vl_logic_vector(31 downto 0);
        fail_count      : out    vl_logic_vector(31 downto 0)
    );
    attribute mti_svvh_generic_type : integer;
    attribute mti_svvh_generic_type of IN_DIM : constant is 2;
    attribute mti_svvh_generic_type of FC1_OUT : constant is 2;
    attribute mti_svvh_generic_type of FC2_OUT : constant is 2;
    attribute mti_svvh_generic_type of FC3_OUT : constant is 2;
    attribute mti_svvh_generic_type of NUM_SAMPLES : constant is 2;
    attribute mti_svvh_generic_type of INPUT_MEM : constant is 1;
    attribute mti_svvh_generic_type of EXPECTED_MEM : constant is 1;
    attribute mti_svvh_generic_type of FC1_W_MEM : constant is 1;
    attribute mti_svvh_generic_type of FC1_B_MEM : constant is 1;
    attribute mti_svvh_generic_type of FC2_W_MEM : constant is 1;
    attribute mti_svvh_generic_type of FC2_B_MEM : constant is 1;
    attribute mti_svvh_generic_type of FC3_W_MEM : constant is 1;
    attribute mti_svvh_generic_type of FC3_B_MEM : constant is 1;
end top_bnn;
