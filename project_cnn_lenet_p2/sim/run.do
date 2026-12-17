# P2 Small CNN (LeNet-5 style) - ModelSim run script
# Usage (from sim/): do run.do

# 1) Clean & recreate work library
if {[file exists work]} {
    vdel -lib work -all
}
vlib work
vmap work work

# 2) Compile RTL + TB
vlog -work work ../rtl/top_cnn.v
vlog -work work ../tb/tb_top.v

# 3) Simulate
vsim -voptargs=+acc work.tb_top

# 4) Waves
add wave -divider "TB"
add wave sim:/tb_top/clk
add wave sim:/tb_top/rst_n
add wave sim:/tb_top/start
add wave sim:/tb_top/busy
add wave sim:/tb_top/done
add wave sim:/tb_top/pred_label
add wave sim:/tb_top/sample_idx
add wave sim:/tb_top/pass_count
add wave sim:/tb_top/fail_count

add wave -divider "DUT"
add wave sim:/tb_top/dut/state
add wave sim:/tb_top/dut/oc
add wave sim:/tb_top/dut/oy
add wave sim:/tb_top/dut/ox
add wave sim:/tb_top/dut/ic
add wave sim:/tb_top/dut/acc
add wave sim:/tb_top/dut/best_score
add wave sim:/tb_top/dut/best_label

# 5) Run
run -all
