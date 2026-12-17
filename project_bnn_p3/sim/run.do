# P3 BNN - ModelSim run script
# Usage (from sim/): do run.do

if {[file exists work]} {
    vdel -lib work -all
}
vlib work
vmap work work

vlog -work work ../rtl/top_bnn.v
vlog -work work ../tb/tb_top.v

vsim -voptargs=+acc work.tb_top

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
add wave sim:/tb_top/dut/n_idx
add wave sim:/tb_top/dut/bit_idx
add wave sim:/tb_top/dut/popcount_eq
add wave sim:/tb_top/dut/best_score
add wave sim:/tb_top/dut/best_label

run -all
