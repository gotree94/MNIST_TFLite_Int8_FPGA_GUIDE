# P1 MLP - ModelSim run script
# Usage: cd to this sim folder in ModelSim, then: do run.do

quietly set SIM_DIR [file normalize [pwd]]
quietly set PROJ_DIR [file normalize [file join $SIM_DIR ".."]]
quietly set RTL_DIR [file join $PROJ_DIR "rtl"]
quietly set TB_DIR  [file join $PROJ_DIR "tb"]

if {[file exists work]} {
    vdel -lib work -all
}
vlib work
vmap work work

vlog -work work +acc \
    [file join $RTL_DIR "top_mlp.v"] \
    [file join $TB_DIR "tb_top.v"]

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
add wave sim:/tb_top/dut/k_idx
add wave sim:/tb_top/dut/acc
add wave sim:/tb_top/dut/best_score
add wave sim:/tb_top/dut/best_label

run -all
