# P2 CNN/LeNet - ModelSim run script (skeleton)
# Usage: run from this sim folder: do run.do

quietly set SIM_DIR [file normalize [pwd]]
quietly set PROJ_DIR [file normalize [file join $SIM_DIR ".."]]
quietly set RTL_DIR [file join $PROJ_DIR "rtl"]
quietly set TB_DIR  [file join $PROJ_DIR "tb"]

if {[file exists work]} { vdel -lib work -all }
vlib work
vmap work work

# Add RTL modules here as they are implemented
# vlog -work work +acc [file join $RTL_DIR "top_cnn.v"] [file join $TB_DIR "tb_top.v"]
# vsim -voptargs=+acc work.tb_top
# run -all
