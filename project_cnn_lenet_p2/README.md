# Project P2: Small CNN (LeNet-5 style, fixed-point) - Python -> Verilog -> ModelSim

## ??
- MNIST(28x28) ?? CNN? ????, fixed-point(int8/int32)? export? ?
- Verilog RTL? Python golden? ?? ????.

## ?? ??
- [x] Python ?? ???? (`python/train.py`)
- [x] Fixed-point export (`python/export_fixedpoint_from_keras.py`)
- [x] Fixed-point golden ?? (`python/make_golden_fixedpoint.py`)
- [x] `data/` ??? ??? (?? 10?? golden)
- [x] RTL ?? (`rtl/top_cnn.v`, ?? FSM)
- [x] TB/ModelSim ???? (`tb/tb_top.v`, `sim/run.do`)
- [ ] ModelSim 10?? PASS ??
- [ ] 100?? ?? ??

## ???? (?? export ??)
- Input: 28x28x1 (int8)
- Conv1: 5x5, 6ch, valid -> 24x24x6 + ReLU + shift(8) + sat
- AvgPool1: 2x2 -> 12x12x6
- Conv2: 5x5, 16ch, valid -> 8x8x16 + ReLU + shift(8) + sat
- AvgPool2: 2x2 -> 4x4x16
- FC1: 256 -> 120 + ReLU + shift(8) + sat
- FC2: 120 -> 84 + ReLU + shift(8) + sat
- FC3: 84 -> 10 (argmax)

## ?? ?? (Python)
`project_cnn_lenet_p2/python`??:

```bat
python train.py
python export_fixedpoint_from_keras.py
python make_golden_fixedpoint.py --num-samples 10
```

## ModelSim ??
`project_cnn_lenet_p2/sim`??:

```tcl
do run.do
```

## ??
- ?? golden? fixed-point Python reference ???? (TFLite bit-exact ??).
- `expected_label.mem`? fixed-point ?? ?? ????.
- `make_golden_fixedpoint.py`? `fixedpoint_meta.json` shape? ??? ?? reshape??.
