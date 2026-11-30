# SO-101 插孔 sim2real

ME5418 项目（History-Conditioned Robotic Assembly Recovery）的真机延续。背景、计划和分工见 [HANDOFF_peg_in_hole_sim2real.md](HANDOFF_peg_in_hole_sim2real.md)，最后一节是接手时的核对记录。

| 目录 | 内容 | 状态 |
|---|---|---|
| `print/` | P0 打印件：参数化 CadQuery 源码、STL/STEP、官方从动臂 STL、80 mm 垫高块、公共底板钻孔模板、打印说明 | 完成（传感器尺寸是占位值，下单后要改） |
| `docs/feasibility.md` | P1 可行性：够不够得着、姿态、力矩、回差 | 完成；已定：**机械臂装在 80 mm 垫高块上，孔中心在 (180, 0) mm** |
| `sim/feasibility/` | P1 脚本 | |
| `third_party/SO-ARM100/` | 官方仓库的稀疏克隆（commit `141aea7`），只取了 SO-101 的仿真模型和 STL | |

## 克隆

`third_party/SO-ARM100` 是官方仓库的 git submodule，固定在 commit `141aea7`。完整拉下来约 200 MB；脚本只用到其中 SO-101 的仿真模型和 STEP，可以只稀疏检出这几个目录：

```bash
git clone <本仓库地址> sim2real && cd sim2real
git clone --filter=blob:none --no-checkout https://github.com/TheRobotStudio/SO-ARM100.git third_party/SO-ARM100
git -C third_party/SO-ARM100 sparse-checkout set --no-cone /LICENSE /Simulation/SO101/ /STEP/SO101/
git -C third_party/SO-ARM100 checkout 141aea7
```

不在乎大小的话，直接 `git clone --recurse-submodules <本仓库地址>` 也行。

## 环境

```bash
conda create -n sim2real python=3.12 -y
conda activate sim2real
pip install -r requirements.txt          # 国内换成：-i https://pypi.tuna.tsinghua.edu.cn/simple
conda install -y -c conda-forge "expat>=2.7"   # 否则 matplotlib 导入时会报 pyexpat 缺符号
```

有两个坑：

1. 脚本里要**先 import matplotlib，再 import cadquery**。OCP 自带的旧版 libexpat 会先被加载，挡住 Python 自己的 pyexpat。
2. 离屏渲染要设 `MUJOCO_GL=egl`。

## 常用命令

```bash
python print/src/make_parts.py                         # 重新生成打印件，并检查干涉
python print/src/make_baseboard_template.py            # 公共底板钻孔模板（A3，1:1）
python sim/view_setup.py                               # 3D 窗口看整套装置，机械臂循环演示插入（空格暂停）
MUJOCO_GL=egl python print/src/render_previews.py      # 打印件预览图
MUJOCO_GL=egl python sim/feasibility/so101_feasibility.py --scan --riser 80   # P1，约 20 s
```
