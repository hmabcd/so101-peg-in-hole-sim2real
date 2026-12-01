# SO-101 插孔 sim2real

ME5418 项目（History-Conditioned Robotic Assembly Recovery）的真机延续。背景、计划和分工见 [HANDOFF_peg_in_hole_sim2real.md](HANDOFF_peg_in_hole_sim2real.md)，最后一节是接手时的核对记录。

| 目录 | 内容 | 状态 |
|---|---|---|
| `print/` | P0 打印件：参数化 CadQuery 源码、STL/STEP、官方从动臂 STL、80 mm 垫高块、4 个孔座 + 1 个上手用的大倒角孔座（6 mm 倒角）、公共底板钻孔模板、打印说明 | 完成（传感器尺寸是占位值，下单后要改） |
| `docs/feasibility.md` | P1 可行性：够不够得着、姿态、力矩、回差 | 完成；已定：**机械臂装在 80 mm 垫高块上，孔中心在 (180, 0) mm** |
| `sim/feasibility/` | P1 脚本 | |
| `SOFTWARE_PREP.md` | 到货前要写的软件、到货后的上手流程；第五节是已定的决定 | |
| `REVIEW_FIXES.md` | 对 `ea4420f` 的代码审查和处理记录 | 已处理 |
| `AGENTS.md` | 给 AI 编程助手的交接说明（Antigravity 等工具会自动读） | |
| `OPERATIONS.md` | 操作注意事项：下单、到货上手、做实验时容易出错的地方 | |
| `TROUBLESHOOTING.md` | 真机调试故障排查：舵机 ID 冲突、标定失败、HX711 读数乱跳、供电不足、串口找不到，每条按"现象 → 检查 → 解决" | |
| `firmware/loadcell_esp32/` | A：ESP32-S3 读 4 路 HX711，二进制帧 + CRC，去皮/标定存 NVS | 完成，`pio run` 编译通过 |
| `real/forcesense.py` | B：读串口 → 4 路力 → Fz 和压力中心；带和固件行为一致的 mock | 完成，有测试 |
| `real/arm.py`、`real/mock_world.py` | C：SO-101 接口（LeRobot 0.7.0）、关节映射、安全限制；MuJoCo mock 和轴孔接触 mock | 完成，有测试 |
| `common/` | D：配置、运动学（数值 IK 和解析 IK）、观测、4 个动作（`primitives.py`）、脚本基线策略（`policies.py`） | 完成，有测试 |
| `real/run_trial.py` | E：实验脚本：20 Hz 循环、4 Hz 决策、6 N 中止、每次试验一份 CSV；`--hole D24-easy` 等选孔座；`on_step` 回调给 ROS 节点用 | 完成，mock 上端到端测试通过 |
| `real/measure_stiffness.py` | 接触刚度：在孔座顶面慢慢压、松，拟合每毫米多少牛，写回 `config/default.json`（mock 也用这个值） | 完成，mock 上能测回设定值；真机待测 |
| `sim/env_insert.py` | F：P2 训练环境 | 只有接口和实现计划 |
| `setup/`、`config/` | G：`lerobot` 环境、udev 规则、串口权限；默认配置和关节映射表 | 完成 |
| `tests/` | 不需要硬件的测试：`python -m pytest`（约 2–3 分钟） | 53 个全部通过 |
| `docs/baseline_mock.md` | 出发前在 mock 上的基线结果（脚本基线，各孔座、各孔位误差） | 2026-12-01 |
| `tools/memcap.sh` | 内存看门狗：给命令加内存上限，超了只杀这个命令 | |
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

## 核心代码怎么读

这几块原定由你自己写，后来改成由 Claude 写（2026-11-30）。面试会被追问的就是这里，建议按这个顺序读，每个文件开头的说明里都写了"为什么这样做"：

| 顺序 | 文件 | 要能讲清楚的问题 |
|---|---|---|
| 1 | `common/kinematics.py` 的 `ik_analytic` | 为什么腕部旋转是自由参数；为什么"工具竖直"等价于 wrist_flex = 90° − lift − elbow；平面两连杆为什么用复数写；肘部两个解怎么选 |
| 2 | `common/primitives.py` | CONTINUE 为什么从指令位置往下走而不是从实测位置；位置控制下"指令压进表面"怎么变成力；REALIGN 为什么朝压力中心的反方向走、为什么只用**静止时**压力中心的**方向**（侧向力 × 44 mm 力臂会让它偏，见 `real/forcesense.cells_from_wrench`）；为什么方向一反转步长就减半（固定步长在紧孔上来回跳，见 `docs/baseline_mock.md`）；什么时候 REALIGN 不可行 |
| 3 | `common/policies.py` 的 `ScriptedPolicy` | 和 ME5418 规则的区别（先抬起再搜索 → 轻接触时搜索），以及为什么判断接触用力而不用"深度没有进展" |
| 4 | `real/arm.py` 的 `MujocoBackend` 和 `real/mock_world.py` | mock 怎么模拟"位置伺服碰到障碍"：实际位置停在表面，指令继续往下，差值变成力；倒角和摩擦怎么产生侧向力 |
| 5 | `real/arm.py` 的 `Arm.park_and_release` | 为什么不能直接关力矩；停靠姿态为什么选在侧面而不是重力力矩最小的竖直姿态 |

在 mock 上跑脚本基线（孔实际偏了 4.5 mm，控制器不知道）：

```bash
python real/run_trial.py --backend mock --policy scripted --trials 3 --hole-error-mm=4.5,0
```

mock 的接触、摩擦和压力中心都是简化模型（运动学机械臂、固定的接触刚度 `contact_stiffness_n_per_mm`、库仑摩擦），所以 mock 上能插进去，不代表真机上一定行；它只说明逻辑和整条链路是通的。出发前的 mock 基线见 `docs/baseline_mock.md`。
