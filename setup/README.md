# 环境配置（G）

本机两个 conda 环境：

| 环境 | 用途 | Python |
|---|---|---|
| `sim2real` | 建模、仿真、P1/P2、固件编译（PlatformIO）、所有单元测试 | 3.12 |
| `lerobot` | 驱动真机：LeRobot 0.7.0 + MuJoCo（运动学）+ pyserial | 3.12 |

LeRobot 会装 torch 等一大堆依赖，所以单独建环境，不装进 `sim2real`。

## 1. 建 `lerobot` 环境（到货前就能做）

```bash
conda create -y -n lerobot python=3.12
conda activate lerobot
pip install --dry-run -r requirements-real.txt     # 先看会不会把 mujoco / numpy 换成别的版本
pip install -r requirements-real.txt
python -m pytest                                   # 应该和 sim2real 环境里的结果一样
```

## 2. 串口权限

```bash
sudo usermod -aG dialout $USER                     # 之后注销再登录一次
```

临时办法：`sudo chmod 666 /dev/ttyACM0`。

## 3. 固定设备名（udev）

插上设备，先看它们的 USB ID：

```bash
ls /dev/ttyACM* /dev/ttyUSB*
udevadm info -a -n /dev/ttyACM0 | grep -E 'idVendor|idProduct|serial' | head
```

ESP32-S3（原生 USB 口）是 `303a:1001`。舵机驱动板常见的是 CH343（`1a86:55d3`），也可能是别的芯片，**以 `udevadm` 显示的为准**，改好 `setup/99-sim2real.rules` 再装：

```bash
sudo cp setup/99-sim2real.rules /etc/udev/rules.d/
sudo udevadm control --reload && sudo udevadm trigger
ls -l /dev/loadcell /dev/so101_arm
```

## 4. 舵机：设 ID、标定（到货流程第 1、3 步）

```bash
conda activate lerobot
lerobot-find-port                                  # 按提示拔掉 USB，找到驱动板的端口
lerobot-setup-motors --robot.type=so101_follower --robot.port=/dev/so101_arm
lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/so101_arm --robot.id=so101_sim2real
```

- `setup-motors` 要在组装之前做：一次只接一个舵机，从 gripper（ID 6）开始，到 shoulder_pan（ID 1）。WaveShare 驱动板的两个跳线帽都插在 B 档（USB）。
- `--robot.id` 要和 `real/arm.py` 里 `LeRobotBackend` 的默认值 `so101_sim2real` 一致，否则找不到标定文件。
- 标定以后做第 4 步：核对关节角映射，结果填进 `config/joint_map.json`（`q_sim = sign × q_lerobot + offset_deg`），再把 `calibrated` 改成 `true`。

## 5. 力传感固件

见 `firmware/loadcell_esp32/README.md`。PlatformIO 装在 `sim2real` 环境里（`pip install platformio`）。

## 6. 不接硬件时验证整套软件

```bash
conda activate sim2real
python -m pytest                                    # 单元测试 + mock 端到端
MUJOCO_GL=egl python real/run_trial.py --backend mock --policy scripted --trials 3 --start-offset-mm 1.5
```


## 7. 停靠姿态

每次程序结束（包括出错和 Ctrl-C），机械臂会先抬出孔，再慢慢转到 −y 一侧伸出约 35 cm 的低姿势，然后才关力矩，关掉后最多落下约 3 cm。**这一侧要留空**。停靠失败时力矩不会关，终端会提示扶住机械臂再按回车。停靠姿态在 `common/config.py` 的 `park_q_deg`，到货后第 4 步核对。

## 8. ROS 2

本机装的是 ROS 2 Lyrical。先把纯 Python 流程跑通，再把力传感、机械臂、实验脚本包成 ROS 2 节点。

`run_trial(..., on_step=cb)` 是给 ROS 节点留的接口（ROS 资料 8.5 节）：每个控制步调用一次 `cb(q_deg, sample, info)`，节点在里面发布 `/joint_states`、`/ft/wrench` 和动作反馈；返回 `True` 表示取消，`run_trial` 会照常抬出孔再返回（停靠由节点的 `with rig.arm` 负责）。回调里出异常也会按同样的路径结束。试验进行中只能用回调传进来的 `q_deg` 发布关节角，不能另开定时器读舵机总线。说明见 `real/run_trial.py` 里 `run_trial` 的 docstring，用法见 `tests/test_run_trial.py` 最后三个测试。
