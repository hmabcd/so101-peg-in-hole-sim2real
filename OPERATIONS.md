# 操作注意事项

按时间顺序列出容易出错、出错代价大的操作。详细步骤在 `SOFTWARE_PREP.md` 第三部分，这里只列"一定要注意"的点。打勾用。

## 一、下单前（12/5 之前）

- [ ] **称重传感器先定型号，再导出底板 STL。** 现在的尺寸是占位值（80 × 12.7 × 12.7 mm，孔距 15 mm）。对照商品详情页的尺寸图改参数，重新生成，看到"Clearance check: OK"再发给打印店：
  ```bash
  conda activate sim2real && cd ~/Documents/ChatGPT/project-ML/sim2real
  python print/src/make_parts.py --set cell_len=75 --set cell_hole_pitch=14    # 按实物改
  ```
- [ ] **HX711 要能切 80 Hz**：RATE 引脚引出来或背面有 RATE 焊盘；最好 VCC 和 VDD 分开。只有一个 VCC 的模块接 3.3 V，不要接 5 V（ESP32-S3 的引脚不耐 5 V）。
- [ ] 开发板买 ESP32-S3-DevKitC-1；USB 线要能传数据，不是只能充电的。
- [ ] 打印件清单按 `print/README.md`：轴 2 根（PLA+ 和树脂各一）；孔座 5 个（含上手用的大倒角孔 `hole_D24p0_c4_ch6`），D21、D20.5 两个用树脂；我们的零件 4 层外壁、40% 填充；垫高块 15% 填充。
- [ ] 另买：多层板或 MDF 底板（约 400 × 300 × 15–18 mm）、螺丝（`print/README.md` 第 3 节）。

## 二、电脑和账号

- [ ] **这台电脑别重装系统**：conda 环境 `sim2real`、PlatformIO 的 ESP32 工具链（约 1 GB）都已经装好，国内重新下载会很慢。
- [ ] Antigravity 已装：菜单里的 "Antigravity IDE"，或者终端里的 `agy`。第一次打开要用 Google 账号在浏览器里登录。
- [ ] GitHub 推送用的是只对这个仓库有效的密钥 `~/.ssh/so101_sim2real_deploy`，**别删**；在 `sim2real/` 里直接 `git push`。
- [ ] 仓库是私有的。交接文档里有个人信息，**改成公开之前先删掉**。
- [ ] 国内 pip 加镜像：`pip install -i https://pypi.tuna.tsinghua.edu.cn/simple ...`

## 三、硬件到货后（上手顺序见 `SOFTWARE_PREP.md` 第三部分）

出了问题先查 `TROUBLESHOOTING.md`（舵机 ID、标定、HX711、供电、串口，按"现象 → 检查 → 解决"写的）。

**舵机和机械臂**
- [ ] 舵机 ID 要在**组装之前**设，**一次只接一个舵机**（`lerobot-setup-motors`）；WaveShare 驱动板的两个跳线帽插 B 档。
- [ ] 标定时 `--robot.id=so101_sim2real`，和代码里的默认值一致，否则找不到标定文件。
- [ ] 核对关节映射（第 4 步）：很慢地移到 `docs/feasibility_results.json` 的 `q_approach_deg`，方向或零点不对就改 `config/joint_map.json`，改完把 `calibrated` 设成 `true`。**映射没核对之前不要跑 `run_trial.py`**。
- [ ] 跑 `real/check_arm_registers.py`：开力矩后手推关节，看负载读数的正负号对不对。
- [ ] **停靠姿态**会让机械臂转到 −y 一侧、伸出约 35 cm，**这一侧要留空**。第一次程序退出时扶着机械臂看它停到哪里，不对就改 `common/config.py` 的 `park_q_deg`。

**力传感底座**
- [ ] 烧录：插开发板标 "USB" 的口，`pio run -t upload`；连不上就按住 BOOT、点一下 RST、松开 BOOT 再烧。
- [ ] 4 个 HX711 的接线顺序要和 `firmware/loadcell_esp32/README.md` 的表一致（S0–S3 对应的位置见 `print/figures/sensor_layout_top.png`），接错压力中心就是错的。
- [ ] 用 `ForceSensor.info()` 看 4 路 `rate_hz` 都接近 80；只有 10 Hz 说明 RATE 没接高电平。
- [ ] **单路标定要在装上层板之前**：每根梁单独挂已知重物，`CAL <编号> <克数>`。装好上层板后再 `TARE` 一次，每次实验前也 `TARE`。
- [ ] 方向和力臂检查：在孔座 +x 侧往下按，压力中心 x 必须为正；水平推孔座，算出力臂 h 和 44 mm 对比，差得多就改 `force_lever_mm`。

**装配**
- [ ] 钻孔模板 `print/baseboard_template_A3.pdf` 用 A3、**"实际大小 / 100%"** 打印，先量模板上的 100 mm 比例尺。
- [ ] 孔座底板上的 +x 箭头、垫高块顶面的箭头都朝机械臂正前方。
- [ ] 传感器的螺丝**不能穿出传感器另一面**，否则力会绕过传感器。
- [ ] 卡尺量孔径和轴径，填进 `print/README.md` 第 4 节；以后都用**实测间隙**。
- [ ] 手动把轴尖移到孔口中心，算出孔的实际位置，填进 `config/default.json` 的 `hole_offset_mm`。

## 四、跑实验时

- [ ] 第一次插孔前先测接触刚度：`python real/measure_stiffness.py --backend real --hole D24-easy`（孔位填好以后做）。它会把结果写进 `config/default.json`，并提示一次 CONTINUE 会加多少牛；提示要减小 `continue_step_mm` 就照做。
- [ ] **先用大倒角孔 `--hole D24-easy`、低速**把整个流程跑通，再换 D24，然后 D22、D21，最后上 RL。换孔座时 `--hole` 一定要跟着换：倒角大小会影响策略判断"是否已经进孔"。
- [ ] **手放在键盘上，随时准备 Ctrl-C**。按一次 Ctrl-C 程序会自己抬出孔、停靠、再关力矩，**不要连续狂按**。
- [ ] 如果终端提示"停靠失败……扶住机械臂后按回车"：**先扶住机械臂，再按回车**（按回车后力矩会关，机械臂会掉）。
- [ ] **机械臂在动的时候，不要拔舵机电源或 USB**：一断电就会砸下来。
- [ ] 手和线不要进入机械臂的工作范围；夹爪夹轴时手指离开夹爪。
- [ ] 留意舵机温度：连续跑很多次后发烫就停一会儿（超过 60 °C 程序会自动中止）。
- [ ] 前几次成功用 `--verify-depth 3`，用卡尺量实际插入深度，核对正运动学算的深度准不准。
- [ ] 看汇总里的 `cycle_mean_ms`：平均超过 40 ms 说明控制周期太慢，先解决这个再做实验。
- [ ] 每次实验的数据在 `runs/` 里，**不进 git**，自己另外备份。

## 五、改代码和用 AI 时

- [ ] 让 AI 先读仓库根目录的 `AGENTS.md`（Antigravity 会自动读）。
- [ ] **每次改完先跑 `python -m pytest`**（约 2–3 分钟），全部通过再提交。
- [ ] 跑 CadQuery 建模或长时间脚本时套上内存看门狗：`tools/memcap.sh python print/src/make_parts.py`（默认上限 6 GB，超了只杀这个进程，不会把整个桌面卡死）。
- [ ] 改安全相关的代码（中止条件、停靠、限位、限速）要同时改测试；不要让 AI 为了让测试通过而删测试或放宽阈值。
- [ ] AI 给出的数字要能在代码或结果文件里找到出处；mock 上的结果不要当成真机结果写进报告或简历。
- [ ] 改了实测参数（关节映射、孔位、力臂、停靠姿态）就提交，提交信息里写清楚是在哪一步测的。
