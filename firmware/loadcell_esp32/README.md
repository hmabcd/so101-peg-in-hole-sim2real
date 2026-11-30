# 力传感固件：ESP32-S3 读 4 路 HX711

```bash
conda activate sim2real
cd firmware/loadcell_esp32
pio run                 # 编译（第一次会下载 ESP32 工具链，约 5 分钟）
pio run -t upload       # 烧录：插开发板上标 "USB" 的那个口
```

电脑端用 `real/forcesense.py` 读，不要用串口监视器看，数据是二进制帧。

## 买什么

- **开发板**：ESP32-S3-DevKitC-1（N8R8 或 N16R8 都行）。用板上标 "USB" 的原生 USB 口，Linux 下是 `/dev/ttyACM*`，VID:PID = `303a:1001`。
- **HX711 模块 × 4**：
  - **RATE 引脚要引出来**，或者背面有 RATE 焊盘。RATE 接高电平是 80 Hz，接地是 10 Hz；很多便宜模块把它焊死在 10 Hz。我们要 80 Hz。
  - 最好是 **VCC（模拟，5 V）和 VDD（数字，3.3 V）分开**的模块：VCC 接 5 V，VDD 接 3.3 V，DOUT 就是 3.3 V 电平。
  - 只有一个 VCC 的模块，**接 3.3 V，不要接 5 V**：接 5 V 时 DOUT 是 5 V 电平，ESP32-S3 的 GPIO 不耐 5 V。3.3 V 供电时桥路激励低一些，但 HX711 是比例测量，标定后不影响。

## 接线

| 传感器 | HX711 DOUT | HX711 SCK |
|---|---|---|
| S0 | GPIO 4 | GPIO 5 |
| S1 | GPIO 6 | GPIO 7 |
| S2 | GPIO 15 | GPIO 16 |
| S3 | GPIO 17 | GPIO 18 |

- S0–S3 的编号和位置见 `print/figures/sensor_layout_top.png` 和 `print/sensor_layout.json`，编号接错了，压力中心就会算错。
- 引脚在 `include/config.h` 里改。避开了 strapping 引脚（0/3/45/46）、USB（19/20）、flash/PSRAM（26–37）和板载 RGB 灯（38 或 48）。
- 称重传感器到 HX711：一般红 = E+，黑 = E−，白 = A−，绿 = A+。正负接反只会让读数变号，标定会把符号吸收掉，不用改线。
- 4 路不共用 SCK。每块 HX711 有自己的振荡器，本来就不同步；各用各的时钟线，读数逻辑最简单。

## 标定（到货流程第 6 步）

**单路标定要在装上层板之前做**：`CAL` 假设重物的重量全部压在那一根梁上。装好上层板以后再放重物，重量会分到 4 根梁上，算出来的系数就错了。

1. 4 根梁装在下层板上，**先不装上层板**。连上电脑，`TARE`（所有梁上什么都不放）。
2. 依次对每根梁：在它的受力端（不是固定端）挂一个已知重物（200 g 或 500 g，没有砝码就用厨房秤称过的水瓶），发 `CAL <编号> <克数>`，然后取下重物。
3. 装上上层板和孔座，**再 `TARE` 一次**，把上层板和孔座的重量扣掉。之后每次实验开始前也 `TARE` 一次（零点会漂）。
4. 验证：把重物放在上层板几个已知位置，看 Fz 和压力中心对不对（Fz 误差在几个百分点以内，压力中心误差在几毫米以内）。

在 Python 里：

```python
from real.forcesense import ForceSensor
s = ForceSensor.open("/dev/loadcell")      # 没设 udev 规则就用 /dev/ttyACM0
print(s.info())                            # 4 路的 rate_hz 应该都接近 80
s.tare(); s.calibrate_cell(0, 500)         # ……
```

标定系数（零点、每牛顿的读数）存在 ESP32 的 NVS 里，断电不丢。固件只发原始读数，换算成牛顿在电脑上做，这样日志里保留的是原始数据。

## 协议

小端字节序。每帧：

```
0xA5 0x5A | type u8 | len u16 | payload[len] | crc u16
```

`crc` = CRC-16/CCITT-FALSE（多项式 0x1021，初值 0xFFFF），算 `type`、`len` 和 `payload` 三部分。

| type | 内容 |
|---|---|
| `0x01` DATA | `seq u32`，然后 4 组 `(t_us u32, raw i32)`，共 36 字节。`t_us` 是这一路这次采样的 `micros()`，约 71.6 分钟回绕一次 |
| `0x02` TEXT | 命令的回复，ASCII，`OK ...` 或 `ERR ...` |

每一路采到新数据后，固件马上读出来并打上时间戳；4 路都有新数据了，才发一帧 DATA。所以帧率等于最慢那一路的采样率，同一帧里 4 个读数的时间差最多一个采样周期（80 Hz 时 12.5 ms）。

命令（一行 ASCII，以 `\n` 结尾），每条回一个 TEXT 帧：

| 命令 | 作用 |
|---|---|
| `START` / `STOP` | 开始 / 停止发送 DATA |
| `TARE` | 每一路平均 160 个读数作为零点（80 Hz 下约 2 s），存进 NVS |
| `CAL <编号> <克数>` | 这一路单独挂着已知重物时，算出每牛顿的读数，存进 NVS |
| `GET` | 以 JSON 返回标定系数 |
| `INFO` | 固件版本、引脚、每一路实测的采样率、是否掉线 |
| `RESET_CAL` | 零点清零，系数设为 1 |

`real/loadcell_protocol.py` 是同一协议的 Python 实现；`tests/test_forcesense.py` 用 `MockLoadCellDevice`（行为和固件一致）测试，不需要硬件。
