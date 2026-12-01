"""Bring-up check of the servo registers the safety checks rely on (REVIEW_FIXES.md P1-4).

    conda activate lerobot
    python real/check_arm_registers.py --port /dev/so101_arm

Prints, 5 times a second, for each arm joint: position (deg, LeRobot-normalised), the raw
Present_Load register, its decoded value (real/arm.decode_load) and Present_Temperature; at the
end of the line the lowest Present_Voltage of the six servos (supply check, TROUBLESHOOTING.md §4).

What to do: with torque ON, push one joint by hand in one direction, then the other.
  - The decoded load must change sign with the push direction and stay within +-1000.
  - If the RAW value jumps to 1024..2047 in one direction, LeRobot does not decode the sign
    bit; decode_load handles that, nothing to change.
  - If raw is already negative in one direction, LeRobot decodes it; decode_load passes it on.
Write what you saw into SOFTWARE_PREP.md §6.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.kinematics import JOINTS  # noqa: E402
from real.arm import LeRobotBackend, decode_load  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/so101_arm")
    ap.add_argument("--id", default="so101_sim2real")
    args = ap.parse_args()
    be = LeRobotBackend(args.port, args.id)
    be.connect()
    bus = be.robot.bus
    input("机械臂放在安全的姿势，扶好。按回车开力矩：")
    be.set_torque(True)
    has_voltage = True
    try:
        while True:
            pos = bus.sync_read("Present_Position", list(JOINTS))
            load = bus.sync_read("Present_Load", list(JOINTS), normalize=False)
            temp = bus.sync_read("Present_Temperature", list(JOINTS), normalize=False)
            line = "  ".join(f"{j[:8]:>8s} {pos[j]:7.1f}° raw{int(load[j]):5d} dec{decode_load(load[j]):5d} {int(temp[j]):3d}C"
                             for j in JOINTS)
            if has_voltage:
                try:                                   # 0.1 V units; register name as in LeRobot's table
                    volt = bus.sync_read("Present_Voltage", list(JOINTS), normalize=False)
                    line += f"  supply min {min(volt.values()) / 10:.1f} V"
                except Exception as e:                 # name differs in this LeRobot version
                    has_voltage = False
                    print(f"(Present_Voltage not readable: {type(e).__name__}: {e})")
            print(line, flush=True)
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            input("\n扶住机械臂，按回车关力矩（Ctrl-C：保持力矩直接退出）：")
            be.set_torque(False)
        except (KeyboardInterrupt, EOFError):
            print("保持力矩。")
        be.close()


if __name__ == "__main__":
    main()
