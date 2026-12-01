"""Scripted baseline on the mock rig over a fixed set of scenarios; writes docs/baseline_mock.md.

    MUJOCO_GL=egl tools/memcap.sh python tools/mock_baseline.py            # ~10 min, prints the table
    MUJOCO_GL=egl tools/memcap.sh python tools/mock_baseline.py --write    # also updates the doc

Re-run after changing the policy, primitives, mock or config and compare with the committed table:
a drop on the mock means the change broke something, before any hardware is involved. The mock is
a kinematic arm with a spring contact (real/mock_world.py), so these numbers say nothing about the
real robot.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.config import HOLE_BLOCKS, Config  # noqa: E402
from real import run_trial  # noqa: E402

# (hole block, true hole minus nominal, mm). Errors within each block's capture range
# R + chamfer - r_peg (D24-easy 8 mm, D24 3.5 mm) and beyond it (lands on the top face).
SCENARIOS = [
    ("D24-easy", (0.0, 0.0)),
    ("D24-easy", (5.0, -3.0)),
    ("D24", (0.0, 0.0)),
    ("D24", (1.5, -1.0)),
    ("D24", (4.5, 0.0)),
    ("D22", (1.5, -1.0)),
    ("D21", (1.5, -1.0)),
    ("D20.5", (1.5, -1.0)),
]


def run(trials: int, start_offset: float, out: Path) -> list[dict]:
    rows = []
    for hole, err in SCENARIOS:
        argv = ["--backend", "mock", "--policy", "scripted", "--hole", hole, "--trials", str(trials),
                "--start-offset-mm", str(start_offset), "--seed", "0",
                f"--hole-error-mm={err[0]},{err[1]}", "--out", str(out)]
        with contextlib.redirect_stdout(io.StringIO()):
            summary = run_trial.main(argv)
        res = [r["result"] for r in summary]
        ok = [r for r in summary if r["result"] == "success"]
        fails = {k: res.count(k) for k in sorted(set(res)) if k != "success"}
        rows.append(dict(
            hole=hole, err=err, n=len(summary), ok=len(ok),
            time=np.mean([r["time_s"] for r in ok]) if ok else float("nan"),
            decisions=np.mean([r["decisions"] for r in ok]) if ok else float("nan"),
            realign=np.mean([r["REALIGN"] for r in summary]),
            withdraw=np.mean([r["WITHDRAW"] for r in summary]),
            max_fz=max(r["max_fz_n"] for r in summary),
            cycle=np.mean([r["cycle_mean_ms"] for r in summary]),
            fails=", ".join(f"{k} x{v}" for k, v in fails.items()) or "-"))
        print(f"{hole:8s} err {err}: {len(ok)}/{len(summary)}  {rows[-1]['fails']}", flush=True)
    return rows


def table(rows: list[dict]) -> str:
    cfg = Config()
    lines = ["| 孔座 | 孔位误差 (mm) | 成功 | 平均用时 (s) | 平均决策数 | 平均 REALIGN | 平均 WITHDRAW | 最大 Fz (N) | 失败 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        d, ch = HOLE_BLOCKS[r["hole"]]
        e = float(np.hypot(*r["err"]))
        lines.append(f"| {r['hole']}（Ø{d:g}，倒角 {ch:g}） | ({r['err'][0]:g}, {r['err'][1]:g})，{e:.1f} | "
                     f"{r['ok']}/{r['n']} | {r['time']:.1f} | {r['decisions']:.0f} | {r['realign']:.1f} | "
                     f"{r['withdraw']:.1f} | {r['max_fz']:.2f} | {r['fails']} |")
    lines.append("")
    lines.append(f"中止阈值 {cfg.fz_abort_n} N；平均控制周期 {np.mean([r['cycle'] for r in rows]):.1f} ms（预算 "
                 f"{1000 / cfg.obs_hz:.0f} ms）。")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--start-offset-mm", type=float, default=1.0)
    ap.add_argument("--write", action="store_true", help="update docs/baseline_mock.md")
    ap.add_argument("--out", default=str(ROOT / "runs" / "baseline"))
    args = ap.parse_args(argv)
    t0 = time.time()
    rows = run(args.trials, args.start_offset_mm, Path(args.out))
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    import mujoco
    header = (f"日期 {time.strftime('%Y-%m-%d')}；代码 `{commit}`{'（加未提交的改动）' if dirty else ''}；"
              f"MuJoCo {mujoco.__version__}；每个场景 {args.trials} 次，起点随机偏 ≤ {args.start_offset_mm:g} mm"
              f"（`--seed 0`）；接触刚度 {Config.load().contact_stiffness_n_per_mm:g} N/mm；"
              f"用时 {(time.time() - t0) / 60:.0f} 分钟。")
    text = table(rows)
    print(header)
    print(text)
    if args.write:
        doc = ROOT / "docs" / "baseline_mock.md"
        doc.write_text(DOC.format(header=header, table=text))
        print("->", doc.relative_to(ROOT))


DOC = """# Mock 基线（脚本策略）

{header}

```bash
MUJOCO_GL=egl tools/memcap.sh python tools/mock_baseline.py --write
```

{table}

怎么读：

- 这是 **mock** 的结果：运动学机械臂、弹簧接触（`real/mock_world.py`）、简化的摩擦和压力中心。它只说明策略、动作、安全检查和日志整条链路是通的，**不能当成真机结果**。
- 用途是对比。改了策略、动作、mock 或配置以后重跑一遍：成功率下降或最大 Fz 上升，说明改动出了问题，这时候还没碰硬件。
- 孔位误差是孔的真实位置减去控制器以为的位置（控制器不知道）。D24-easy 的误差在 8 mm 以内、D24 在 3.5 mm 以内时，轴会落在倒角上；超出就落在孔座顶面上，靠压力中心判断方向（REALIGN）。
- 真机上的成功率、用时和力，到货后按 `SOFTWARE_PREP.md` 第三部分第 8、10 步测，另外记录。
"""


if __name__ == "__main__":
    main()
