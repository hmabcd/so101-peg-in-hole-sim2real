"""1:1 drilling template for the common baseboard (A3 landscape PDF).

    python print/src/make_baseboard_template.py      -> print/baseboard_template_A3.pdf

Everything is drawn in the robot base frame of the MuJoCo model (mm), so the rig lands
exactly where docs/feasibility.md evaluated it: hole axis at (rig_x, 0).
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_parts as mp  # noqa: E402

PAGE_W, PAGE_H = 420.0, 297.0          # A3 landscape, mm
PAN_AXIS = (38.84, 0.0)                # shoulder_pan axis in the base frame


def _font():
    for f in font_manager.findSystemFonts():
        if "NotoSansCJK-Regular" in f or "NotoSansCJK-Medium" in f:
            font_manager.fontManager.addfont(f)
            return font_manager.FontProperties(fname=f).get_name()
    return None


def drill(ax, x, y, d, label=None, dy=6):
    ax.add_patch(plt.Circle((x, y), d / 2, fill=False, lw=0.5, ec="k"))
    ax.plot([x - 5, x + 5], [y, y], "k-", lw=0.3); ax.plot([x, x], [y - 5, y + 5], "k-", lw=0.3)
    if label:
        ax.text(x, y + dy, label, fontsize=5.5, ha="center", va="center")


def rect(ax, x0, x1, y0, y1, **kw):
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, **kw))


def main():
    p = mp.Params()
    fam = _font()
    if fam:
        plt.rcParams["font.family"] = fam
    fig = plt.figure(figsize=(PAGE_W / 25.4, PAGE_H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    # page coordinates = base frame + offset; content spans x -50..250
    ox, oy = 70.0, PAGE_H / 2 + 10
    ax.set_xlim(-ox, PAGE_W - ox); ax.set_ylim(-oy, PAGE_H - oy)
    ax.set_aspect("equal"); ax.axis("off")

    # riser
    x0, x1 = p.riser_x
    f = p.riser_flange
    rect(ax, x0 - f, x1 + f, -(p.riser_y + f), p.riser_y + f, lw=0.8, ec="k")
    rect(ax, x0, x1, -p.riser_y, p.riser_y, lw=0.5, ec="k", ls="--")
    for i, (hx, hy) in enumerate(mp.riser_flange_holes(p)):
        drill(ax, hx, hy, p.wood_screw_clear, f"R{i + 1}", dy=-7 if hy > 0 else 7)
    ax.text((x0 + x1) / 2, -p.riser_y - f - 8, f"垫高块（{p.riser_h:.0f} mm）外轮廓：实线 = 法兰，虚线 = 块体",
            fontsize=6.5, ha="center")
    ax.plot(*PAN_AXIS, marker="+", ms=14, mew=0.8, color="k")
    ax.add_patch(plt.Circle(PAN_AXIS, 3, fill=False, lw=0.5))
    ax.text(PAN_AXIS[0], 9, "肩部转轴 (38.8, 0)", fontsize=6, ha="center")
    ax.plot(0, 0, marker="x", ms=5, mew=0.6, color="k")
    ax.text(0, -6, "MuJoCo 底座原点 (0, 0)", fontsize=5.5, ha="center")

    # rig
    cx, half = p.rig_x, p.plate / 2
    rect(ax, cx - half, cx + half, -half, half, lw=0.8, ec="k")
    k = half - p.corner_inset
    for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        drill(ax, cx + sx * k, sy * k, p.corner_hole, f"B{i + 1}", dy=-7 if sy > 0 else 7)
    ax.plot(cx, 0, marker="+", ms=14, mew=0.8, color="k")
    ax.add_patch(plt.Circle((cx, 0), (p.peg_d + p.clearances[1]) / 2, fill=False, lw=0.4, ls=":"))
    ax.text(cx, 16, f"孔中心 ({cx:.0f}, 0)", fontsize=6.5, ha="center")
    ax.text(cx, -half - 8, "传感器底板（下层板 120 × 120）外轮廓", fontsize=6.5, ha="center")
    ax.annotate("", (cx + half - 12, -half + 30), (cx + half - 36, -half + 30),
                arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.text(cx + half - 24, -half + 35, "+x", fontsize=7, ha="center")

    # x axis line between the two
    ax.plot([x1 + f + 4, cx - half - 4], [0, 0], "k-", lw=0.3, ls="-.")
    ax.text((x1 + f + cx - half) / 2, 3, "+x（机械臂正前方）", fontsize=6, ha="center")

    # scale check
    sx0, sy0 = -50, -oy + 22
    ax.plot([sx0, sx0 + 100], [sy0, sy0], "k-", lw=1.0)
    for t in range(0, 101, 10):
        ax.plot([sx0 + t, sx0 + t], [sy0, sy0 + (4 if t % 50 == 0 else 2)], "k-", lw=0.5)
    ax.text(sx0 + 50, sy0 - 7, "100 mm：打印后先用尺子量这条线，不是 100 mm 就别用", fontsize=6.5, ha="center")
    rect(ax, sx0 + 120, sx0 + 170, sy0 - 4, sy0 + 46, lw=0.6, ec="k")
    ax.text(sx0 + 145, sy0 + 21, "50 × 50 mm", fontsize=6, ha="center", va="center")

    notes = [
        "SO-101 插孔实验 公共底板钻孔模板（A3 横向，1:1）",
        "打印：选“实际大小 / 100%”，不要“适合页面”。量过比例尺再用。",
        f"R1–R6：垫高块法兰的木螺丝孔（Ø{p.wood_screw_clear} 通孔，用 4 × 16 木螺丝）。",
        f"B1–B4：传感器底板下层板的四角孔（Ø{p.corner_hole}，用 4 × 16 木螺丝）。",
        "用法：模板贴在底板上，用锥子在十字中心扎点，再按点钻 Ø3 引孔。",
        "传感器底板上刻的 +x 箭头、垫高块顶面的箭头，都朝向右边（+x）。",
        "坐标都是 MuJoCo 模型的底座坐标系（mm），和 docs/feasibility.md 一致。",
    ]
    for i, t in enumerate(notes):
        ax.text(-ox + 12, PAGE_H - oy - 14 - 7 * i, t, fontsize=7.5 if i == 0 else 6.5,
                weight="bold" if i == 0 else "normal")
    out = mp.ROOT / "baseboard_template_A3.pdf"
    fig.savefig(out)
    fig.savefig(mp.ROOT / "figures" / "baseboard_template.png", dpi=90)
    plt.close(fig)
    print("wrote", out, "| font:", fam)


if __name__ == "__main__":
    main()
