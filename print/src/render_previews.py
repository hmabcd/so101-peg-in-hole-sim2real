"""PNG previews of the printed parts, rendered with MuJoCo (proper depth buffer).

    MUJOCO_GL=egl python print/src/render_previews.py      -> print/figures/*.png
"""

from pathlib import Path
import os
import sys
import tempfile

# matplotlib must be imported before cadquery: OCP ships an older libexpat that
# otherwise shadows the one Python's pyexpat needs.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import cadquery as cq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_parts as mp  # noqa: E402

OUT = mp.ROOT / "figures"
GREY, GOLD, BLUE, STEEL = (0.80, 0.80, 0.76), (0.90, 0.70, 0.32), (0.42, 0.57, 0.82), (0.55, 0.56, 0.62)


def render(parts, path, azim=-55, elev=-22, dist_scale=2.3, size=(900, 700)):
    """parts: list of (cadquery Shape in mm, rgb). Writes a PNG."""
    with tempfile.TemporaryDirectory() as tmp:
        assets, geoms = [], []
        pts = []
        for i, (shape, rgb) in enumerate(parts):
            f = Path(tmp) / f"p{i}.stl"
            cq.exporters.export(shape, str(f), tolerance=0.02, angularTolerance=0.1)
            assets.append(f'<mesh name="m{i}" file="{f}" scale=".001 .001 .001"/>')
            geoms.append(f'<geom type="mesh" mesh="m{i}" rgba="{rgb[0]} {rgb[1]} {rgb[2]} 1"/>')
            bb = shape.BoundingBox()
            pts += [(bb.xmin, bb.ymin, bb.zmin), (bb.xmax, bb.ymax, bb.zmax)]
        xml = f"""<mujoco><compiler meshdir="{tmp}"/>
          <visual><global offwidth="{size[0]}" offheight="{size[1]}"/>
            <headlight ambient=".45 .45 .45" diffuse=".55 .55 .55" specular=".05 .05 .05"/></visual>
          <asset><texture type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="8" height="8"/>
            {''.join(assets)}</asset>
          <worldbody><light pos=".3 -.3 .6" dir="-.4 .4 -1" diffuse=".35 .35 .35"/>{''.join(geoms)}</worldbody>
        </mujoco>"""
        model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    pts = np.array(pts) / 1000
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (pts.min(0) + pts.max(0)) / 2
    cam.distance = dist_scale * np.linalg.norm(pts.max(0) - pts.min(0)) / 2
    cam.azimuth, cam.elevation = azim, elev
    with mujoco.Renderer(model, height=size[1], width=size[0]) as r:
        r.update_scene(data, camera=cam)
        img = r.render()
    plt.imsave(path, img)


def section(shape):
    """Keep the y >= 0 half to show the inside."""
    return shape.intersect(cq.Workplane("XY").box(400, 200, 400).translate((0, 100, 0)).val())


def layout_plot(p, path):
    cells = mp.cell_layout(p)
    fig, ax = plt.subplots(figsize=(5.2, 5.2), dpi=150)
    half = p.plate / 2
    ax.add_patch(plt.Rectangle((-half, -half), p.plate, p.plate, fill=False, lw=1.0, ec="0.3"))
    ax.add_patch(plt.Rectangle((-p.block_size / 2,) * 2, p.block_size, p.block_size,
                               fill=False, lw=0.8, ec="0.5", ls="--"))
    ax.add_patch(plt.Circle((0, 0), (p.peg_d + p.clearances[1]) / 2, fill=False, lw=0.8, ec="0.5", ls="--"))
    for c in cells:
        ang = np.deg2rad(c["angle_deg"])
        u, v = np.array([np.cos(ang), np.sin(ang)]), np.array([-np.sin(ang), np.cos(ang)])
        ctr = np.array(c["centre"])
        corners = [ctr + sx * p.cell_len / 2 * u + sy * p.cell_w / 2 * v
                   for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        ax.add_patch(plt.Polygon(corners, closed=True, fc="0.88", ec="0.25", lw=0.8))
        for hx, hy in c["fixed_holes"]:
            ax.add_patch(plt.Circle((hx, hy), p.fixed_bolt_clear / 2, fc="white", ec="0.25", lw=0.7))
        for hx, hy in c["load_holes"]:
            ax.add_patch(plt.Circle((hx, hy), p.load_bolt_clear / 2, fc="0.25", ec="0.25", lw=0.7))
        lx, ly = c["load_point"]
        ax.plot(lx, ly, marker="+", color="k", ms=9, mew=1.2)
        ax.annotate(f"S{c['index']}\n({lx:.1f}, {ly:.1f})", (lx, ly), fontsize=7, family="serif",
                    xytext=(lx * 0.62, ly * 0.62), ha="center", va="center")
    ax.annotate("", (half - 4, 0), (half - 18, 0), arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.text(half - 11, 3, "+x", fontsize=7, family="serif", ha="center")
    ax.set_aspect("equal"); ax.set_xlim(-half - 4, half + 4); ax.set_ylim(-half - 4, half + 4)
    ax.set_xlabel("x (mm)", family="serif", fontsize=8); ax.set_ylabel("y (mm)", family="serif", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title("Sensor base, top view (upper plate removed)\n"
                 "open circle: fixed end -> lower plate;  filled: load end -> upper plate;  + load point",
                 fontsize=7.5, family="serif")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main():
    p = mp.Params()
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.png"):
        old.unlink()
    h = mp.heights(p)
    peg = mp.make_peg(p).val()
    block = mp.make_hole_block(p, p.clearances[1]).val()
    lower, upper = mp.make_lower_plate(p).val(), mp.make_upper_plate(p).val()
    bars = [mp.make_cell_dummy(p).rotate((0, 0, 0), (0, 0, 1), c["angle_deg"])
            .translate((*c["centre"], h["cell_bottom"] + p.cell_h / 2)).val() for c in mp.cell_layout(p)]

    render([(peg, BLUE)], OUT / "peg.png", elev=-10, dist_scale=2.6)
    render([(section(block), GOLD)], OUT / "hole_block_section.png", azim=90, elev=-15, dist_scale=2.4)
    render([(lower, GREY)], OUT / "lower_plate.png", elev=-40)
    render([(upper, GREY)], OUT / "upper_plate_underside.png", elev=35)
    render([(mp.make_riser(p).val(), (0.72, 0.6, 0.45))], OUT / "robot_riser.png", azim=-125, elev=-25)
    up = cq.Vector(0, 0, h["upper_plate_top"])
    assembly = [(lower, GREY)] + [(b, STEEL) for b in bars] + [
        (upper.translate(up), GREY), (block.translate(up), GOLD),
        (peg.translate(cq.Vector(0, 0, h["hole_top"] + 12)), BLUE)]
    render(assembly, OUT / "assembly.png", elev=-18, dist_scale=2.0)
    explode = [0, 25, 25, 25, 25, 55, 75, 100]
    render([(s.translate(cq.Vector(0, 0, dz)), col) for (s, col), dz in zip(assembly, explode)],
           OUT / "assembly_exploded.png", elev=-12, dist_scale=2.0, size=(800, 900))
    layout_plot(p, OUT / "sensor_layout_top.png")
    print("wrote", sorted(x.name for x in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
