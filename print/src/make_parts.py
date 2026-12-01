"""Parametric printed parts for the SO-101 peg-in-hole rig (CadQuery).

Run (sim2real conda env):
    python print/src/make_parts.py                      # all parts with the defaults below
    python print/src/make_parts.py --set cell_len=75 --set cell_hole_pitch=14

Outputs (overwritten every run):
    print/stl/*.stl          parts in print orientation (mm)
    print/step/*.step        same parts as STEP, for SolidWorks / FreeCAD
    print/figures/*.svg      2-D views for the README
    print/sensor_layout.json load-cell load points (mm) for firmware and simulation

Coordinate frames (all mm):
    peg         z = 0 at the tip, +z up the axis, x = jaw-closing direction.
    hole block  z = 0 on its bottom face, hole axis = z.
    sensor base origin at the centre of the TOP face of the upper plate, z up.
                The hole block bolts on at the origin, so the hole axis passes
                through (0, 0).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import cadquery as cq

ROOT = Path(__file__).resolve().parents[1]          # .../sim2real/print


@dataclass
class Params:
    # ---------------- peg ----------------
    peg_d: float = 20.0            # insertion diameter
    peg_len: float = 45.0          # tip -> underside of flange
    peg_tip_chamfer: float = 1.5   # 45 deg chamfer at the tip
    flange_x: float = 56.0         # ledge under both fingertips (x = jaw-closing dir.)
    flange_y: float = 16.0
    flange_t: float = 3.0
    grip_w: float = 34.0           # across the jaws; SO-101 jaws are ~parallel at a 35-38 mm opening
    grip_t: float = 14.0           # along the finger width (fingertips are ~11 mm wide)
    grip_h: float = 24.0

    # ---------------- hole blocks ----------------
    # Diametral clearances (hole D - peg D): 4 / 2 / 1 / 0.5 mm = 2 / 1 / 0.5 / 0.25 mm per side.
    clearances: tuple = (4.0, 2.0, 1.0, 0.5)
    hole_chamfer: float = 1.5      # 45 deg chamfer at the mouth
    # Bring-up block ("D24-easy" in common/config.HOLE_BLOCKS): the D24 bore with a large chamfer.
    # A peg of radius r lands on the chamfer (and is guided in) while its axis is within
    # R + chamfer - r of the hole axis: 3.5 mm for D24 with 1.5 mm, 8 mm with 6 mm. Before the hole
    # position and joint map are measured the error can be several mm, so the first end-to-end runs
    # use this block; the four blocks above are the actual task.
    easy_clearance: float = 4.0
    easy_chamfer: float = 6.0
    hole_depth: float = 30.0       # target insertion depth is 25 mm, as in the original task
    block_size: float = 56.0
    block_floor: float = 5.0       # material under the hole
    vent_d: float = 3.0            # air vent through the floor
    m3_clear: float = 3.4
    m3_cbore_d: float = 6.5
    m3_cbore_depth: float = 3.5
    m3_pitch: float = 42.0         # square pattern of the 4 block bolts
    m3_nut_af: float = 5.7         # hex nut trap across flats (M3 nut = 5.5)
    m3_nut_depth: float = 2.6

    # ---------------- load cells (PLACEHOLDER: check against the product drawing) ----------------
    cell_len: float = 80.0
    cell_w: float = 12.7
    cell_h: float = 12.7
    cell_hole_offset: float = 5.0  # end of bar -> centre of the outer hole
    cell_hole_pitch: float = 15.0  # between the two holes at one end
    fixed_bolt_clear: float = 5.5  # fixed end tapped M5 -> 5.5 clearance
    fixed_bolt_head: float = 9.2   # counterbore for an M5 socket head
    load_bolt_clear: float = 4.5   # load end tapped M4 -> 4.5 clearance
    load_bolt_head: float = 7.6    # counterbore for an M4 socket head
    bolt_cbore_depth: float = 3.0

    # ---------------- sensor base ----------------
    plate: float = 120.0           # square plates
    plate_t: float = 5.0
    pad_h: float = 4.0             # gap between a bar and the plate it must not touch
    pad_margin: float = 2.0        # pad is this much wider than the bar on each side
    pinwheel_e: float = 40.0       # bar axis distance from the centre
    pinwheel_s: float = 10.0       # bar shifted along its axis so the four bars do not collide
    corner_hole: float = 4.5
    corner_inset: float = 6.0

    # ---------------- robot riser (robot base frame of the MuJoCo model, mm) ----------------
    # The SO-101 base (Base_SO101.step, registered to so101_new_calib.xml to 0.07 mm) has four
    # vertical 5 mm holes through a 15.2 mm thick section; its underside is 2.4 mm below the
    # MuJoCo base origin. Footprint x [-22.4, 64.6], y [-55.5, 55.5].
    riser_h: float = 80.0          # block height = base underside above the rig's surface
    riser_x: tuple = (-26.4, 68.6)
    riser_y: float = 59.5          # half width
    riser_flange: float = 12.0
    riser_flange_t: float = 6.0
    base_holes: tuple = ((-14.24, 31.75), (-14.24, -31.75), (55.54, 27.78), (55.54, -27.78))
    m4_clear: float = 4.5
    m4_nut_af: float = 7.3         # M4 nut = 7.0 across flats
    m4_nut_t: float = 3.6          # M4 nut = 3.2 thick
    nut_slot_depth: float = 9.0    # top of the nut slot below the riser top
    m4_hole_depth: float = 25.0
    wood_screw_clear: float = 4.5
    rig_x: float = 180.0           # rig centre in the robot base frame (docs/feasibility.md)


# ----------------------------------------------------------------------------- peg

def make_peg(p: Params) -> cq.Workplane:
    body = (cq.Workplane("XY").circle(p.peg_d / 2).extrude(p.peg_len)
            .faces("<Z").edges().chamfer(p.peg_tip_chamfer))
    flange = (cq.Workplane("XY").workplane(offset=p.peg_len)
              .rect(p.flange_x, p.flange_y).extrude(p.flange_t)
              .edges("|Z").fillet(2.0))
    tab = (cq.Workplane("XY").workplane(offset=p.peg_len + p.flange_t)
           .rect(p.grip_w, p.grip_t).extrude(p.grip_h)
           .edges(">Z").chamfer(1.0))
    return body.union(flange).union(tab)


# ----------------------------------------------------------------------------- hole block

def make_hole_block(p: Params, clearance: float, chamfer: float | None = None) -> cq.Workplane:
    chamfer = p.hole_chamfer if chamfer is None else chamfer
    d_hole = p.peg_d + clearance
    height = p.hole_depth + p.block_floor
    # the chamfer must stay clear of the bolt counterbores (2 mm wall) and leave a bore
    bolt_r = p.m3_pitch / math.sqrt(2) - p.m3_cbore_d / 2
    if d_hole / 2 + chamfer > bolt_r - 2.0 or chamfer >= p.hole_depth - 10.0:
        raise SystemExit(f"chamfer {chamfer} mm too large for a D{d_hole:g} hole in this block")
    blk = (cq.Workplane("XY").box(p.block_size, p.block_size, height, centered=(True, True, False))
           .edges("|Z").fillet(3.0))
    blk = blk.faces(">Z").workplane().hole(d_hole, p.hole_depth)
    # chamfer the mouth only. The top face also has the four R3 corner-fillet arcs, which are
    # circles too: selecting "%CIRCLE" alone chamfered them as well, and a chamfer larger than the
    # fillet radius leaves a degenerate solid on which the next booleans run out of memory.
    mouth = [e for e in blk.faces(">Z").edges("%CIRCLE").vals() if abs(e.radius() - d_hole / 2) < 1e-3]
    assert len(mouth) == 1, f"expected one mouth edge, found {len(mouth)}"
    blk = blk.newObject(mouth).chamfer(chamfer)
    blk = blk.faces("<Z").workplane().hole(p.vent_d)              # through the floor
    half = p.m3_pitch / 2
    pts = [(sx * half, sy * half) for sx in (-1, 1) for sy in (-1, 1)]
    blk = (blk.faces(">Z").workplane(origin=(0, 0, height)).pushPoints(pts)
           .cboreHole(p.m3_clear, p.m3_cbore_d, p.m3_cbore_depth))
    label = f"D{d_hole:.1f}" + ("" if chamfer == p.hole_chamfer else f" C{chamfer:g}")
    try:
        blk = (blk.faces("<Y").workplane(centerOption="CenterOfBoundBox")
               .text(label, 7.0, -0.6, combine="cut", halign="center", valign="center"))
    except Exception as exc:                                       # no font available
        print(f"  (label '{label}' skipped: {exc})")
    return blk


# ----------------------------------------------------------------------------- sensor base

def _rot(v, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return (c * v[0] - s * v[1], s * v[0] + c * v[1])


def cell_layout(p: Params) -> list[dict]:
    """Four bars in a pinwheel. Bar k is bar 0 rotated by 90*k deg about z.

    Bar 0 runs along +x at y = -e, shifted by +s along x. Its +x end is the
    LOAD end (bolted to the upper plate); its -x end is the FIXED end (bolted
    to the lower plate).
    """
    L, off, pitch = p.cell_len, p.cell_hole_offset, p.cell_hole_pitch
    cells = []
    for k in range(4):
        ang = 90.0 * k
        centre = _rot((p.pinwheel_s, -p.pinwheel_e), ang)
        axis = _rot((1.0, 0.0), ang)
        at = lambda t: (centre[0] + axis[0] * t, centre[1] + axis[1] * t)
        fixed_holes = [at(-L / 2 + off), at(-L / 2 + off + pitch)]
        load_holes = [at(L / 2 - off), at(L / 2 - off - pitch)]
        pad_len = off + pitch + 5.0
        cells.append(dict(
            index=k, angle_deg=ang, centre=centre, axis=axis,
            fixed_holes=fixed_holes, load_holes=load_holes,
            load_point=at(L / 2 - off - pitch / 2),
            fixed_pad=dict(centre=at(-L / 2 + pad_len / 2 - 0.5), length=pad_len + 1.0),
            load_pad=dict(centre=at(L / 2 - pad_len / 2 + 0.5), length=pad_len + 1.0),
        ))
    return cells


def _pad(p: Params, pad: dict, angle: float, z0: float, h: float) -> cq.Workplane:
    w = p.cell_w + 2 * p.pad_margin
    return (cq.Workplane("XY").workplane(offset=z0)
            .center(*pad["centre"]).transformed(rotate=(0, 0, angle))
            .rect(pad["length"], w).extrude(h))


def make_lower_plate(p: Params) -> cq.Workplane:
    """Printed as modelled: bottom face on the bed, pads up."""
    plate = (cq.Workplane("XY").box(p.plate, p.plate, p.plate_t, centered=(True, True, False))
             .edges("|Z").fillet(4.0))
    for c in cell_layout(p):
        plate = plate.union(_pad(p, c["fixed_pad"], c["angle_deg"], p.plate_t, p.pad_h))
    holes = [h for c in cell_layout(p) for h in c["fixed_holes"]]
    plate = (plate.faces("<Z").workplane(origin=(0, 0, 0)).pushPoints([(x, -y) for x, y in holes])
             .cboreHole(p.fixed_bolt_clear, p.fixed_bolt_head, p.bolt_cbore_depth))
    k = p.plate / 2 - p.corner_inset
    plate = (plate.faces("<Z").workplane(origin=(0, 0, 0))
             .pushPoints([(sx * k, sy * k) for sx in (-1, 1) for sy in (-1, 1)]).hole(p.corner_hole))
    return plate


def make_upper_plate(p: Params) -> cq.Workplane:
    """Modelled in assembly pose (top face at z = 0, pads hanging below).

    Export flips it so the flat top face lies on the bed and the pads point up.
    """
    plate = (cq.Workplane("XY").box(p.plate, p.plate, p.plate_t, centered=(True, True, False))
             .translate((0, 0, -p.plate_t)).edges("|Z").fillet(4.0))
    for c in cell_layout(p):
        plate = plate.union(_pad(p, c["load_pad"], c["angle_deg"], -p.plate_t - p.pad_h, p.pad_h))
    holes = [h for c in cell_layout(p) for h in c["load_holes"]]
    plate = (plate.faces(">Z").workplane(origin=(0, 0, 0)).pushPoints(holes)
             .cboreHole(p.load_bolt_clear, p.load_bolt_head, p.bolt_cbore_depth))
    half = p.m3_pitch / 2
    pts = [(sx * half, sy * half) for sx in (-1, 1) for sy in (-1, 1)]
    plate = plate.faces(">Z").workplane(origin=(0, 0, 0)).pushPoints(pts).hole(p.m3_clear)
    nut = (cq.Workplane("XY").workplane(offset=-p.plate_t).pushPoints(pts)
           .polygon(6, p.m3_nut_af / math.cos(math.radians(30))).extrude(p.m3_nut_depth))
    plate = plate.cut(nut)
    # mark +x so the plate is not mounted rotated relative to sensor_layout.json
    arrow = (cq.Workplane("XY").center(p.plate / 2 - 12, 0)
             .polyline([(-5, -3), (3, -3), (3, -6), (8, 0), (3, 6), (3, 3), (-5, 3)]).close()
             .extrude(-0.6))
    return plate.cut(arrow)


def riser_flange_holes(p: Params) -> list[tuple[float, float]]:
    x0, x1 = p.riser_x
    xf0, xf1, yf = x0 - p.riser_flange / 2, x1 + p.riser_flange / 2, p.riser_y + p.riser_flange / 2
    return [(x, s * yf) for x in (xf0, (x0 + x1) / 2, xf1) for s in (-1, 1)]


def make_riser(p: Params) -> cq.Workplane:
    """Solid block (print upright, flange on the bed). Modelled in the robot base frame with
    its top at z = 0; export shifts it so the bottom is at z = 0.

    The robot base bolts on with four M4 x 30 into captive nuts slid in from the +/-y faces.
    """
    x0, x1 = p.riser_x
    w, h = x1 - x0, p.riser_h
    cx = (x0 + x1) / 2
    block = (cq.Workplane("XY").box(w, 2 * p.riser_y, h, centered=(True, True, False))
             .translate((cx, 0, -h)).edges("|Z").fillet(4.0))
    flange = (cq.Workplane("XY").box(w + 2 * p.riser_flange, 2 * (p.riser_y + p.riser_flange),
                                     p.riser_flange_t, centered=(True, True, False))
              .translate((cx, 0, -h)).edges("|Z").fillet(6.0))
    riser = block.union(flange)
    # M4 holes from the top + captive-nut slots from the nearest side face
    for hx, hy in p.base_holes:
        hole = (cq.Workplane("XY").center(hx, hy).circle(p.m4_clear / 2)
                .extrude(-p.m4_hole_depth))
        side = 1 if hy > 0 else -1
        slot_len = p.riser_y - abs(hy) + p.m4_nut_af / 2 + 0.5
        slot = (cq.Workplane("XY").box(p.m4_nut_af, slot_len + 1.0, p.m4_nut_t, centered=(True, False, False))
                .translate((hx, 0, -p.nut_slot_depth - p.m4_nut_t)))
        slot = slot.translate((0, hy - side * p.m4_nut_af / 2 - (0 if side > 0 else slot_len + 1.0), 0))
        riser = riser.cut(hole).cut(slot)
    riser = (riser.faces("<Z").workplane(origin=(0, 0, -h)).pushPoints([(x, -y) for x, y in riser_flange_holes(p)])
             .hole(p.wood_screw_clear))
    # engrave "+x" on the top so the riser is not mounted backwards
    arrow = (cq.Workplane("XY").center(x1 - 10, 0)
             .polyline([(-6, -2.5), (2, -2.5), (2, -5.5), (7, 0), (2, 5.5), (2, 2.5), (-6, 2.5)]).close()
             .extrude(-0.6))
    return riser.cut(arrow)


def make_cell_dummy(p: Params) -> cq.Workplane:
    """Load-cell bar for the assembly view only (not printed)."""
    return cq.Workplane("XY").box(p.cell_len, p.cell_w, p.cell_h)


# ----------------------------------------------------------------------------- assembly + export

def heights(p: Params) -> dict:
    """z of each interface, measured from the table (bottom of the lower plate)."""
    cell_bottom = p.plate_t + p.pad_h
    cell_top = cell_bottom + p.cell_h
    upper_top = cell_top + p.pad_h + p.plate_t
    block_top = upper_top + p.hole_depth + p.block_floor
    return dict(cell_bottom=cell_bottom, cell_top=cell_top, upper_plate_top=upper_top,
                hole_top=block_top, hole_bottom=block_top - p.hole_depth)


def make_assembly(p: Params, clearance: float) -> cq.Assembly:
    h = heights(p)
    asm = cq.Assembly(name="sensor_base")
    asm.add(make_lower_plate(p), name="lower_plate", color=cq.Color(0.85, 0.85, 0.8))
    for c in cell_layout(p):
        cell = (make_cell_dummy(p).rotate((0, 0, 0), (0, 0, 1), c["angle_deg"])
                .translate((*c["centre"], h["cell_bottom"] + p.cell_h / 2)))
        asm.add(cell, name=f"cell{c['index']}", color=cq.Color(0.6, 0.6, 0.65))
    asm.add(make_upper_plate(p).translate((0, 0, h["upper_plate_top"])),
            name="upper_plate", color=cq.Color(0.85, 0.85, 0.8))
    asm.add(make_hole_block(p, clearance).translate((0, 0, h["upper_plate_top"])),
            name="hole_block", color=cq.Color(0.95, 0.75, 0.3))
    asm.add(make_peg(p).translate((0, 0, h["hole_top"] + 10)), name="peg",
            color=cq.Color(0.4, 0.55, 0.8))
    return asm


def check_clearances(p: Params, min_gap: float = 1.0):
    """Each bar may touch only its own two pads. Anything else must keep min_gap."""
    h = heights(p)
    lower = make_lower_plate(p).val()
    upper = make_upper_plate(p).translate((0, 0, h["upper_plate_top"])).val()
    cells = cell_layout(p)
    bars = [make_cell_dummy(p).rotate((0, 0, 0), (0, 0, 1), c["angle_deg"])
            .translate((*c["centre"], h["cell_bottom"] + p.cell_h / 2)).val() for c in cells]
    problems = []
    for i, bar in enumerate(bars):
        for j, other in enumerate(bars[i + 1:], start=i + 1):
            gap = bar.distance(other)
            if gap < min_gap:
                problems.append(f"bar {i} - bar {j}: gap {gap:.2f} mm")
        # pads of the OTHER bars must not reach this bar
        for c in cells:
            if c["index"] == i:
                continue
            lp = _pad(p, c["fixed_pad"], c["angle_deg"], p.plate_t, p.pad_h).val()
            up = _pad(p, c["load_pad"], c["angle_deg"], h["cell_top"], p.pad_h).val()
            for name, pad in (("lower pad", lp), ("upper pad", up)):
                gap = bar.distance(pad)
                if gap < min_gap:
                    problems.append(f"bar {i} - {name} of bar {c['index']}: gap {gap:.2f} mm")
    for name, plate in (("lower plate", lower), ("upper plate", upper)):
        for i, bar in enumerate(bars):
            vol = bar.intersect(plate).Volume()
            if vol > 1e-3:
                problems.append(f"bar {i} overlaps {name} by {vol:.1f} mm^3")
    print("Clearance check:", "OK" if not problems else "")
    for line in problems:
        print("  !!", line)
    if problems:
        raise SystemExit("fix the layout parameters (pinwheel_e / pinwheel_s / pad_margin)")


def export(shape: cq.Workplane, name: str, svg_view=(1, -1, 0.8)):
    for sub in ("stl", "step", "figures"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)
    cq.exporters.export(shape, str(ROOT / "stl" / f"{name}.stl"), tolerance=0.02, angularTolerance=0.1)
    cq.exporters.export(shape, str(ROOT / "step" / f"{name}.step"))
    cq.exporters.export(shape, str(ROOT / "figures" / f"{name}.svg"),
                        opt=dict(width=480, height=360, marginLeft=20, marginTop=20,
                                 projectionDir=svg_view, showAxes=False, showHidden=False,
                                 strokeWidth=0.4))
    bb = shape.val().BoundingBox()
    print(f"  {name:28s} {bb.xlen:6.1f} x {bb.ylen:6.1f} x {bb.zlen:6.1f} mm")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a parameter, e.g. --set cell_len=75")
    args = ap.parse_args()
    p = Params()
    types = {f.name: f.type for f in fields(Params)}
    for kv in args.set:
        key, value = kv.split("=", 1)
        if key not in types:
            raise SystemExit(f"unknown parameter {key}")
        setattr(p, key, tuple(float(v) for v in value.split(",")) if key == "clearances" else float(value))

    print("Exporting parts:")
    export(make_peg(p), "peg_d20")
    for c in p.clearances:
        export(make_hole_block(p, c), f"hole_D{p.peg_d + c:.1f}_c{c:g}".replace(".", "p"))
    c, ch = p.easy_clearance, p.easy_chamfer
    export(make_hole_block(p, c, ch), f"hole_D{p.peg_d + c:.1f}_c{c:g}_ch{ch:g}".replace(".", "p"))
    export(make_lower_plate(p), "base_lower_plate")
    export(make_upper_plate(p).rotate((0, 0, 0), (1, 0, 0), 180), "base_upper_plate")
    export(make_riser(p).translate((0, 0, p.riser_h)), f"robot_riser_{p.riser_h:.0f}mm")
    check_clearances(p)

    asm = make_assembly(p, p.clearances[1])
    asm.save(str(ROOT / "step" / "assembly_sensor_base.step"))
    cq.exporters.export(asm.toCompound(), str(ROOT / "figures" / "assembly.svg"),
                        opt=dict(width=640, height=480, marginLeft=20, marginTop=20,
                                 projectionDir=(1, -1, 0.6), showAxes=False, showHidden=False,
                                 strokeWidth=0.4))
    cells = cell_layout(p)
    layout = dict(
        note="mm. Origin: centre of the upper-plate top face (= hole axis), z up. "
             "load_point = centroid of the two load-end bolts, where the bar takes the upper plate's load.",
        params=asdict(p), heights_from_table=heights(p),
        cells=[dict(index=c["index"], load_point=[round(v, 3) for v in c["load_point"]],
                    load_holes=[[round(v, 3) for v in h] for h in c["load_holes"]],
                    fixed_holes=[[round(v, 3) for v in h] for h in c["fixed_holes"]]) for c in cells],
    )
    (ROOT / "sensor_layout.json").write_text(json.dumps(layout, indent=2))
    print("Heights from the table (mm):", {k: round(v, 1) for k, v in heights(p).items()})
    print("Load points (mm):", [tuple(round(v, 1) for v in c["load_point"]) for c in cells])


if __name__ == "__main__":
    main()
