"""Interactive 3-D view of the whole setup in MuJoCo's native viewer.

    python sim/view_setup.py            # 80 mm riser, rig at (rig_x, 0)

SO-101 on the printed riser, the load-cell base, the D22 hole block and the peg in the
gripper. The arm plays the insertion stroke found by the feasibility IK (20 mm above
the mouth -> 25 mm deep and back). Space pauses / resumes. Mouse: left drag rotates,
right drag pans, scroll zooms; double-click a part to select it.
"""

import os
import sys
import time
from pathlib import Path

os.environ["MUJOCO_GL"] = "glfw"          # the viewer needs a window, not EGL
# On Ubuntu's Wayland session GLFW's native backend gives a window without a title bar
# (libdecor-gtk fails to load); the X11 build via XWayland gives a normal window.
os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")
sys.path.insert(0, str(Path(__file__).resolve().parent / "feasibility"))
import mujoco                             # noqa: E402
import mujoco.viewer                      # noqa: E402
import numpy as np                        # noqa: E402
import so101_feasibility as F             # noqa: E402

RISER_MM = 80.0


def main():
    model, _ = F.build_model(RISER_MM)
    arm = F.Arm(model, RISER_MM)
    r = F.evaluate(arm, F.P["rig_x"] * F.MM, 0.0)
    if r is None:
        raise SystemExit("no IK solution for the configured rig position")
    qs = r["q"]
    down = np.vstack([np.linspace(qs[i], qs[i + 1], 12, endpoint=False) for i in range(len(qs) - 1)] + [qs[-1]])
    path = np.vstack([np.repeat(down[:1], 25, 0), down, np.repeat(down[-1:], 40, 0), down[::-1]])

    paused = [False]

    def on_key(keycode):
        if keycode == 32:                 # space
            paused[0] = not paused[0]

    k = 0
    with mujoco.viewer.launch_passive(model, arm.d, key_callback=on_key,
                                      show_left_ui=False, show_right_ui=False) as v:
        v.cam.lookat[:] = [0.11, 0.0, 0.0]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.75, 145, -20
        while v.is_running():
            with v.lock():
                arm.set(path[k % len(path)])
            v.sync()
            if not paused[0]:
                k += 1
            time.sleep(0.04)


if __name__ == "__main__":
    main()
