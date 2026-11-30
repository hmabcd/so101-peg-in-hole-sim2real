"""One configuration for simulation and the real rig (values decided in SOFTWARE_PREP.md §5).

    cfg = Config.load()                      # config/default.json, if present, overrides the defaults
    cfg = Config.load(overrides={"fz_abort_n": 5.0})

Units: mm, s, N, degrees, unless a name says otherwise.

Task frame: origin at the centre of the hole mouth, axes parallel to the robot base frame,
z up. Insertion depth = -z of the peg tip. The hole position in the robot base frame is
`hole_xy_mm` (nominal, from the baseboard template) plus `hole_offset_mm` (measured in step 7
of the bring-up).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSON = ROOT / "config" / "default.json"


@dataclass
class Config:
    # rig geometry
    riser_mm: float = 80.0
    hole_xy_mm: tuple[float, float] = (180.0, 0.0)
    hole_offset_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    hole_diameter_mm: float = 24.0          # the hole block in use (D24 first)
    peg_diameter_mm: float = 20.0
    hole_chamfer_mm: float = 1.5
    hole_depth_mm: float = 30.0

    # timing
    decision_hz: float = 4.0                # policy decisions per second
    obs_hz: float = 20.0                    # observation frames per second
    history_s: float = 0.5                  # history window -> 11 frames at 20 Hz
    trial_timeout_s: float = 20.0

    # primitives (implemented by the user in common/primitives.py)
    approach_height_mm: float = 20.0        # start of the stroke above the mouth
    target_depth_mm: float = 25.0
    continue_step_mm: float = 1.0           # per decision
    withdraw_step_mm: float = 2.0           # per decision
    realign_step_mm: float = 1.0            # per decision
    realign_min_fz_n: float = 0.5           # below this the CoP is not trusted -> spiral search
    spiral_radius_step_mm: float = 0.2
    spiral_angle_step_deg: float = 60.0
    spiral_max_radius_mm: float = 2.0
    workspace_radius_mm: float = 5.0        # lateral targets are clipped to this circle

    # scripted baseline (common/policies.ScriptedPolicy)
    policy_contact_fz_n: float = 1.0        # contact outside the bore -> REALIGN against the CoP
    policy_unload_fz_n: float = 3.0         # pressing harder than this -> WITHDRAW one step first
    policy_stall_mm: float = 0.2            # depth progress per decision below this = stalled

    # sensing and safety
    contact_fz_n: float = 0.5
    max_force_age_s: float = 0.1            # newest load-cell frame older than this -> abort
    static_speed_mm_s: float = 0.5          # lateral tip speed below this counts as not sliding
    force_lever_mm: float = 44.0            # load-cell plane (cell_top 21.7) to hole mouth (65.7); check in step 6
    mock_friction_mu: float = 0.4           # mock only: PLA on PLA while sliding
    fz_abort_n: float = 6.0                 # SOFTWARE_PREP.md §5
    load_abort_frac: float = 0.6            # servo Present_Load as a fraction of max torque
    temp_abort_c: float = 60.0
    success_depth_tol_mm: float = 0.5

    # arm motion
    joint_margin_deg: float = 3.0
    max_step_deg: float = 2.0               # per command
    max_speed_deg_s: float = 30.0
    arm_rate_hz: float = 50.0
    move_tol_deg: float = 1.0               # steady-state error allowed by move_to; measure in step 5
    park_speed_deg_s: float = 15.0
    # Parking pose before torque-off (sim-frame degrees). Found in MuJoCo: pan 90 deg to the -y side
    # (away from the rig), arm low and stretched; lowest point 34 mm above the table, gravity torque
    # <= 0.56 N m, joint path from above the hole collision-free. Keep that side clear (~35 cm).
    # Re-check on the real arm in bring-up step 4.
    park_q_deg: tuple[float, float, float, float, float] = (90.0, 60.0, 35.0, -80.0, 0.0)

    extra: dict = field(default_factory=dict)

    @property
    def history_frames(self) -> int:
        return int(round(self.history_s * self.obs_hz)) + 1

    @property
    def frames_per_decision(self) -> int:
        return int(round(self.obs_hz / self.decision_hz))

    @classmethod
    def load(cls, path: Path | None = DEFAULT_JSON, overrides: dict | None = None) -> "Config":
        values: dict = {}
        if path is not None and Path(path).exists():
            values.update(json.loads(Path(path).read_text()))
        values.update(overrides or {})
        names = {f.name for f in fields(cls)}
        unknown = set(values) - names
        if unknown:
            raise KeyError(f"unknown config keys: {sorted(unknown)}")
        cfg = cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in values.items()})
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)
