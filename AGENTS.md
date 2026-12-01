# AGENTS.md — handoff for AI coding assistants

Read this first, then the docs it points to. Last updated 2026-12-01 (pre-departure work: easy hole,
stiffness script, `on_step`, troubleshooting, mock baseline).

## Working with this user

- Talk to the user in **Chinese**; technical terms may stay in English. Be direct: say what you
  really think, point out mistakes with the correct cause, don't flatter.
- The user is an MSc Robotics student building this as an **interview portfolio** project. They
  must be able to explain every design choice. When you write core logic (kinematics, primitives,
  policies, safety), put the *why* in docstrings (derivation, trade-offs, what differs from ME5418).
- Every number you quote must come from the code, `docs/feasibility_results.json` or test output.
  **Never present mock/simulation results as real-robot results** — there are no hardware results yet.
- Ask before anything outward-facing or hard to undo (purchases, making the repo public, deleting
  data, force-pushing). The repo is **private**; `HANDOFF_peg_in_hole_sim2real.md` contains personal
  details — redact before it ever becomes public.
- Run `python -m pytest` before every commit (all must pass, ~2.5 min). Commit messages: imperative
  summary line + bullet body. Push to `origin main` (see Git below).
- Wrap heavy or long commands in the memory watchdog `tools/memcap.sh` (default cap 6 GB, e.g.
  `tools/memcap.sh python print/src/make_parts.py`). A runaway CadQuery boolean once took all 30 GB
  and froze the desktop.

## What the project is

Sim-to-real follow-up of the ME5418 course project "History-Conditioned Robotic Assembly Recovery"
(Panda + robosuite + Double DQN choosing CONTINUE / HOLD / WITHDRAW / REALIGN). Here: an **SO-101
follower arm** (6 × Feetech STS3215 C001, position control, 5 V) inserts a Ø20 mm printed peg into
printed hole blocks (Ø24 / 22 / 21 / 20.5) mounted on a base with **4 × 1 kg load cells**
(HX711 + ESP32-S3) that give Fz and centre of pressure (CoP). The policy only picks the 4 discrete
actions; motion, sensing and safety are engineered code shared by sim and real.

Status: P0 (printed parts), P1 (feasibility), real-rig software A–G, primitives, scripted
baseline, analytic IK, code-review fixes, bring-up helpers (easy hole block, contact-stiffness
script, `run_trial` `on_step` hook for ROS, troubleshooting guide) — **done, tested on mocks only**.
Mock baseline before departure: `docs/baseline_mock.md`. Not done: final load-cell dimensions in
`print/` (user to supply), P2 training environment physics (`sim/env_insert.py` is an interface +
plan), RL training with the new observation, ROS 2 shell, everything on hardware (arrives mid/late
December 2026).

## Repository map

| Path | Content |
|---|---|
| `HANDOFF_peg_in_hole_sim2real.md` | Original plan + verification notes (§7) |
| `SOFTWARE_PREP.md` | Software plan, hardware bring-up steps 0–10 (§3), **decisions (§5)**, progress (§6) |
| `REVIEW_FIXES.md` | Code review of `ea4420f` + how each item was handled |
| `OPERATIONS.md` | Operator checklist: ordering, laptop/accounts, bring-up, running trials, code hygiene |
| `TROUBLESHOOTING.md` | Bring-up troubleshooting (servo IDs, calibration, HX711 noise, power, serial ports), symptom → check → fix, Chinese |
| `docs/feasibility.md` | P1: why the 80 mm riser, reach map, torques, backlash |
| `docs/baseline_mock.md` | Scripted baseline on the mock per hole block / hole error, recorded 2026-12-01 |
| `print/` | CadQuery sources (`src/make_parts.py`), STL/STEP, print list, A3 drilling template |
| `firmware/loadcell_esp32/` | ESP32-S3 firmware (PlatformIO, Arduino): 4 × HX711, framed protocol, NVS calibration |
| `real/` | `loadcell_protocol.py`, `forcesense.py` (+ `MockLoadCellDevice`), `arm.py` (LeRobot + `MujocoBackend` mock, parking), `mock_world.py` (contact mock), `run_trial.py` (experiment harness, `abort_reason`, `on_step`), `measure_stiffness.py` (contact stiffness → config), `check_arm_registers.py` (load sign, temperature, supply voltage) |
| `common/` | `config.py` (all parameters), `kinematics.py` (numeric + analytic IK), `observations.py`, `primitives.py`, `policies.py` |
| `sim/` | `feasibility/so101_feasibility.py` (P1), `env_insert.py` (P2 skeleton), `view_setup.py` (3-D viewer) |
| `setup/` | `README.md` (envs, udev, LeRobot setup), `99-sim2real.rules` |
| `config/` | `default.json` (hole in use, hole offset), `joint_map.json` (to fill on hardware) |
| `tests/` | 51 tests, no hardware needed |
| `tools/memcap.sh` | Memory watchdog (systemd user scope with MemoryMax) |
| `third_party/SO-ARM100` | Official repo as submodule @ `141aea7` (sparse checkout locally) |

Outside the repo: `../interview/` (interview Q&A PDF + Typst source), `../final_submission/` (ME5418).

## Environments and commands

- Conda env **`sim2real`** (Python 3.12): mujoco 4.0.1, cadquery 2.8, numpy, scipy, matplotlib,
  gymnasium, pyserial, pytest, platformio. Activate with `conda activate sim2real`.
- Real robot needs a separate env **`lerobot`** (Python ≥ 3.12, `requirements-real.txt`,
  LeRobot pinned **0.7.0**) — not created yet; see `setup/README.md`.

```bash
python -m pytest                                   # all tests (~100 s)
MUJOCO_GL=egl python real/run_trial.py --backend mock --policy scripted --trials 3 --hole-error-mm=1.5,-1
MUJOCO_GL=egl python real/run_trial.py --backend mock --hole D24-easy --hole-error-mm=5,-3   # bring-up block
MUJOCO_GL=egl python real/measure_stiffness.py --backend mock     # self-test; --backend real writes config
cd firmware/loadcell_esp32 && pio run              # build; `pio run -t upload` to flash (board's "USB" port)
python print/src/make_parts.py                     # regenerate printed parts (+ clearance check)
python print/src/make_baseboard_template.py        # A3 drilling template
MUJOCO_GL=egl python sim/feasibility/so101_feasibility.py --scan --riser 80
python sim/view_setup.py                           # MuJoCo viewer window (space = pause)
```

Pitfalls: import **matplotlib before cadquery** (OCP ships an old libexpat); headless MuJoCo needs
`MUJOCO_GL=egl`; the viewer uses `PYGLFW_LIBRARY_VARIANT=x11` (set in the script) on Wayland.
In CadQuery, `faces(">Z").edges("%CIRCLE")` on a filleted block also picks the fillet arcs — select
edges by radius (see `make_hole_block`); a chamfer bigger than a fillet radius makes a degenerate
solid and the next boolean eats all RAM. `make_parts.py` rewrites every STEP; revert the ones whose
diff is only the header timestamp.
The firmware streams binary frames — don't use a serial monitor; use `ForceSensor.info()`.

## Frames and units

- **Task frame**: origin at the centre of the hole mouth, axes parallel to the robot base frame,
  z up, mm. Depth = −z of the peg tip. Hole in base frame = `hole_xy_mm` (180, 0) + `hole_offset_mm`.
- **Robot base frame** = MuJoCo `so101_new_calib.xml` base. The base underside is 2.4 mm below its
  origin; "riser 80 mm" = base underside 80 mm above the rig's surface.
- **Rig frame** (CoP, load points): origin on the hole axis at the top of the upper plate; load
  points in `print/sensor_layout.json` (mm).
- Joint angles are **sim-frame degrees** above the backend; `q_sim = sign · q_lerobot + offset`
  (`config/joint_map.json`, identity until measured in bring-up step 4).

## Decisions — do not change silently

- Robot on a printed **80 mm riser**, rig centre at **(180, 0) mm**, top-down grasp (peg coaxial with
  wrist_roll, 9.1 mm offset). Reason: wrist_flex ±95° caps a vertical tool's tip at ~34 mm.
- Control: observation frames **20 Hz**, decisions **4 Hz**; CONTINUE −1 mm from the *commanded*
  tip; WITHDRAW +2 mm from max(commanded, measured); HOLD latches the *measured* tip.
- **REALIGN** = 1 mm step opposite to the *direction* of `cop_static_mm` (CoP averaged over frames
  with lateral tip speed < 0.5 mm/s and contact); spiral search when none; infeasible (= HOLD) once the
  tip is below −1.5 mm (in the bore). Reason: load cells sit ~44 mm below the mouth, so lateral forces
  bias CoP by h·F_h/Fz (chamfer: ~h outward; sliding friction can flip the sign).
- Scripted baseline presses once (CONTINUE) between REALIGNs; **not HOLD** (HOLD relaxes the force,
  so there is no CoP to read).
- HX711 at **80 Hz** (RATE pin high). Single-cell calibration (`CAL`) **before** fitting the upper plate.
- Analytic IK: wrist_roll is an input; wrist_flex = 90° − lift − elbow.
- Hole blocks live in `common.config.HOLE_BLOCKS` (bore Ø, mouth chamfer); `--hole` sets **both** in
  the config. The chamfer is control-relevant (in-bore test `z < -chamfer` in `Primitives` and
  `ScriptedPolicy`). `tests/test_hole_blocks.py` measures both on the STLs. **`D24-easy`** (D24 bore,
  6 mm chamfer, captures up to 8 mm off-axis) is the first block on hardware.
- Mock contact stiffness = `contact_stiffness_n_per_mm` (2.0 = guess) until
  `real/measure_stiffness.py --backend real` writes the measured value (+ details in `extra`).
- `run_trial(on_step=cb)`: `cb(q_deg, sample, StepInfo)` once per tick; `True` → `"cancelled"` through
  the normal exit; exception → `"abort_callback: ..."`; `None` → behaviour unchanged. Safety checks
  stay in `run_trial` (`abort_reason`, shared with the stiffness script), never in the ROS layer.

## Safety invariants — keep them, with tests

- Per-cycle check order: **stale force data (> 0.1 s) → Fz > 6 N → servo load > 60 % → temperature
  > 60 °C** → success → timeout. Missing force data must never be read as 0 N.
- **Never cut torque before parking**: every exit (normal, error, Ctrl-C) = hold → lift vertically out
  of the hole → 15 °/s to `park_q_deg` (90, 60, 35, −80, 0) on the −y side → torque off. If parking
  fails, keep torque until the operator confirms. LeRobot `disable_torque_on_disconnect=False`.
- Joint limits with 3° margin, ≤ 2° per command, ≤ 30 °/s; `move_to` done when settled within 1°.

## To verify on hardware (open items)

Park pose and its clearance; `Present_Load` sign (`real/check_arm_registers.py`; `decode_load`
handles both cases); `Present_Load`/`Present_Temperature` register names in LeRobot 0.7.0; joint map
signs/offsets; CoP sign and force lever h (bring-up step 6); servo-board USB VID/PID for udev; control
cycle time on the real bus; repeatability/backlash (step 5) → which hole to start with. The load-cell
dimensions in `print/src/make_parts.py` are placeholders until the user buys the cells.

## Next work (in order)

1. Before ordering (2026-12-05): load-cell drawing (user supplies link/drawing) → `make_parts.py
   --set ...` → re-export STLs (clearance check must print OK) → `python -m pytest`.
   Open design issue (needs the user's decision, it changes a §5 rule): the fixed 1 mm REALIGN step
   limit-cycles across tight holes (mock D20.5: 3/5, the peg jumps 0.72 ↔ 0.28 mm around a 0.25 mm
   capture window; `docs/baseline_mock.md`). Candidate: halve the step when the CoP direction flips.
2. P2: contact physics in `sim/env_insert.py` following its docstring plan (sensor site in the
   load-cell plane, actuator limit ±1.35 N·m, ±0.5° backlash, per-cell 80 Hz sampling,
   domain randomisation), then SB3 Double DQN with demonstrations from `ScriptedPolicy`.
3. Hardware bring-up per `SOFTWARE_PREP.md` §3 (step 8 now starts with `measure_stiffness.py` and
   `--hole D24-easy`); record measured values back into config. ROS 2 shell (`rig_node`) around
   `build_rig` + `run_trial(on_step=...)`, per the user's ROS notes §8.5.
4. ≥ 30 trials each for scripted and RL (D24 → D22 → D21), failure taxonomy, sim-vs-real report.

## Git

Repo `hmabcd/so101-peg-in-hole-sim2real` (private), branch `main`. Pushing uses a repo-only deploy
key `~/.ssh/so101_sim2real_deploy`, already wired via `git config core.sshCommand`. Author
`Haoming Yan <haoming859@gmail.com>` (repo-local config). `runs/`, `.pio/`, caches are git-ignored.
