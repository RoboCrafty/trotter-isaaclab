# trotter_isaaclab

An installable downstream Isaac Lab task package with a standard uv `src` layout.

The registered tasks are:
- `Trotter-Velocity-Rough-v0`: rough terrain scaled for Trotter (the main task)
- `Trotter-Velocity-Flat-v0`: flat plane, for debugging

## Training in stages

`scripts/train_stages.py` first learns to walk on an easy robot, then adds one difficulty per stage (robot
variation, delay, rough ground, sensor noise, pushes). The list at the top of the script records what each stage changes.

```bash
python scripts/train_stages.py      # list the stages
python scripts/train_stages.py 1    # inside tmux; results in logs/stages/1_walk/
```

Look at `gait.png` and `verdict.txt` there before running the next stage.

To run several stages unattended, training each one on until it stops improving:

```bash
python scripts/train_chain.py 5 12 --run v3
```

## Walking like a reference

`Trotter-Reference-v0` rewards the policy for copying a walk planned by
[Placo](https://github.com/Rhoban/placo), and gives it a gait clock as an extra input. It trains from scratch, first
on an easy robot and then with the real robot's imperfections.

```bash
python scripts/train_reference.py    # inside tmux; results in logs/stages/ref_*/
```

`scripts/reference_walk.py` shows that walk in the browser with sliders for its settings, and `--save` writes the
table training reads. Export and run the policy like any other (`--stiffness 15` in MuJoCo); it was trained for
commands up to 0.2 m/s forward, 0.12 m/s sideways and 0.8 rad/s.

## Sim-to-sim check in MuJoCo

`scripts/play_mujoco.py` runs an exported policy in plain MuJoCo (also on a Mac), with the robot's own input code.
`--test` measures every command without a viewer; `--noise` and `--delay 1` make it harder. The script's
docstring has the command and the controls.

## On the real robot

Best so far: `policies/trotter_stage12_level_model_58150/` (stands level, walks, still not very stable).

```bash
# on the Raspberry Pi
python3 scripts/pi/servo_angles.py full_torque   # once: lift the servos' factory limits
python3 scripts/pi/servo_angles.py gain 16       # the gain the simulation matches (`--hip 24` to try stiffer hips)
python3 scripts/pi/pi_policy.py policies/trotter_stage12_level_model_58150/model_58150.npz
```

### What stopped it working, and what fixed it

| Problem | Fix |
|---|---|
| Servos much stiffer than simulated (gain 32 to 50): violent shaking | Gain 16 on all six. It made the largest difference |
| Some servos silently kept their old gain | `gain` reads each write back; `pi_policy.py` refuses mismatched gains |
| Right hip still had the factory limit (gave up above 25% load) | `full_torque`, which now reads each write back |
| IMU calibration bug in the Pi script | Fixed, calibration redone |
| Command delay counted in the wrong unit, 4 times what was reported | Fixed |
| The servos' own speed reading lags | Speed is computed from positions, in training and on the Pi |
| IMU readings arrive late | Stage 10 trains with IMU readings up to 30 ms old |
| Leaned forward when standing: with straight legs the weight is near the heels | Stage 12 rewards a level body, with a slightly bent pose as the hint |
| Feet slipped on tiles | Hot glue on the soles, as flat as possible |
| Standing still paid more than walking | Stage 7 pays for moving as asked |

### Still open

* The real hips move about half as far as the simulated ones. Knees and thighs match; thighs are about 20 ms later.
* The robot's weight and balance point have never been measured (the simulation assumes 1.2 kg).
* The policy reacts to a slow lean only after about 5 degrees. Less sensor noise did not change that.
* A low battery weakens the servos; charge it before judging a policy.

## Training history

One row per training step, so that a good result can be found and repeated. Add a row when a run is worth
remembering. Every run also saves its exact settings in `logs/rsl_rl/<experiment>/<run>/params/env.yaml`.

### Best policy that copes with delay: `model_25650`

Tag `best-walking-delay` is the code; `policies/trotter_rough_hist_delay_model_25650/` has the model, its settings
and the Raspberry Pi export. It follows all commands in simulation, lifts its feet 5 to 6 cm, and is steady with
commands up to 100 ms late (unsteady from 120 ms). **On the real robot it flails as soon as it starts**; the cause
is not yet known. Don't run it there. The current code plays it directly.

**Delay correction:** until this was fixed, delays were counted in policy steps (20 ms) but labelled as physics
steps (5 ms), so every delay was four times what was reported. The numbers here are the real ones.

It was trained from scratch with 4 samples of history and 0 to 80 ms command delay:

| Iterations | Code | What changed | Result |
|---|---|---|---|
| 0 to 2,000 | `d88176b` | history, delay grows to 80 ms | walks with a small shuffle |
| 2,000 to 13,850 | `366ae83` | no short-step fine, air time 2.5, speed-error penalty | keeps walking, feet barely lift |
| 13,850 to 19,650 | `d2b6bd9` | short-step fine at weight 4, feet 13 cm apart | fewer steps, still low and leaning |
| 19,650 to 25,650 | `a6ce9f5` | short-step fine 8, foot lift 1.5, flat feet -2, upright -4 | upright, clear steps |

The weights in the last row were set on the command line for that run (ramped over 2,000 iterations, the upright
weight at once). They are now the defaults in the code; `env.yaml` next to the model records them.

### Best without delay: `model_30000`

Tag `best-walking-30k` is the code; `policies/trotter_rough_posture2_model_30000/` has the model, its settings and
the Raspberry Pi export. In simulation it follows commands well (sideways is the weakest) and stands still properly.
It was trained with no command delay, and 40 ms upsets it in simulation. Its earlier checkpoint 27,000 flailed on the
real robot; the cause is not yet known.

It was built in three steps, each resumed from the one before:

| Iterations | Code | Added | Result |
|---|---|---|---|
| 0 to 20,000 | `4500c8f` | rough terrain, step rules (no sole sliding, foot lift, short-step fine) | walks, but feet cross and knees bend back |
| 20,000 to 22,000 | `6ff06cd` | self-collision, feet apart, knee and thigh limits | feet no longer cross |
| 22,000 to 30,000 | `29a2d52` | standing pose, flat feet, turning steps, faster commands, 10% standing | the best one |

On each resume the earlier ramps were marked as finished (`env.curriculum.<name>.params.modify_params.end_step=1`),
and the exploration noise in the checkpoint was raised to 0.2 or 0.25.

To play it, check out its code next to this folder and put that first on `PYTHONPATH` (the current code gives the
policy different inputs):

```bash
git worktree add ../trotter-30k best-walking-30k
PYTHONPATH=../trotter-30k/src isaaclab -p scripts/play_viser.py --task Trotter-Velocity-Rough-v0 \
    --checkpoint policies/trotter_rough_posture2_model_30000/model_30000.pt --viz viser --real-time
```

### Command delay: what did not work

| Tried | Outcome |
|---|---|
| Resume `model_30000` with 0 to 160 ms delay | kept falling |
| Resume `model_30000` with 0 to 80 ms delay | stopped walking |
| From scratch with history and delay, with the short-step fine | stopped walking when the fine came in |

What worked is the `model_25650` recipe above.

### Lessons

* Change one thing at a time, and add the next one only when the robot walks well.
* A fine on short steps makes a learning robot stop stepping, because standing still is never fined.
* Check what unit a setting really has in the simulator. Test delay with `scripts/gait_report.py --delay_test`.
* Compare velocity errors only between runs with the same command limits, and against a robot that never moves.

## Implement the Task

This project contains task scaffolding. Before running or training, replace `MISSING` configuration values and
implement functions that raise `NotImplementedError`. Define the scene and robot assets, physics and timing,
action and observation spaces, rewards, termination conditions, and reset behavior. Manager-based task terms live
in the family's `mdp` package. Define assets in the scene configuration; direct environments inherit scene creation
from the framework. If AMP is selected, implement reference-motion collection as well. Direct AMP tasks must also
update observation history and supply `self.extras["amp_obs"]` on every step.

Registrations and agent configurations are provided so you can build on the same structure as the runnable example.

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then create the project environment. The default
environment uses the Newton backend:

```bash
uv sync
```

This project's `pyproject.toml` uses editable relative paths to an Isaac Lab source checkout. Update
`[tool.uv.sources]` if either directory moves.

The project forwards every optional extra declared by the Isaac Lab package used to create it, including physics,
rendering, visualizer, RL, teleoperation, and development features. Inspect `pyproject.toml` for the complete list and
pass each required extra to `uv run`:

```bash
# Standalone OV PhysX
uv run --extra ovphysx isaaclab random_agent --task <TASK_NAME> physics=ovphysx

# Rerun visualizer
uv run --extra rerun isaaclab random_agent --task <TASK_NAME> --viz rerun
```

The `all` extra forwards Isaac Lab's `all` selection. The `ov` extra installs both the `ovphysx` and `ovrtx` runtimes;
you can also select either independently. Commit `pyproject.toml` and `uv.lock` so collaborators use the same
environment.

## Run the tasks

Replace the placeholders below with a task listed above and a selected RL library.

```bash
# List this project's environments and their available presets
uv run isaaclab list_envs --show_presets

# Exercise an environment without a trained policy
uv run isaaclab zero_agent --task <TASK_NAME> --num_envs 16
uv run isaaclab random_agent --task <TASK_NAME> --num_envs 16

# Train and play
uv run isaaclab train --rl_library <RL_LIBRARY> --task <TASK_NAME>
uv run isaaclab play --rl_library <RL_LIBRARY> --task <TASK_NAME> --checkpoint latest

# Distributed training
uv run isaaclab train_multigpu --rl_library <RL_LIBRARY> --task <TASK_NAME> --num_gpus 2

# Benchmark startup, runtime, training, or play
uv run isaaclab benchmark runtime --task <TASK_NAME> --num_envs 16 --num_steps 1000
uv run isaaclab benchmark training --rl_library <RL_LIBRARY> --task <TASK_NAME> --max_iterations 10
```

Use `physics=<PRESET>` to select one of the presets shown by `isaaclab list_envs`.

## Project structure

Task families live in `src/trotter_isaaclab/tasks`. Within a manager-based family, task-wide MDP terms live in `mdp`, while
robot-specific scenes, registrations, and agent configurations live in `config/trotter`. Add another robot by
creating a sibling of `config/trotter`; add another task by creating a sibling task-family directory.

## Updating the robot from Onshape

Training loads `trotter_description/isaac/robot/robot.usda`; MuJoCo tools read `trotter_description/robot.xml`.

```bash
uvx onshape-to-robot trotter_description    # needs the Onshape API keys in the environment
# on a machine with Isaac Lab, from the repository root:
rm -rf trotter_description/isaac/robot      # or the converter writes robot_1/ next to it
python <IsaacLab>/scripts/tools/convert_mjcf.py trotter_description/robot.xml trotter_description/isaac/robot.usda
```

Then check the joint limits in `robot.xml` (they come from the Onshape mates), and, if the feet or legs changed,
`FOOT_SOLE_POINTS` and the spawn height in `assets/trotter.py`.

## Project assets

Keep project-owned USD files and related data under `src/trotter_isaaclab/assets/data`. The asset module exposes a
stable path that works from an editable checkout and an installed wheel:

```python
from trotter_isaaclab.assets import TROTTER_ISAACLAB_ASSETS_DIR

robot_usd_path = TROTTER_ISAACLAB_ASSETS_DIR / "robots" / "my_robot.usd"
```

Keep asset configuration in the `trotter_isaaclab.assets` package and pass `str(robot_usd_path)` to configuration fields that
expect a string. USD files are configured for Git LFS by the project's `.gitattributes`; install Git LFS before adding
large binary assets.

## Development

Run the registration test and code-quality checks through the project environment:

```bash
uv run pytest
uv run pre-commit run --all-files
```

The test helpers under `source/isaaclab_tasks/test` in the Isaac Lab repository are not part of the installed
`isaaclab_tasks` package. Keep test fixtures in this project and use public Isaac Lab APIs. If you copy
`env_test_utils.py`, it becomes vendored code whose upstream changes you must track.

To configure VS Code or Cursor, run the `setup_python_env` task or invoke its command directly:

```bash
uv run isaaclab --editor
```

The setup command selects the active interpreter and writes a git-ignored `pyrightconfig.json`. The resulting
configuration inherits the project's checked-in Pyright settings and adds the Isaac Sim extensions, project `src` root,
and any Isaac Lab packages discovered in the active Python environment. This supports both Pylance in VS Code and
basedpyright in Cursor.

In VS Code, use Pylance and select the interpreter that ran the setup command. In Cursor, install the
[basedpyright extension](https://marketplace.visualstudio.com/items?itemName=detachhead.basedpyright) instead of
Pylance, select the same interpreter, and reload the window. Both language servers read `pyrightconfig.json`.

For an Isaac Sim binaries installation that is not available in the project environment, provide its path explicitly:

```bash
# Linux
uv run isaaclab --editor --isaac_path <isaac-sim-path>

# Windows
uv run isaaclab --editor --isaac_path <isaac-sim-path>
```

## Troubleshooting

If Pylance or basedpyright cannot resolve modules, confirm that the selected interpreter matches the one used to run the
setup command, then reload the editor window. To add a missing extension or reduce indexing memory, edit the `extraPaths`
array in the root `pyrightconfig.json`; remove simulator extension directories that the project does not use.
