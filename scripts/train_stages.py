"""Train in stages: learn to walk, then add one difficulty at a time.

    python scripts/train_stages.py        # list the stages
    python scripts/train_stages.py 1      # learn to walk (on the server, inside tmux)
    python scripts/train_stages.py 2      # stage 2, continuing from stage 1's last model
    python scripts/train_stages.py 1 --more    # stage 1 again, continuing from where it stopped

Stage 1 is the task as it is in env_cfg.py. Every later stage keeps what the earlier ones added, so STAGES is the
whole record of what changed when. Results go to logs/stages/<stage>/: the training log, the gait table, the
posture drawing, the shaky-sensor test (after stage 1) and the verdict; rough-ground stages also get the gait
table on rough ground. Nothing starts the next stage by itself: look at gait.png first.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

FLAT, ROUGH = "Trotter-Velocity-Flat-v0", "Trotter-Velocity-Rough-v0"
ROUGH_FROM = 5  # the first stage on rough ground (gentle bumps, 1 to 4 cm steps); it stays for the later ones


def both(key: str, amount: float) -> dict:
    """Uniform noise of this size either way."""
    return {f"{key}.noise.n_min": -amount, f"{key}.noise.n_max": amount}


def variation(mass, com_x, com_y, com_z, link, servo, offset) -> dict:
    """How much the robots differ: mass factor, balance points [m], servo factor, joint zero error [rad]."""
    e = "env.events"
    return {
        f"{e}.add_base_mass.params.mass_distribution_params": mass,
        f"{e}.base_com.params.com_range.x": com_x,
        f"{e}.base_com.params.com_range.y": [-com_y, com_y],
        f"{e}.base_com.params.com_range.z": [-com_z, com_z],
        **{f"{e}.link_com.params.com_range.{axis}": [-link, link] for axis in "xyz"},
        f"{e}.servo_gains.params.stiffness_distribution_params": servo,
        f"{e}.servo_gains.params.damping_distribution_params": servo,
        f"{e}.joint_friction.params.friction_distribution_params": servo,
        f"{e}.joint_friction.params.armature_distribution_params": servo,
        "env.actions.joint_pos.max_joint_offset": offset,
    }


def noise(gyro, accel, joint_pos, joint_vel, gyro_gain) -> dict:
    """Sensor noise [rad/s, m/s^2, rad, rad/s] and the range of the gyro's gain."""
    obs = "env.observations.policy"
    return {
        **both(f"{obs}.imu_ang_vel", gyro),
        **both(f"{obs}.imu_lin_acc", accel),
        **both(f"{obs}.joint_pos", joint_pos),
        **both(f"{obs}.joint_vel", joint_vel),
        f"{obs}.imu_ang_vel.params.gain_range": gyro_gain,
    }


PUSHES = {
    "env.events.push_robot.interval_range_s": [5.0, 10.0],
    **{f"env.events.push_robot.params.velocity_range.{a}": [-0.25, 0.25] for a in ("x", "y")},
    **{f"env.events.push_robot.params.velocity_range.{a}": [-0.4, 0.4] for a in ("roll", "pitch")},
    "env.events.push_robot.params.velocity_range.yaw": [-0.5, 0.5],
    **{f"env.events.reset_base.params.pose_range.{a}": [-0.1, 0.1] for a in ("roll", "pitch")},
}

LOW_NOISE = noise(0.1, 0.5, 0.01, 0.25, [0.7, 1.7])

# name, iterations, what it adds
STAGES = [
    ("1_walk", 5000, "Learn to walk: flat ground, identical robots, no delay, hardly any noise, no pushes", {}),
    (
        "2_little_variation",
        1500,
        "Masses 5%, body balance point 1 cm, servos 10%",
        variation([0.95, 1.05], [-0.01, 0.01], 0.01, 0.005, 0.0, [0.9, 1.1], 0.0),
    ),
    (
        "3_full_variation",
        1500,
        "Masses 20%, weight up to 4.5 cm back, leg parts 1 cm, servos 30%, joint zeros 3 deg",
        variation([0.8, 1.2], [-0.045, 0.015], 0.015, 0.015, 0.01, [0.7, 1.3], 0.0524),
    ),
    ("4_delay", 1500, "Commands 0 to 20 ms late", {"env.actions.joint_pos.max_delay": 1}),
    ("5_rough_ground", 3000, "Rough ground: bumps, slopes and steps of 1 to 4 cm (see ROUGH_FROM)", {}),
    ("6_some_noise", 1500, "Noisier sensors: half way", noise(0.25, 1.0, 0.015, 0.25, [0.85, 1.35])),
    (
        "7_single_commands",
        1500,
        "Half the commands are only forward, sideways or turning; moving as asked is paid for directly",
        {
            "env.commands.base_velocity.rel_single_envs": 0.5,
            "env.rewards.progress_lin.weight": 1.0,
            "env.rewards.progress_ang.weight": 1.0,
        },
    ),
    ("8_full_noise", 1500, "Noisier sensors: full", noise(0.5, 2.0, 0.02, 0.5, [0.7, 1.7])),
    ("9_pushes", 1500, "Stronger pushes, also twisting, and tilted starts", PUSHES),
    (
        "10_sensor_delay",
        2000,
        "IMU readings 0 to 30 ms old, joint readings 0 to 10 ms",
        {
            "env.observations.policy.imu_ang_vel.params.max_delay": 1.5,
            "env.observations.policy.imu_lin_acc.params.max_delay": 1.5,
            "env.observations.policy.joint_pos.params.max_delay": 0.5,
            "env.observations.policy.joint_vel.params.max_delay": 0.5,
        },
    ),
    (
        "11_posture_steps",
        3000,
        "Stand straighter, lift the feet, step slower; no points for going too fast; harder pushes",
        {
            "env.rewards.flat_orientation_l2.weight": -4.0,
            "env.rewards.feet_air_time.weight": 2.5,
            "env.curriculum.feet_clearance_ramp.params.modify_params.final_value": 1.5,
            # pushes are along the world's axes and robots face any way, so "sideways" cannot be set on its own
            "env.events.push_robot.interval_range_s": [4.0, 8.0],
            **{f"env.events.push_robot.params.velocity_range.{a}": [-0.4, 0.4] for a in ("x", "y")},
            **{f"env.events.push_robot.params.velocity_range.{a}": [-0.6, 0.6] for a in ("roll", "pitch")},
        },
    ),
    (
        "12_level_stand",
        2000,
        "Stand level: only the rewards for standing still change",
        {
            "env.commands.base_velocity.rel_standing_envs": 0.2,
            "env.rewards.stand_tilted.weight": -4.0,
            "env.rewards.stand_level.weight": 1.0,
            # the hint: thigh and knee bent 6 deg keeps the body level with the weight over the middle of the feet.
            # With all joints at 0 it stands only 0.9 cm from tipping back, and the policy leans forward instead.
            "env.rewards.stand_posture.params.leg_angle": -0.105,
            "env.curriculum.stand_posture_ramp.params.modify_params.final_value": -1.0,
        },
    ),
    (
        "13_tilt",
        3000,
        "A tilt reading in place of the raw accelerometer, which footsteps shake by 20 deg and more",
        {"env.observations.policy.imu_lin_acc.params.tilt": True, **both("env.observations.policy.imu_lin_acc", 0.3)},
    ),
    (
        "14_short_steps",
        5000,
        "Against falling sideways: no higher than 3 cm, shorter and quicker steps, harder pushes",
        {
            "env.rewards.feet_clearance.params.fall_off": True,
            "env.rewards.feet_air_time.weight": 1.0,
            "env.curriculum.step_time_ramp.params.modify_params.final_value": 0.2,
            "env.rewards.feet_short_steps.params.threshold": 0.2,
            "env.events.push_robot.interval_range_s": [4.0, 8.0],
            **{f"env.events.push_robot.params.velocity_range.{a}": [-0.35, 0.35] for a in ("x", "y")},
            "env.events.push_robot.params.velocity_range.roll": [-0.6, 0.6],
        },
    ),
]

TERRAINS = "env.scene.terrain.terrain_generator.sub_terrains"

# Other runs from scratch (--run), whose stages are named <stage>_<run>: what each changes, after what the stage
# itself sets.
RUNS = {
    # from the real robot's logs: less sensor noise, longer command delay, hips down to under half strength
    "v2": {
        "3_full_variation": {"env.events.hip_gains.params.stiffness_distribution_params": [0.45, 1.1]},
        "4_delay": {"env.actions.joint_pos.max_delay": 2},
        "6_some_noise": noise(0.07, 0.35, 0.01, 0.15, [0.85, 1.35]),
        "8_full_noise": LOW_NOISE,
    },
    # stiffer servos: about what a servo gain of 50 gives, going by 16 matching 5 N.m/rad (not yet measured)
    "v3": {
        "1_walk": {f"env.scene.robot.actuators.{a}.stiffness": 15.0 for a in ("hip_thigh", "knee")},
        "3_full_variation": {"env.events.hip_gains.params.stiffness_distribution_params": [0.5, 1.1]},
        "5_rough_ground": {
            # no stairs, and nothing higher than 1 cm (slopes stay)
            **{f"{TERRAINS}.{name}.proportion": 0.0 for name in ("pyramid_stairs", "pyramid_stairs_inv")},
            f"{TERRAINS}.random_rough.noise_range": [0.003, 0.01],
            f"{TERRAINS}.boxes.grid_height_range": [0.0025, 0.005],  # neighbours differ by up to twice this
            # practise setting off and stopping: it fell starting to walk after standing
            "env.commands.base_velocity.resampling_time_range": [5.0, 5.0],
            "env.commands.base_velocity.rel_standing_envs": 0.2,
        },
        "11_posture_steps": {k: v for k, v in PUSHES.items() if "push_robot" in k},  # stage 9's gentle pushes
    },
    # a test from the robot's policy (--start), one change: on the floor the real hips move half as far as simulated
    "hips": {"12_level_stand": {"env.events.hip_gains.params.stiffness_distribution_params": [0.5, 1.1]}},
}

# from the robot's sine test (--start): under body weight the hips give way like 5 to 12 N.m/rad, not 15.
# "softhips_effort" also pays for leaning on them, so that it looks for another way to balance.
_SOFT_HIPS = {"env.events.hip_gains.params.stiffness_distribution_params": [0.33, 0.8]}
RUNS["softhips"] = {**RUNS["v3"], "12_level_stand": _SOFT_HIPS}
RUNS["softhips_effort"] = {**RUNS["v3"], "12_level_stand": {**_SOFT_HIPS, "env.rewards.hip_torques.weight": -0.1}}
# as softhips, with the weight where the robot's is (it barely falls backwards at all joints 0: about 1.75 cm behind
# the model's, which is 3.4 cm of the base) and no pull towards a standing pose: the policy chooses its own.
RUNS["realbody"] = {
    **RUNS["v3"],
    "12_level_stand": {
        **_SOFT_HIPS,
        "env.events.base_com.params.com_range.x": [-0.054, -0.014],
        "env.rewards.stand_posture.weight": 0.0,
        "env.curriculum.stand_posture_ramp.params.modify_params.final_value": 0.0,
    },
}

# overnight runs from 56999 on the re-exported robot. What made it fall like the real one in MuJoCo: a slippery floor,
# commands 40 to 60 ms late, soft hips and a balance that is off. Also: harder pushes, following and staying up pay
# more, the policy picks its own stance. "night_back" has the weight 1.75 cm back; "night_tilt" reads tilt.
_NIGHT = {
    **_SOFT_HIPS,
    "env.events.physics_material.params.static_friction_range": [0.3, 1.2],
    "env.events.physics_material.params.dynamic_friction_range": [0.3, 1.1],
    "env.actions.joint_pos.max_delay": 2,
    "env.events.add_base_mass.params.mass_distribution_params": [0.9, 1.1],
    "env.events.base_com.params.com_range.x": [-0.025, 0.025],  # about 1.2 cm for the whole robot
    "env.events.push_robot.interval_range_s": [4.0, 8.0],
    **{f"env.events.push_robot.params.velocity_range.{a}": [-0.4, 0.4] for a in ("x", "y")},
    **{f"env.events.push_robot.params.velocity_range.{a}": [-0.6, 0.6] for a in ("roll", "pitch")},
    "env.rewards.progress_lin.weight": 2.0,
    "env.rewards.progress_ang.weight": 1.5,
    "env.rewards.termination_penalty.weight": -60.0,
    "env.rewards.stand_posture.weight": 0.0,
    "env.curriculum.stand_posture_ramp.params.modify_params.final_value": 0.0,
}
RUNS["night"] = {**RUNS["v3"], "12_level_stand": _NIGHT}
RUNS["night_back"] = {
    **RUNS["v3"],
    "12_level_stand": {**_NIGHT, "env.events.base_com.params.com_range.x": [-0.055, -0.015]},
}
RUNS["night_tilt"] = {
    **RUNS["v3"],
    "12_level_stand": {
        **_NIGHT,
        "env.observations.policy.imu_lin_acc.params.tilt": True,
        **both("env.observations.policy.imu_lin_acc", 0.3),
    },
}

# from night_tilt's model (--start): it stood with one leg forward and one back
RUNS["even"] = {
    **RUNS["v3"],
    "12_level_stand": {**RUNS["night_tilt"]["12_level_stand"], "env.rewards.stand_uneven.weight": -2.0},
}

# stage 1 phases the walking rules in; a later stage starts with a walking robot, so they are all on from the start
RAMPS = [
    "feet_slide",
    "feet_clearance",
    "step_time",
    "short_steps",
    "feet_spacing",
    "thigh_bend",
    "knee_bend",
    "stand_posture",
    "flat_feet",
]
RAMPS = [f"{name}_ramp" for name in RAMPS]
RAMPS += [f"{axis}_{i}" for axis in ("lin_vel_x", "lin_vel_y", "ang_vel_z") for i in (0, 1)]


def last_model(stage: str) -> Path:
    runs = sorted(Path("logs/rsl_rl").glob(f"*/*_{stage}"), key=lambda p: p.name)  # names start with the time
    models = sorted(runs[-1].glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1])) if runs else []
    if not models:
        sys.exit(f"No model of stage {stage} yet: run it first.")
    return models[-1]


def run(command: list[str], log: Path) -> str:
    """Run a command, showing its output and keeping it in ``log``."""
    lines = []
    with (
        open(log, "w") as file,
        subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
        ) as process,
    ):
        for line in process.stdout:
            sys.stdout.write(line)
            file.write(line)
            lines.append(line)
    return "".join(lines)


def verdict(gait: str) -> str:
    """Pass criteria: every command at least half followed with feet lifted 4 cm, and still when told to stand."""
    number = r"([+-]?[\d.]+)"  # asked, got, steps/s, swing, lift
    rows = re.findall(rf"^(stand|forward|back|left|right|turn left|turn right) +{r' +'.join([number] * 5)}", gait, re.M)
    if len(rows) != 7:
        return "NO VERDICT: the gait table is missing"
    problems = []
    for name, asked, got, steps, _, lift in rows:
        if name == "stand":
            if float(steps) >= 0.5:
                problems.append(f"keeps stepping when told to stand ({steps} steps/s)")
            continue
        if float(got) / float(asked) < 0.5:
            problems.append(f"{name}: {got} of {asked}")
        if int(lift) < 40:
            problems.append(f"{name}: lifts only {lift} mm")
    return "PASS" if not problems else "FAIL\n" + "\n".join(problems)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", type=int, nargs="?", help="number of the stage to run; none lists them")
    ap.add_argument("--more", action="store_true", help="continue this stage from where it stopped")
    ap.add_argument("--start", type=Path, help="continue from this model, not the previous stage's last one")
    ap.add_argument("--iterations", type=int, help="instead of the stage's own (for a quick try)")
    ap.add_argument("--num_envs", type=int, default=4096)
    ap.add_argument("--run", choices=RUNS, help="another run from scratch: see RUNS")
    a = ap.parse_args()
    if a.stage is None:
        for i, (name, iterations, what, _) in enumerate(STAGES, 1):
            print(f"{i}  {name:20s} {iterations:5d} iterations  {what}")
        return

    name, iterations, what, _ = STAGES[a.stage - 1]
    suffix = f"_{a.run}" if a.run else ""
    name += suffix
    previous = a.start
    if a.more:
        previous = last_model(name)
    elif a.stage > 1 and not a.start:
        previous = last_model(STAGES[a.stage - 2][0] + suffix)
    out = Path("logs/stages", f"{name}_after_{previous.stem}" if a.more else name)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Stage {a.stage} ({name}): {what}")

    settings = {}
    for stage in STAGES[: a.stage]:
        settings.update(stage[3])
        if a.run:
            settings.update(RUNS[a.run].get(stage[0], {}))
    overrides = [f"{key}={json.dumps(value, separators=(',', ':'))}" for key, value in settings.items()]

    train = [
        "isaaclab",
        "train",
        "--rl_library",
        "rsl_rl",
        "--task",
        ROUGH if a.stage >= ROUGH_FROM else FLAT,
        "--num_envs",
        str(a.num_envs),
        "--max_iterations",
        str(a.iterations or iterations),
        "--run_name",
        name,
        "--viz",
        "viser",
    ]
    if previous:
        import torch

        state = torch.load(previous, map_location="cpu", weights_only=False)
        # some exploration again: by the end of a stage the policy hardly tries anything new
        state["actor_state_dict"]["distribution.std_param"].clamp_(min=0.2)
        torch.save(state, out / "start.pt")
        print("Continuing from", previous)
        train += ["--checkpoint", str((out / "start.pt").resolve())]
        train += [
            f"env.curriculum.{ramp}.params.modify_params.{key}={value}"
            for ramp in RAMPS
            for key, value in (("start_step", 0), ("end_step", 1))
        ]
    run(train + overrides, out / "train.log")

    model = last_model(name)
    check = ["isaaclab", "-p", "scripts/gait_report.py", "--checkpoint", str(model.resolve())]
    overrides = [o for o in overrides if not o.startswith("env.events.push_robot")]  # the check has no pushes
    flat = check + ["--task", FLAT]  # the gait is judged on flat ground, so that all stages compare
    flat_overrides = [o for o in overrides if not o.startswith(TERRAINS)]  # which has no terrain to set
    gait = run(flat + ["--output", str((out / "gait.png").resolve())] + flat_overrides, out / "gait.txt")
    if a.stage > 1:
        run(flat + ["--shake_test"] + flat_overrides, out / "shake.txt")
    if a.stage >= ROUGH_FROM:
        rough = check + ["--task", ROUGH, "--output", str((out / "gait_rough.png").resolve())]
        run(rough + overrides, out / "gait_rough.txt")
    result = verdict(gait)
    (out / "verdict.txt").write_text(f"{model}\n{result}\n")
    print(f"\nStage {a.stage} ({name}) done: {model}\n{result}\nLook at {out / 'gait.png'} before the next stage.")


if __name__ == "__main__":
    main()
