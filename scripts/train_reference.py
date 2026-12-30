"""Train Trotter-Reference-v0: learn the reference walk on an easy robot, then add the imperfections in two steps.

    python scripts/train_reference.py              # the three stages, each continuing from the one before
    python scripts/train_reference.py --stage 2    # from this stage on

With all the imperfections from the start it does not learn to walk. Results go to logs/stages/<stage>/.
"""

import argparse
import json
import math
from pathlib import Path

from train_stages import last_model, run

# name, iterations, share of the task's imperfections
STAGES = [("ref_1_walk", 1500, 0.0), ("ref_2_half", 1000, 0.5), ("ref_3_full", 2500, 1.0)]
# the task's ramps; a later stage starts with a walking robot, so they are done from the start
RAMPS = ["feet_slide", "stand_posture", "feet_spacing", "thigh_bend", "knee_bend", "action_rate"]


def settings(share: float) -> dict:
    """The imperfections of reference_env_cfg.py scaled to ``share``; with none, the ground is flat too."""

    def both(amount):
        return [-amount * share, amount * share]

    def factor(low, high):
        return [1.0 + share * (low - 1.0), 1.0 + share * (high - 1.0)]

    e, action, obs = "env.events", "env.actions.joint_pos", "env.observations.policy"
    push = f"{e}.push_robot.params.velocity_range"
    result = {
        f"{e}.add_base_mass.params.mass_distribution_params": factor(0.8, 1.2),
        f"{e}.base_com.params.com_range.x": [-0.045 * share, 0.015 * share],
        f"{e}.base_com.params.com_range.y": both(0.015),
        f"{e}.base_com.params.com_range.z": both(0.015),
        **{f"{e}.link_com.params.com_range.{axis}": both(0.01) for axis in "xyz"},
        f"{e}.servo_gains.params.stiffness_distribution_params": factor(0.7, 1.3),
        f"{e}.servo_gains.params.damping_distribution_params": factor(0.7, 1.3),
        f"{e}.hip_gains.params.stiffness_distribution_params": factor(0.5, 1.1),
        f"{e}.joint_friction.params.friction_distribution_params": factor(0.5, 2.5),
        f"{e}.joint_friction.params.armature_distribution_params": factor(0.7, 1.3),
        **{f"{e}.reset_base.params.pose_range.{a}": both(0.1) for a in ("roll", "pitch")},
        **{f"{push}.{a}": both(0.3) for a in ("x", "y")},
        **{f"{push}.{a}": both(0.4) for a in ("roll", "pitch", "yaw")},
        f"{action}.max_delay": round(2 * share),
        f"{action}.max_joint_offset": math.radians(3.0) * share,
        f"{action}.max_joint_play": math.radians(1.5) * share,
        f"{obs}.imu_ang_vel.params.max_delay": 1.5 * share,
        f"{obs}.imu_lin_acc.params.max_delay": 1.5 * share,
        f"{obs}.joint_pos.params.max_delay": 0.5 * share,
        f"{obs}.joint_vel.params.max_delay": 0.5 * share,
        f"{obs}.imu_ang_vel.params.gain_range": factor(0.7, 1.7),
    }
    if not share:
        result |= {
            "env.scene.terrain.terrain_type": "plane",
            "env.scene.terrain.terrain_generator": None,
            "env.curriculum.terrain_levels": None,
        }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1, choices=range(1, len(STAGES) + 1), help="start at this stage")
    ap.add_argument("--num_envs", type=int, default=4096)
    a = ap.parse_args()

    for number, (name, iterations, share) in enumerate(STAGES[a.stage - 1 :], a.stage):
        out = Path("logs/stages", name)
        out.mkdir(parents=True, exist_ok=True)
        train = ["isaaclab", "train", "--rl_library", "rsl_rl", "--task", "Trotter-Reference-v0"]
        train += ["--num_envs", str(a.num_envs), "--max_iterations", str(iterations), "--run_name", name]
        if number > 1:
            import torch

            previous = last_model(STAGES[number - 2][0])
            state = torch.load(previous, map_location="cpu", weights_only=False)
            # some exploration again: by the end of a stage the policy hardly tries anything new
            state["actor_state_dict"]["distribution.std_param"].clamp_(min=0.2)
            torch.save(state, out / "start.pt")
            print("Continuing from", previous)
            train += ["--checkpoint", str((out / "start.pt").resolve())]
            train += [
                f"env.curriculum.{ramp}_ramp.params.modify_params.{key}={value}"
                for ramp in RAMPS
                for key, value in (("start_step", 0), ("end_step", 1))
            ]
        train += [f"{key}={json.dumps(value, separators=(',', ':'))}" for key, value in settings(share).items()]
        print(f"Stage {number} ({name}): {share:.0%} of the imperfections, {iterations} iterations")
        run(train, out / "train.log")


if __name__ == "__main__":
    main()
