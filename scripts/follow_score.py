"""Score saved checkpoints with follow_score (see commands.py) and put the curves in TensorBoard.

    python scripts/follow_score.py                  # every run, every 500 iterations
    python scripts/follow_score.py --match 12-28    # only runs with this in their name
    tensorboard --logdir logs                       # graphs follow_score/easy and follow_score/hard

Every checkpoint takes the same two tests, with the same commands: ``easy`` (flat ground, little sensor noise) and
``hard`` (rough ground, full noise). Both use robots that differ (stage 3) and delayed commands (stage 4). Each
checkpoint runs one 20 s episode on each of 256 robots. Results go to logs/follow_score/<run>/.
"""

import argparse
import glob
import json
import os
import subprocess
import sys

import torch
from torch.utils.tensorboard import SummaryWriter
from train_stages import FLAT, ROUGH, STAGES

TESTS = {"easy": (FLAT, [0, 1, 2, 3]), "hard": (ROUGH, [0, 1, 2, 3, 4, 5, 6, 7])}  # task, stages whose settings apply
PER_PASS = 16  # checkpoints scored side by side


def checkpoints(match: str, every: int) -> list[tuple[str, int, str]]:
    """(run name, iteration, path) of every ``every``-th iteration of each run, and of its last one."""
    found = []
    for run in sorted(glob.glob("logs/rsl_rl/*/*"), key=os.path.basename):
        models = sorted((int(p.split("_")[-1][:-3]), p) for p in glob.glob(f"{run}/model_*.pt"))
        if match not in os.path.basename(run) or len(models) < 2:
            continue
        picked, due = [], models[0][0] + every
        for iteration, path in models:
            if iteration >= due or iteration == models[-1][0]:
                picked.append((os.path.basename(run), iteration, path))
                due = iteration + every
        found += picked
    return found


def load_policy(path: str, device: str):
    """The actor as a function of this task's observations, or None if it was trained on something else."""
    state = torch.load(path, map_location=device, weights_only=False).get("actor_state_dict", {})
    if "mlp.0.weight" not in state or state["mlp.0.weight"].shape[1] not in (27, 99):
        return None
    mean, std = state["obs_normalizer._mean"], state["obs_normalizer._std"]
    layers = sorted({int(k.split(".")[1]) for k in state if k.startswith("mlp.")})
    newest = None
    if mean.shape[1] == 27:  # no history: give it the newest of the 4 samples of each reading
        newest = [*range(9, 12), *range(21, 27), *range(45, 51), *range(69, 75), *range(93, 99)]
    with open(os.path.join(os.path.dirname(path), "params/agent.yaml")) as f:
        clips = [line.split()[1] for line in f if line.startswith("clip_actions:")]
    clip = float(clips[0]) if clips and clips[0] != "null" else None

    def policy(x):
        x = ((x if newest is None else x[:, newest]) - mean) / (std + 0.01)
        for i, layer in enumerate(layers):
            x = x @ state[f"mlp.{layer}.weight"].T + state[f"mlp.{layer}.bias"]
            if i < len(layers) - 1:
                x = torch.nn.functional.elu(x)
        return x if clip is None else x.clamp(-clip, clip)

    return policy


def score(test: str, items: list, envs: int, out: str):
    """Run one test on all checkpoints and write ``{path: score}`` to ``out``."""
    from isaaclab_rl.entrypoints.backends import play_rsl_rl as P

    import isaaclab_tasks  # noqa: F401

    import trotter_isaaclab.tasks  # noqa: F401

    task_name, stages = TESTS[test]
    settings = {}
    for i in stages:
        settings.update(STAGES[i][3])
    settings["env.commands.base_velocity.rel_single_envs"] = 0.5
    overrides = [f"{key}={json.dumps(value, separators=(',', ':'))}" for key, value in settings.items()]
    args = P._parse_args(["--task", task_name, "--checkpoint", "x", *overrides])
    cfg, _ = P.resolve_task_config(args.task, args.agent)
    # everything that training phases in is at its final value
    for name, term in list(vars(cfg.curriculum).items()):
        if term is None or "address" not in getattr(term, "params", {}):
            continue
        path, value = term.params["address"], term.params["modify_params"]["final_value"]
        path, _, index = path.rstrip("]").partition("[")
        *parents, leaf = path.split(".")
        node = cfg
        for parent in parents:
            node = node[parent] if isinstance(node, dict) else getattr(node, parent)
        if index:
            limits = list(getattr(node, leaf))
            limits[int(index)] = value
            value = tuple(limits)
        if isinstance(node, dict):
            node[leaf] = value
        else:
            setattr(node, leaf, value)
        setattr(cfg.curriculum, name, None)
    if task_name == ROUGH:
        cfg.curriculum.terrain_levels = None
        cfg.scene.terrain.max_init_terrain_level = 1
    cfg.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)

    with P.launch_simulation(cfg, args):
        cfg.scene.num_envs = PER_PASS * envs
        cfg.seed = 1
        env = P.create_isaaclab_env(args.task, cfg, args, convert_marl_to_single_agent=False)
        task = env.unwrapped
        n, device = task.num_envs, task.device
        command = task.command_manager.get_term("base_velocity")
        result = torch.zeros(n, device=device)
        done = torch.ones(n, dtype=torch.bool, device=device)  # nothing is recorded until a pass starts
        reset = command.reset

        def record(env_ids=None):  # the score of each robot's first episode
            ids = torch.arange(n, device=device)[slice(None) if env_ids is None else env_ids]
            ids = ids[~done[ids]]
            result[ids], done[ids] = command._score_sum[ids] / task.max_episode_length, True
            return reset(env_ids)

        command.reset = record
        scores, commands = {}, None
        with torch.inference_mode():
            policies = [(path, load_policy(path, device)) for _, _, path in items]
            policies = [(path, policy) for path, policy in policies if policy is not None]
            for start in range(0, len(policies), PER_PASS):
                group = policies[start : start + PER_PASS]
                done[:] = True
                obs, _ = env.reset()
                if commands is None:
                    commands = command.vel_command_b[:envs].clone()
                    commands[: envs // 10] = 0.0  # standing still
                command.vel_command_b[:] = commands.repeat(PER_PASS, 1)
                command.is_standing_env[:] = False
                obs = task.observation_manager.compute()
                done[:] = False
                for _ in range(task.max_episode_length):
                    x = obs["policy"]
                    action = torch.zeros(n, 6, device=device)
                    for i, (_, policy) in enumerate(group):
                        action[i * envs : (i + 1) * envs] = policy(x[i * envs : (i + 1) * envs])
                    obs, *_ = env.step(action)
                result[~done] = command._score_sum[~done] / task.max_episode_length
                for i, (path, _) in enumerate(group):
                    scores[path] = float(result[i * envs : (i + 1) * envs].mean())
                print(f"{test}: {start + len(group)} of {len(policies)} checkpoints", flush=True)
        env.close()
    with open(out, "w") as f:
        json.dump(scores, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", default="", help="only runs with this in their name")
    ap.add_argument("--every", type=int, default=500, help="iterations between scored checkpoints")
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--test", choices=TESTS, help=argparse.SUPPRESS)  # used to run one test in its own process
    a = ap.parse_args()
    items = checkpoints(a.match, a.every)
    if a.test:
        score(a.test, items, a.envs, f"logs/follow_score/{a.test}.json")
        return
    print(f"{len(items)} checkpoints of {len({run for run, _, _ in items})} runs")
    os.makedirs("logs/follow_score", exist_ok=True)
    results = {}
    for test in TESTS:  # one process each: a simulation can only be started once
        subprocess.run([sys.executable, __file__, *sys.argv[1:], "--test", test], check=True)
        with open(f"logs/follow_score/{test}.json") as f:
            results[test] = json.load(f)
    last = {}
    for run in dict.fromkeys(run for run, _, _ in items):
        with SummaryWriter(f"logs/follow_score/{run}", purge_step=0) as writer:
            for name, iteration, path in items:
                if name == run and path in results["easy"]:
                    for test in TESTS:
                        writer.add_scalar(f"follow_score/{test}", results[test][path], iteration)
                    last[run] = (iteration, results["easy"][path], results["hard"][path])
    print(f"\n{'run':44s} {'iteration':>9s} {'easy':>6s} {'hard':>6s}   (last checkpoint of each run)")
    for run, (iteration, easy, hard) in last.items():
        print(f"{run:44s} {iteration:9d} {easy:6.0%} {hard:6.0%}")


if __name__ == "__main__":
    main()
