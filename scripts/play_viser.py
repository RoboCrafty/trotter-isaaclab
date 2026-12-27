# SPDX-License-Identifier: BSD-3-Clause

"""Play a trained Trotter policy with velocity controls in the Viser browser window.

Like ``isaaclab play``, but the velocity command comes from sliders in the Viser panel instead of random
sampling. The same command is sent to every robot. Run it on the machine that has the GPU:

    isaaclab -p scripts/play_viser.py --task Trotter-Velocity-Rough-v0 --num_envs 8 \
        --checkpoint /path/to/model_1499.pt --viz viser --real-time

then forward the Viser port (8081) with ``ssh -N -L 8081:127.0.0.1:8081 <host>`` and open http://localhost:8081.
All the usual ``play`` arguments (--task, --num_envs, --checkpoint, --viz, --real-time) work.

Extra arguments:
    --viser_port N     port of the Viser window (default: the task's VISER_PORT, 8081)
    --control_port N   port for a separate control server, used only if the sliders cannot be attached to the
                       Viser window of the simulation (default 8084)
"""

import argparse
import contextlib
import math
import os
import sys
import time

import numpy as np
import torch

# Register the tasks: Isaac Lab's own tasks and this project's (the `isaaclab` command does this for you).
import isaaclab_tasks  # noqa: F401
import trotter_isaaclab.tasks  # noqa: F401

# Importing the play backend gives access to the same helpers `isaaclab play` uses.
from isaaclab_rl.entrypoints.backends import play_rsl_rl as P

COMMAND_NAME = "base_velocity"


def _set_viser_options(env_cfg, **options) -> None:
    """Set fields (here: the port) on the Viser backend config.

    Works whichever way the task config stores its backend. Fields the backend does not have are skipped.
    """
    visualizers = env_cfg.sim.visualizer_cfgs
    for viz in visualizers if isinstance(visualizers, list) else [visualizers]:
        for backend in viz.backend if isinstance(viz.backend, list) else [viz.backend]:
            target = getattr(backend, "viser", backend)  # a MultiBackendVisualizerCfg holds it as .viser
            if not hasattr(target, "port"):
                continue
            for name, value in options.items():
                if hasattr(target, name):
                    setattr(target, name, value)
                else:
                    print(f"[play_viser] warning: the Viser config has no field '{name}'; ignored")


def _find_viewer(env):
    """Return the Newton Viser viewer of the running visualizer, or None. Uses private attributes of Isaac Lab."""
    for viz in getattr(env.unwrapped.sim, "_visualizers", []):
        viewer = getattr(viz, "_viewer", None)
        if getattr(viewer, "_server", None) is not None:
            return viewer
    return None


def _disable_picking(viewer) -> None:
    """Untick "Enable Picking" in the Viser window.

    With picking on, every robot is made clickable, and the browser's memory grows until the page lags.
    Use the Push panel below to push robots instead.
    """
    viewer.picking_enabled = False
    handle = getattr(viewer, "_viewer_option_handles", {}).get("picking_enabled")
    if handle is not None:
        handle.value = False  # keep the checkbox in step


def _add_controls(server, ranges):
    """Add the command sliders to a Viser server. Returns a function that reads the current command."""
    gui = server.gui
    with gui.add_folder("Velocity command"):
        fwd = gui.add_slider("Forward [m/s]", min=ranges.lin_vel_x[0], max=ranges.lin_vel_x[1], step=0.01, initial_value=0.0)
        side = gui.add_slider("Sideways, left [m/s]", min=ranges.lin_vel_y[0], max=ranges.lin_vel_y[1], step=0.01, initial_value=0.0)
        turn = gui.add_slider("Turn, left [rad/s]", min=ranges.ang_vel_z[0], max=ranges.ang_vel_z[1], step=0.01, initial_value=0.0)
        stop = gui.add_button("Stop (all zero)")

    @stop.on_click
    def _(_event) -> None:
        fwd.value = side.value = turn.value = 0.0

    return lambda: (fwd.value, side.value, turn.value)


def main() -> None:
    # --control_port is ours: remove it before handing the rest to Isaac Lab's parser
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--viser_port", type=int, default=None)
    own.add_argument("--control_port", type=int, default=8084)
    own_args, rest = own.parse_known_args(sys.argv[1:])
    args_cli = P._parse_args(rest)

    env_cfg, agent_cfg = P.resolve_task_config(args_cli.task, args_cli.agent, play_mode=True)
    if own_args.viser_port is not None:
        _set_viser_options(env_cfg, port=own_args.viser_port)
    # hold the command we set: no random resampling, no "stand still" robots
    cmd_cfg = getattr(env_cfg.commands, COMMAND_NAME)
    cmd_cfg.resampling_time_range = (1.0e9, 1.0e9)
    cmd_cfg.rel_standing_envs = 0.0

    with P.launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        agent_cfg = P.cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        P.apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        checkpoint = P._resolve_checkpoint(args_cli, agent_cfg, env_cfg, log_root_path)
        if checkpoint is None:
            raise SystemExit("No checkpoint found: pass --checkpoint /path/to/model_N.pt")
        print(f"[play_viser] checkpoint: {checkpoint}")

        P.configure_rsl_rl_env_cfg(env_cfg, agent_cfg, inference=True)
        env = P.create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        cleanup.callback(lambda: P.close_env(env))
        env = P.wrap_rsl_rl_env(env, agent_cfg)
        runner = P.create_rsl_rl_runner(env, agent_cfg, inference=True)
        runner.load(checkpoint, map_location=agent_cfg.device)
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        task = env.unwrapped
        command = task.command_manager.get_term(COMMAND_NAME)

        viewer = _find_viewer(env)
        server = viewer._server if viewer is not None else None
        if viewer is not None:
            _disable_picking(viewer)
            print("[play_viser] controls added to the simulation's Viser window; picking is off")
        else:
            import viser

            server = viser.ViserServer(port=own_args.control_port)
            print(f"[play_viser] no Viser window found; controls are on http://localhost:{own_args.control_port}")
        read_command = _add_controls(server, cmd_cfg.ranges)
        panel = None
        if viewer is not None:
            panel = PushAndCamera(server, task, BASE_BODY, min(task.num_envs, VISIBLE_ENVS))

        obs = env.get_observations()
        dt = task.step_dt
        with contextlib.suppress(KeyboardInterrupt):
            while task.sim.is_running():
                start = time.time()
                with torch.inference_mode():
                    if panel is not None:
                        panel.update()
                    vx, vy, wz = read_command()
                    command.vel_command_b[:] = torch.tensor([vx, vy, wz], device=command.vel_command_b.device)
                    obs, _, dones, _ = env.step(policy(obs))
                    policy.reset(dones)
                if args_cli.real_time:
                    time.sleep(max(0.0, dt - (time.time() - start)))


if __name__ == "__main__":
    main()
