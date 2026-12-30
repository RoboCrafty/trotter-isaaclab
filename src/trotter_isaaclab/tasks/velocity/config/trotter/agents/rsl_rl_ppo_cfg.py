# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL PPO configuration for Trotter velocity tracking."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class TrotterPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 50
    experiment_name = "trotter_velocity_flat"
    # Outputs are limited to this (normal walking stays below 4): fed back as the last action, an unlimited output
    # could grow without bound when the sensors read something unfamiliar. The Pi applies the same limit.
    clip_actions = 4.0
    # Asymmetric actor-critic: only the critic sees the simulation-only base linear velocity.
    obs_groups = {"actor": ["policy"], "critic": ["policy", "critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[128, 128, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[128, 128, 128],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class TrotterRoughPPORunnerCfg(TrotterPPORunnerCfg):
    experiment_name = "trotter_velocity_rough"


@configclass
class TrotterReferencePPORunnerCfg(TrotterPPORunnerCfg):
    experiment_name = "trotter_reference"
    max_iterations = 5000
