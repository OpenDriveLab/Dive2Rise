"""PPO configuration for the jump-save specialist."""

from __future__ import annotations

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)

# Region mixture-of-experts actor (2 experts: left / right). Resolved by rsl_rl through
# ``resolve_callable``; the actor defaults to num_regions=2.
MOE_ACTOR_PATH = "k1_goalkeeper_mjlab.rl.moe:RegionMoEActor"


def jump_save_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      class_name=MOE_ACTOR_PATH,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        # rsl_rl defaults std_range to (1e-6, 1e6), i.e. unbounded. With a scalar std the
        # entropy bonus then inflates exploration forever: an early run went 1.0 -> 3.5 and
        # the save rate collapsed in lockstep. Keep a hard ceiling around a sane action
        # noise: 0.4 std x knee scale 0.46 rad = ~0.18 rad of joint jitter.
        #
        # The lateral2 run actually finished at std 0.192 (from 0.4), nowhere near the old
        # 0.6 ceiling, so this is a guard rail rather than a fix; do not expect the learned
        # policy to change when resuming a checkpoint whose std is already inside the range.
        "init_std": 0.4,
        "std_type": "scalar",
        "std_range": (0.10, 0.40),
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.0005,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=3.0e-4,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="k1_jump_save",
    # TensorBoard by default: rsl_rl's wandb writer currently breaks against the wandb
    # version mjlab pins.
    logger="tensorboard",
    wandb_project="k1_jump_save",
    upload_model=False,
    save_interval=100,
    # An episode is ~40 steps of flight plus a 45-step post-save hold, so the rollout
    # must be longer than one episode for the landing credit to land in-sample.
    num_steps_per_env=64,
    max_iterations=8000,
  )


def jump_save_kf_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Same PPO stack, but the actor routes from the KF's predicted intercept.

  The observation layout ends with ``(y*, z*, t*)`` instead of the ball position/velocity,
  so the router must read the last three dims directly (``router_mode="intercept"``).
  """

  cfg = jump_save_ppo_runner_cfg()
  cfg.actor.class_name = "k1_goalkeeper_mjlab.rl.moe:RegionMoEActorIntercept"
  return cfg
