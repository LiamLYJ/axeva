"""Diagnose a trained policy under a frozen velocity command.

Checks:
  1. The command freeze actually reaches the obs (asserts, fails loudly).
  2. Policy action magnitudes (is the policy moving the legs?).
  3. Achieved velocity under normal actions.
  4. Actuator force margin (how close to the forcerange limit).

NOTE: the checkpoint must have been trained with the SAME obs semantics as
the current cfg (heading_command=False since the step-4 heading fix), or the
policy inputs are garbage and the outputs are meaningless.

Usage: .venv/bin/python scripts/diag_policy.py <run_dir> [--checkpoint ...]
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Velocity-Flat-Rescuer"
CMD = (0.2, 0.0, 0.0)


def freeze_command(env, cmd: tuple[float, float, float]) -> None:
    term = env.command_manager.get_term("twist")
    term.cfg.ranges.lin_vel_x = (cmd[0], cmd[0])
    term.cfg.ranges.lin_vel_y = (cmd[1], cmd[1])
    term.cfg.ranges.ang_vel_z = (cmd[2], cmd[2])
    term.cfg.rel_standing_envs = 0.0
    term.cfg.rel_forward_envs = 0.0
    term.cfg.rel_turn_in_place_envs = 0.0
    # env.reset() runs command_manager.compute(dt=0), which only resamples
    # when time_left <= 0. Zero the timer so the reset resamples with the
    # collapsed point ranges above.
    term.time_left[:] = 0.0
    env.reset()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("--checkpoint", default="model_1999.pt")
    p.add_argument("--num-envs", type=int, default=32)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    cfg = load_env_cfg(TASK, play=True)  # play cfg: no curriculum/pushes fighting the command freeze
    cfg.scene.num_envs = args.num_envs
    cfg.events.pop("push_robot", None)

    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=None)
    train_cfg = asdict(load_rl_cfg(TASK))
    runner = load_runner_cls(TASK)(wrapped, train_cfg, None, device=args.device)
    runner.load(str(args.run_dir / args.checkpoint))
    policy = runner.get_inference_policy(device=args.device)

    freeze_command(env, CMD)
    obs = wrapped.get_observations()
    cmd_seen = obs["actor"][0, 30:33].cpu()  # command term is LAST in the template obs layout
    assert torch.allclose(
        cmd_seen, torch.tensor(CMD, dtype=torch.float32), atol=1e-3
    ), f"command freeze failed: obs says {cmd_seen}, wanted {CMD}"
    print(f"obs[0] command={cmd_seen}  (want {CMD})  OK")

    robot = env.scene["robot"]
    vx_sum = 0.0
    act_sum = 0.0
    force_max = 0.0
    steps = 150
    with torch.no_grad():
        for _ in range(steps):
            actions = policy(obs)
            act_sum += actions.abs().mean().item()
            obs, _, _, _ = wrapped.step(actions)
            vx_sum += robot.data.root_link_lin_vel_b[:, 0].mean().item()
            force_max = max(force_max, robot.data.actuator_force.abs().max().item())
    print(
        f"mean|action|={act_sum / steps:.3f}  mean vx={vx_sum / steps:+.3f}  "
        f"max|actuator_force|={force_max:.3f} N·m (forcerange 0.363)"
    )

    env.close()


if __name__ == "__main__":
    main()
