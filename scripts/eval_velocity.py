"""Evaluate a trained Rescuer policy under fixed velocity commands.

Holds each test command by collapsing the live command-term ranges to a single
point AND zeroing rel_standing_envs / rel_forward_envs (otherwise a fraction
of envs still gets a zeroed or modified command), then resetting the env so
the next resample reproduces exactly that command.

Usage (on the server):
    .venv/bin/python scripts/eval_velocity.py <run_dir> [--checkpoint model_1999.pt]
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Velocity-Flat-Rescuer"

CMDS = (
    (0.0, 0.0, 0.0),  # stand
    (0.1, 0.0, 0.0),
    (0.2, 0.0, 0.0),
    (0.3, 0.0, 0.0),
    (-0.2, 0.0, 0.0),  # backward
    (0.0, 0.0, 0.5),  # turn in place
    (0.2, 0.0, 0.5),  # walk + turn
)
WARMUP_STEPS = 50  # let the policy settle (1 s)
MEASURE_STEPS = 150  # 3 s of measurement


def freeze_command(env, cmd: tuple[float, float, float]) -> None:
    """Collapse the live command-term cfg to a single point and reset.

    Direct writes to ``command_term.command`` do NOT stick (the term
    resamples on a per-env timer and recomputes its buffer), so the freeze
    happens at the cfg level: ranges become degenerate points and the
    standing/forward fractions are zeroed. Reset makes the next resample
    reproduce exactly the wanted command.
    """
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
    print(
        f"  [debug] ranges after freeze: x={term.cfg.ranges.lin_vel_x} "
        f"y={term.cfg.ranges.lin_vel_y} yaw={term.cfg.ranges.ang_vel_z} "
        f"standing={term.cfg.rel_standing_envs} "
        f"term.command={term.command[0].cpu()} "
        f"time_left={term.time_left[0].item():.2f}"
    )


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
    ckpt = args.run_dir / args.checkpoint
    runner.load(str(ckpt))
    policy = runner.get_inference_policy(device=args.device)
    print(f"loaded {ckpt}")

    robot = env.scene["robot"]

    with torch.no_grad():
        for cmd in CMDS:
            freeze_command(env, cmd)
            obs = wrapped.get_observations()
            # Verify the command actually reached the observation.
            cmd_seen = obs["actor"][0, 30:33].cpu()  # command term is LAST in the template obs layout
            assert torch.allclose(
                cmd_seen, torch.tensor(cmd, dtype=torch.float32), atol=1e-3
            ), f"command freeze failed: obs says {cmd_seen}, wanted {cmd}"
            lin_sum = torch.zeros(3, device=args.device)
            yaw_sum = torch.zeros(1, device=args.device)
            steps = 0
            for step in range(WARMUP_STEPS + MEASURE_STEPS):
                actions = policy(obs)
                obs, _, _, _ = wrapped.step(actions)
                if step >= WARMUP_STEPS:
                    lin_sum += robot.data.root_link_lin_vel_b.mean(dim=0)
                    yaw_sum += robot.data.root_link_ang_vel_b[:, 2].mean().unsqueeze(0)
                    steps += 1
            lin = (lin_sum / steps).cpu()
            yaw = (yaw_sum / steps).cpu()
            err_xy = torch.norm(lin[:2] - torch.tensor(cmd[:2])).item()
            err_yaw = abs(yaw.item() - cmd[2])
            print(
                f"cmd=({cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f})  "
                f"-> vx={lin[0]:+.3f} vy={lin[1]:+.3f} wz={yaw.item():+.3f}  "
                f"| err_xy={err_xy:.3f} err_yaw={err_yaw:.3f}"
            )

    env.close()


if __name__ == "__main__":
    main()
