"""Correct an existing rise policy with closed-loop seated demonstrations on a CUDA simulator."""

import argparse
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

from mjlab_axeva.tasks.standup_env_cfg import TASK_ID


@torch.no_grad()
def collect(env, student, rise_teacher, teacher_fraction, seed):
    """Collect labeled states under a mixture of teacher and student control."""
    obs, _ = env.reset(seed=seed)
    expected = ["base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions", "command"]
    if env.observation_manager.active_terms["actor"] != expected or obs["actor"].shape[-1] != 49:
        raise ValueError("Expected the 49-input transition observation layout")
    cmd = env.command_manager.get_term("val")
    joint_action = env.action_manager.get_term("joint_pos")
    if tuple(joint_action.target_names) != tuple(env.scene["robot"].joint_names):
        raise ValueError("This policy expects identical joint observation and action order")
    if joint_action.scale != 1.0:
        raise ValueError("This policy expects unscaled STAND-relative joint actions")
    init = cmd.joint_poses[0] - joint_action.offset
    target_stand = cmd.starts_standing.clone()
    # Initial holds cover both taught poses, including a reset with zero action history.
    holding = torch.rand(env.num_envs, device=env.device) < 0.4
    target_stand = torch.where(holding, target_stand, ~target_stand)
    remaining = torch.zeros_like(target_stand, dtype=torch.long)

    def durations():
        hold_steps = torch.randint(50, 126, remaining.shape, device=env.device)
        move_steps = torch.randint(225, 351, remaining.shape, device=env.device)
        return torch.where(holding, hold_steps, move_steps)

    remaining.copy_(durations())
    inputs, labels = [], []
    robot = env.scene["robot"]
    for step in range(round(21.0 / env.step_dt)):
        command = torch.where(holding, 0.0, torch.where(target_stand, 1.0, -1.0))
        cmd.command[:, 0] = command
        state = obs["actor"].clone()
        state[:, -1] = command
        rise_state = state.clone()
        rise_state[:, -1] = 1.0
        # Track towards the taught pose from the measured joints. The original
        # PPO actor supplies balance during rising and during the standing hold.
        sit_action = init + 0.30 * (state[:, 6:20] - init)
        expert = torch.where(target_stand[:, None], rise_teacher(rise_state), sit_action)
        if step % 4 == 0:
            upright = -robot.data.projected_gravity_b[:, 2] > 0.65
            above = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2] > 0.025
            valid = upright & above
            # Fixed-shape rollout storage also avoids per-step GPU synchronization.
            inputs.append(state)
            labels.append(torch.cat((expert, valid[:, None]), dim=-1))
        action = torch.lerp(student(state), expert, teacher_fraction)
        obs, _, terminated, truncated, _ = env.step(action)
        if (terminated | truncated).any():
            raise RuntimeError("Unexpected reset during continuous demonstration")
        remaining -= 1
        switch = remaining == 0
        # Only label a zero-command hold at an endpoint the rollout actually reached.
        near = (robot.data.joint_pos - cmd.joint_poses[target_stand.long()]).abs().amax(-1) < 0.25
        next_hold = switch & ~holding & near
        target_stand ^= switch & ~next_hold
        holding = torch.where(switch, next_hold, holding)
        remaining = torch.where(switch, durations(), remaining)
    x, y = torch.cat(inputs), torch.cat(labels)
    valid = y[:, -1].bool()
    return x[valid], y[valid, :-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rise_checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--num-envs", type=int, default=192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--updates", type=int, default=1600)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("This trainer requires CUDA")
    if args.num_envs <= 0 or args.updates <= 0:
        parser.error("num-envs and updates must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    configure_torch_backends()
    cfg = load_env_cfg(TASK_ID, play=True)
    cfg.seed = args.seed
    cfg.scene.num_envs = args.num_envs
    cfg.auto_reset = False
    cfg.terminations = {}
    agent = load_rl_cfg(TASK_ID)
    agent.logger = "tensorboard"
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        runner_cls = load_runner_cls(TASK_ID)
        runner = runner_cls(RslRlVecEnvWrapper(env), asdict(agent), str(args.output), device=env.device)
        runner.logger.init_logging_writer()
        runner.load(str(args.rise_checkpoint), load_cfg={"actor": True, "critic": True}, map_location=env.device)
        actor = runner.get_inference_policy()
        student = torch.nn.Sequential(actor.obs_normalizer, actor.mlp)
        teacher = deepcopy(student).eval().requires_grad_(False)
        # Keep the pretrained observation scaling and the PPO checkpoint layout.
        optimizer = torch.optim.Adam(actor.mlp.parameters(), lr=2e-4)
        print(f"CUDA device={torch.cuda.get_device_name()} seed={args.seed} envs={args.num_envs} "
              f"updates_per_round={args.updates} teacher={args.rise_checkpoint}", flush=True)
        x_batches, y_batches = [], []
        for index, mix in enumerate((1.0, 0.8, 0.5, 0.25, 0.05, 0.0)):
            x, y = collect(env, student, teacher, mix, args.seed + index)
            x_batches.append(x)
            y_batches.append(y)
            all_x, all_y = torch.cat(x_batches), torch.cat(y_batches)
            if index >= 3:
                optimizer.param_groups[0]["lr"] = 8e-5
            for _ in range(args.updates):
                rows = torch.randint(len(all_x), (768,), device=env.device)
                prediction = student(all_x[rows])
                error = (prediction - all_y[rows]).square().mean()
                if not torch.isfinite(error):
                    raise ValueError("Non-finite demonstration loss")
                optimizer.zero_grad(set_to_none=True)
                error.backward()
                torch.nn.utils.clip_grad_norm_(actor.mlp.parameters(), 1.0)
                optimizer.step()
            print(f"ROUND {index} teacher={mix} accumulated={len(all_x)} loss={error.item():.6g}", flush=True)
            runner.current_learning_iteration = index
            runner.save(str(args.output / f"model_{index}.pt"), infos={"method": "supervised actor recovery", "seed": args.seed})
            # The runner names the ONNX after its directory. Preserve each round for evaluation.
            exported = args.output / f"{args.output.name}.onnx"
            exported.rename(args.output / f"round_{index}.onnx")
    finally:
        env.close()


if __name__ == "__main__":
    main()
