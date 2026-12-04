"""Train the 49-input stand-up actor from feedback and student trajectories."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

from mjlab_axeva.robot.standup_robot_cfg import INIT_ROOT_POSE, STAND_ROOT_HEIGHT
from mjlab_axeva.tasks.standup_env_cfg import TASK_ID, endpoint_is_settled

from .teacher import Feedback, NAMES, make_env, rollout


ACTOR_MIXTURES = (1.0, 0.85, 0.5, 0.25, 0.05, 0.0)
COLD_MIXTURES = (1.0, 0.6, 0.15, 0.0)


def _validate_training(num_envs: int, updates: int, rounds: int, maximum_rounds: int,
                       device: str) -> None:
    if num_envs < 1 or updates < 1 or not 1 <= rounds <= maximum_rounds:
        raise ValueError(f"Expected positive envs/updates and 1 to {maximum_rounds} rounds")
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Stand-up training requires a CUDA device")


def _create_runner(env: ManagerBasedRlEnv, output: Path) -> MjlabOnPolicyRunner:
    config = load_rl_cfg(TASK_ID)
    config.logger = "tensorboard"
    runner = load_runner_cls(TASK_ID)(
        RslRlVecEnvWrapper(env), asdict(config), str(output), device=env.device,
    )
    runner.logger.init_logging_writer()
    return runner


def _save_round(runner: MjlabOnPolicyRunner, output: Path, index: int,
                info: dict[str, Any]) -> None:
    runner.current_learning_iteration = index
    runner.save(str(output / f"model_{index}.pt"), infos=info)
    # The registered runner exports ONNX beside the checkpoint using the directory name.
    (output / f"{output.name}.onnx").rename(output / f"round_{index}.onnx")


def train_actor(
    teacher_path: Path,
    stance_path: Path,
    output: Path,
    *,
    num_envs: int = 160,
    updates: int = 2500,
    seed: int = 1542,
    rounds: int = 6,
    device: str = "cuda:0",
) -> list[dict[str, Any]]:
    """Train from scratch and validate each completed DAgger round.

    The observation normalizer is fitted once on the first teacher rollout.
    Every later round adds states reached by the student, and each training
    minibatch is locally perturbed and relabeled by the feedback teacher.
    """
    _validate_training(num_envs, updates, rounds, len(ACTOR_MIXTURES), device)
    torch.manual_seed(seed)
    env = make_env(num_envs, seed, device=device)
    try:
        output.mkdir(parents=True, exist_ok=False)
        runner = _create_runner(env, output)
        actor = runner.get_inference_policy()
        model = torch.nn.Sequential(actor.obs_normalizer, actor.mlp)
        optimizer = torch.optim.Adam(actor.mlp.parameters(), lr=3e-4)
        stance = json.loads(stance_path.read_text())["joint_pos_rad"]["stand"]
        controller = Feedback(env, stance)
        values = controller.start.new_tensor(json.loads(teacher_path.read_text())["params"])
        parameters = controller.start.new_zeros(len(NAMES))
        parameters[:len(values)] = values
        parameters = parameters.expand(num_envs, -1)
        examples: list[torch.Tensor] = []
        records: list[dict[str, Any]] = []
        magnitudes = controller.start.new_tensor(
            [0.15] * 3 + [0.03] * 3 + [0.055] * 14
            + [0.30] * 14 + [0.055] * 14 + [0.0]
        )

        for index, mixture in enumerate(ACTOR_MIXTURES[:rounds]):
            _, _, stages, (observations, _) = rollout(
                env, controller, parameters, seed + index, "cycle", collect=True,
                student=None if index == 0 else model, mix=mixture,
            )
            print("COLLECTION", index, stages, flush=True)
            examples.extend(observations)
            training_inputs = torch.cat(examples)
            if len(training_inputs) == 0:
                raise RuntimeError("The feedback rollout produced no upright training states")
            if index == 0:
                # Include a local neighborhood so quiet channels retain finite variance.
                normalizer = actor.obs_normalizer
                normalizer.train()
                normalizer.update(training_inputs + torch.randn_like(training_inputs) * magnitudes)
                normalizer.eval()
            if index >= 2:
                optimizer.param_groups[0]["lr"] = 1e-4

            for _ in range(updates):
                indices = torch.randint(len(training_inputs), (768,), device=env.device)
                batch = training_inputs[indices]
                noise_factor = 0.22 if index < 3 else 0.10
                perturbed = batch + torch.randn_like(batch) * magnitudes * noise_factor
                targets = controller.act(perturbed, parameters[:1].expand(len(indices), -1))
                loss = torch.nn.functional.mse_loss(model(perturbed), targets)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite behavior cloning loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.mlp.parameters(), 1.0)
                optimizer.step()

            _save_round(runner, output, index, {
                "method": "DAgger", "seed": seed, "teacher": str(teacher_path),
                "optimizer_steps": updates * (index + 1),
            })
            _, passed, stages, _ = rollout(
                env, controller, parameters, seed + 500 + index, "cycle", student=model, mix=0.0,
            )
            record = {
                "round": index, "cycle": int(passed.sum().item()), "n": num_envs,
                "loss": loss.item(), "examples": len(training_inputs), "stages": stages,
            }
            records.append(record)
            (output / f"check_{index}.json").write_text(json.dumps(stages, indent=2) + "\n")
            (output / "validation.json").write_text(json.dumps(records, indent=2) + "\n")
            print("STUDENT", json.dumps(record), flush=True)
        return records
    finally:
        env.close()


@torch.no_grad()
def collect_cold(
    env: ManagerBasedRlEnv,
    controller: Feedback,
    parameters: torch.Tensor,
    model: torch.nn.Module,
    seed: int,
    mixture: float,
    stand: bool = False,
    save: bool = True,
) -> tuple[list[torch.Tensor], list[torch.Tensor], int]:
    """Collect four seconds of zero-command control from a fresh endpoint reset."""
    command = env.command_manager.get_term("val")
    previous_stand_fraction = command.cfg.stand_start_fraction
    command.cfg.stand_start_fraction = float(stand)
    try:
        observations, _ = env.reset(seed=seed)
    finally:
        command.cfg.stand_start_fraction = previous_stand_fraction
    robot = env.scene["robot"]
    inputs: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    streak = torch.zeros(env.num_envs, device=env.device)
    fallen = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    target = torch.full_like(fallen, stand)

    for step in range(round(4.0 / env.step_dt)):
        state = observations["actor"].clone()
        state[:, -1] = 0.0
        command.command[:, 0] = 0.0
        teacher_action = controller.act(state, parameters)
        if save and (step < 16 or step % 4 == 0):
            # Oversample zero action history and the first control transients after reset.
            copies = 8 if step == 0 else (3 if step < 8 else 1)
            for _ in range(copies):
                inputs.append(state)
                labels.append(teacher_action)
        action = torch.lerp(model(state), teacher_action, mixture)
        observations, _, terminated, truncated, _ = env.step(action)
        if (terminated | truncated).any():
            raise RuntimeError("Unexpected reset during cold endpoint collection")
        height = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
        fraction = ((height - INIT_ROOT_POSE[2]) / (STAND_ROOT_HEIGHT - INIT_ROOT_POSE[2])).clamp(0, 1)
        settled = endpoint_is_settled(
            env, fraction if stand else 1 - fraction, target, command.joint_poses,
        )
        streak = torch.where(settled, streak + 1, 0)
        fallen |= (height < 0.025) | (-robot.data.projected_gravity_b[:, 2] < 0.5)
    passed = (streak >= round(2.0 / env.step_dt)) & ~fallen
    return inputs, labels, int(passed.sum().item())


def train_cold(
    warm_checkpoint: Path,
    teacher_path: Path,
    stand_teacher_path: Path | None,
    stance_path: Path,
    output: Path,
    *,
    num_envs: int = 128,
    updates: int = 1800,
    seed: int = 5107,
    rounds: int = 4,
    device: str = "cuda:0",
) -> list[dict[str, Any]]:
    """Add fresh zero-command holds while retaining the selected actor's cycle control."""
    _validate_training(num_envs, updates, rounds, len(COLD_MIXTURES), device)
    torch.manual_seed(seed)
    env = make_env(num_envs, seed, device=device)
    try:
        output.mkdir(parents=True, exist_ok=False)
        runner = _create_runner(env, output)
        runner.load(
            str(warm_checkpoint), load_cfg={"actor": True, "critic": True}, map_location=env.device,
        )
        actor = runner.get_inference_policy()
        model = torch.nn.Sequential(actor.obs_normalizer, actor.mlp)
        anchor = deepcopy(model).eval().requires_grad_(False)
        stance = json.loads(stance_path.read_text())["joint_pos_rad"]["stand"]
        controller = Feedback(env, stance)
        parameters = controller.start.new_tensor(
            json.loads(teacher_path.read_text())["params"],
        ).expand(num_envs, -1)
        stand_parameters = None
        if stand_teacher_path is not None:
            stand_parameters = controller.start.new_tensor(
                json.loads(stand_teacher_path.read_text())["params"],
            ).expand(num_envs, -1)
        generator = torch.Generator(device=env.device).manual_seed(seed + 1)
        optimizer = torch.optim.Adam(actor.mlp.parameters(), lr=8e-5)
        warm_inputs: list[torch.Tensor] = []
        cold_inputs: list[torch.Tensor] = []
        cold_labels: list[torch.Tensor] = []
        records: list[dict[str, Any]] = []
        magnitudes = controller.start.new_tensor(
            [0.10] * 3 + [0.03] * 3 + [0.025] * 14
            + [0.12] * 14 + [0.025] * 14 + [0.0]
        )

        for index, mixture in enumerate(COLD_MIXTURES[:rounds]):
            _, _, _, (observations, _) = rollout(
                env, controller, parameters, seed + index, "cycle", collect=True, student=anchor, mix=0.0,
            )
            warm_inputs.extend(observations)
            observations, labels, _ = collect_cold(
                env, controller, parameters, model, seed + 200 + index, mixture,
            )
            cold_inputs.extend(observations)
            cold_labels.extend(labels)
            if stand_parameters is not None:
                observations, labels, _ = collect_cold(
                    env, controller, stand_parameters, model, seed + 400 + index, mixture, stand=True,
                )
                cold_inputs.extend(observations)
                cold_labels.extend(labels)
            warm_data = torch.cat(warm_inputs)
            cold_data = torch.cat(cold_inputs)
            targets = torch.cat(cold_labels)

            for _ in range(updates):
                warm_indices = torch.randint(len(warm_data), (768,), device=env.device, generator=generator)
                cold_indices = torch.randint(len(cold_data), (384,), device=env.device, generator=generator)
                warm_batch = warm_data[warm_indices] + torch.randn_like(warm_data[warm_indices]) * magnitudes
                cold_batch = cold_data[cold_indices] + torch.randn_like(cold_data[cold_indices]) * magnitudes * 0.2
                # The zero previous-action vector identifies a genuinely fresh reset.
                reset = (cold_data[cold_indices, 34:48] == 0).all(-1)
                cold_batch[reset, 34:48] = 0.0
                warm_loss = torch.nn.functional.mse_loss(model(warm_batch), anchor(warm_batch))
                cold_loss = torch.nn.functional.mse_loss(model(cold_batch), targets[cold_indices])
                loss = 1.4 * warm_loss + cold_loss
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite cold-start training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.mlp.parameters(), 1.0)
                optimizer.step()
            # Preserve the schedule of the validated experiment: lower the rate after round 1.
            if index >= 1:
                optimizer.param_groups[0]["lr"] = 3e-5

            _save_round(runner, output, index, {
                "method": "fresh zero-command recovery", "seed": seed,
                "warm_checkpoint": str(warm_checkpoint), "optimizer_steps": updates * (index + 1),
            })
            _, passed, stages, _ = rollout(
                env, controller, parameters, seed + 600 + index, "cycle", student=model, mix=0.0,
            )
            _, cold_chain, cold_stages, _ = rollout(
                env, controller, parameters, seed + 700 + index, "cycle", student=model, mix=0.0, prehold=True,
            )
            stand_passed = None
            if stand_parameters is not None:
                _, _, stand_passed = collect_cold(
                    env, controller, stand_parameters, model, seed + 800 + index, 0.0, stand=True, save=False,
                )
            record = {
                "round": index, "warm_loss": warm_loss.item(), "cold_loss": cold_loss.item(),
                "cycle": int(passed.sum().item()), "cold_init": cold_stages[0]["pass_count"],
                "cold_cycle": int(cold_chain.sum().item()), "cold_stand": stand_passed,
                "n": num_envs, "stages": stages,
            }
            records.append(record)
            (output / "validation.json").write_text(json.dumps(records, indent=2) + "\n")
            print("COLD", json.dumps(record), flush=True)
        return records
    finally:
        env.close()
