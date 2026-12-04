"""Search feedback teachers and collect continuous stand-up demonstrations."""

from collections.abc import Callable, Mapping
import json
from pathlib import Path

import torch
from torch import Tensor

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from mjlab_axeva.robot.standup_robot_cfg import INIT_ROOT_POSE, STAND_ROOT_HEIGHT
from mjlab_axeva.tasks.standup_env_cfg import TASK_ID, endpoint_is_settled


# Ordering is part of the saved teacher parameter format.
NAMES = [
    "log_speed", "hip_arc", "knee_arc", "ankle_arc", "hip_end", "knee_end",
    "ankle_end", "roll_end", "roll_asym", "hip_feedback", "ankle_feedback",
    "ankle_damping", "roll_feedback", "roll_damping", "pitch_mid", "roll_mid",
    "hip_asym_end", "knee_asym_end", "ankle_asym_end", "hip_early",
    "knee_early", "ankle_early", "pitch_end", "pace_start", "sit_hip",
    "sit_knee", "sit_ankle", "sit_roll", "sit_asym", "sit_pitch_target",
]
SIGMA = [
    0.65, 0.48, 0.48, 0.48, 0.10, 0.10, 0.10, 0.12, 0.10, 0.70,
    0.70, 0.12, 0.8, 0.10, 0.18, 0.12, 0.06, 0.06, 0.06, 0.95,
    0.95, 0.95, 0.13, 0.55, 0.10, 0.10, 0.12, 0.06, 0.06, 0.10,
]
OBSERVATION_NAMES = [
    "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions", "command",
]
PHASES = {
    "stand": ((1, True, 3.0),),
    "rise": ((1, True, 5.0),),
    "sit": ((-1, False, 5.0),),
    "cycle": ((1, True, 6.0), (0, True, 2.0), (-1, False, 6.0), (0, False, 2.0)),
}
RolloutResult = tuple[
    Tensor, Tensor, list[dict[str, int | float]], tuple[list[Tensor], list[Tensor]],
]


def make_env(
    n: int,
    seed: int,
    stand_start: bool = False,
    device: str = "cuda:0",
) -> ManagerBasedRlEnv:
    """Create the play dynamics with explicit commands and uninterrupted episodes."""
    if n < 1:
        raise ValueError("The number of environments must be positive")
    cfg = load_env_cfg(TASK_ID, play=True)
    cfg.seed = seed
    cfg.scene.num_envs = n
    cfg.commands["val"].stand_start_fraction = float(stand_start)
    cfg.terminations = {}
    cfg.auto_reset = False
    return ManagerBasedRlEnv(cfg, device=device)


class Feedback:
    """Use the same 49 observations and 14 STAND-relative actions as the actor."""

    def __init__(
        self,
        env: ManagerBasedRlEnv,
        stance: Mapping[str, float] | None = None,
    ) -> None:
        command = env.command_manager.get_term("val")
        action = env.action_manager.get_term("joint_pos")
        names = list(env.scene["robot"].joint_names)
        if names != list(action.target_names) or action.scale != 1.0:
            raise ValueError("The teacher requires matching joint order and unscaled actions")
        if list(env.observation_manager.active_terms["actor"]) != OBSERVATION_NAMES:
            raise ValueError("The teacher requires the 49-input transition observation order")

        self.start, self.end = command.joint_poses - action.offset[0]
        self.delta = self.end - self.start
        self.pitch_idx = [names.index(f"{side}_hip_pitch") for side in ("left", "right")]
        self.knee_idx = [names.index(f"{side}_knee") for side in ("left", "right")]
        self.ankle_idx = [names.index(f"{side}_ankle") for side in ("left", "right")]
        self.roll_idx = [names.index(f"{side}_hip_roll") for side in ("left", "right")]
        self.leg = self.pitch_idx + self.knee_idx
        self.head = names.index("neck_pitch")
        self.dt = env.step_dt
        self.sign = self.start.new_tensor([-1.0, 1.0])

        self.bias = self.start.new_zeros(self.start.shape)
        if stance is not None:
            target = self.start.new_tensor([stance[name] for name in names])
            if not torch.isfinite(target).all():
                raise ValueError("The standing target contains non-finite angles")
            self.bias = target - command.joint_poses[1]

        self.axis = self.delta[self.leg] / self.delta[self.leg].square().sum()
        self.g = []
        for quaternion in command.root_poses[:, 3:7]:
            w, x, y, z = quaternion
            self.g.append(torch.stack((2 * (w * y - x * z), -2 * (w * x + y * z))))
        print("Teacher joints", names, "endpoint horizontal gravity", self.g, flush=True)

    def act(self, obs: Tensor, params: Tensor) -> Tensor:
        """Advance a joint-space reference and correct it with tilt and gyro feedback."""
        joint_position = obs[:, 6:20]
        previous_action = obs[:, 34:48]
        measured_progress = (
            (joint_position[:, self.leg] - self.start[self.leg]) * self.axis
        ).sum(-1).clamp(0, 1)
        previous_progress = (
            (previous_action[:, self.head] - self.start[self.head]) / self.delta[self.head]
        ).clamp(0, 1)
        # Reset supplies zero action history. In init it does not encode a prior target.
        empty_history = (previous_action.abs().amax(-1) < 1e-6) & (measured_progress < 0.3)
        previous_progress = torch.where(empty_history, measured_progress, previous_progress)
        # Neck targets are monotonic along the reference. Limit their inferred progress
        # to measured leg extension so a lagging support leg cannot be left behind.
        previous_progress = previous_progress.clamp(measured_progress - 0.40, measured_progress + 0.40)
        stand = torch.where(obs[:, -1] == 0, measured_progress > 0.5, obs[:, -1] > 0)
        speed = (params[:, 0] + params[:, 23] * (1 - previous_progress)).clamp(-2.5, 2).exp()
        phase = (previous_progress + torch.where(stand, speed, -speed) * self.dt).clamp(0, 1)
        arc = torch.sin(torch.pi * phase)
        early = torch.sin(2 * torch.pi * phase)

        pitch = obs[:, 3] - torch.lerp(self.g[0][0], self.g[1][0], phase) - (
            params[:, 14] * arc + params[:, 22] * phase + params[:, 29] * (1.0 - phase)
        )
        roll = obs[:, 4] - torch.lerp(self.g[0][1], self.g[1][1], phase) - params[:, 15] * arc
        correction = joint_position.new_zeros(joint_position.shape)
        joint_groups = (
            (self.pitch_idx, 1, 4, params[:, 9] * pitch, 16, 19, 24),
            (self.knee_idx, 2, 5, 0.0, 17, 20, 25),
            (self.ankle_idx, 3, 6, params[:, 10] * pitch + params[:, 11] * obs[:, 1], 18, 21, 26),
        )
        for indices, mid, end, feedback, asymmetry, lead, sit_end in joint_groups:
            correction[:, indices] = (
                params[:, mid] * arc + params[:, lead] * early + params[:, end] * phase
                + params[:, sit_end] * (1.0 - phase) + feedback
            )[:, None] + (params[:, asymmetry] * phase)[:, None] * self.sign
        roll_feedback = params[:, 12] * roll + params[:, 13] * obs[:, 0]
        correction[:, self.roll_idx] = (
            (params[:, 7] * phase + params[:, 27] * (1.0 - phase) + roll_feedback)[:, None] * self.sign
            + (params[:, 8] * phase + params[:, 28] * (1.0 - phase))[:, None]
        )
        return self.start + phase[:, None] * (self.delta + self.bias) + correction.clamp(-1.9, 1.9)


@torch.no_grad()
def rollout(
    env: ManagerBasedRlEnv,
    controller: Feedback,
    params: Tensor,
    seed: int,
    mode: str,
    collect: bool = False,
    student: Callable[[Tensor], Tensor] | None = None,
    mix: float = 1.0,
    prehold: bool = False,
    transition_s: float = 6.0,
) -> RolloutResult:
    """Score and optionally label one continuous episode under a mixture of policies."""
    if mode not in PHASES or not 0.0 <= mix <= 1.0 or transition_s < 2.0:
        raise ValueError("Expected a rollout mode, teacher fraction in [0, 1], and transition_s >= 2")
    obs, _ = env.reset(seed=seed)
    if obs["actor"].shape != (env.num_envs, 49):
        raise ValueError("Expected 49 actor observations per environment")
    command = env.command_manager.get_term("val")
    robot = env.scene["robot"]
    phases = PHASES[mode]
    if mode == "cycle":
        phases = ((1, True, transition_s), (0, True, 2.0), (-1, False, transition_s), (0, False, 2.0))
    if prehold:
        phases = ((0, False, 4.0),) + phases
    score = torch.zeros(env.num_envs, device=env.device)
    chain = torch.ones_like(score, dtype=torch.bool)
    stages = []
    inputs, labels = [], []
    steps_taken = 0

    for val, stand, seconds in phases:
        target_stand = torch.full_like(chain, stand)
        streak = torch.zeros_like(score)
        peak = torch.zeros_like(score)
        sums = torch.zeros_like(score)
        last_score = torch.zeros_like(score)
        fallen = torch.zeros_like(chain)
        steps = round(seconds / env.step_dt)
        for step in range(steps):
            command.command[:, 0] = val
            state = obs["actor"].clone()
            state[:, -1] = val
            teacher_action = controller.act(state, params)
            if collect and step % 3 == 0:
                # Retain upright endpoint examples even if a preceding phase failed.
                valid = -robot.data.projected_gravity_b[:, 2] > 0.65
                inputs.append(state[valid])
                labels.append(teacher_action[valid])
            action = teacher_action
            if student is not None:
                action = torch.lerp(student(state), teacher_action, mix)
            obs, _, _, _, _ = env.step(action)
            height = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
            fraction = ((height - INIT_ROOT_POSE[2]) / (STAND_ROOT_HEIGHT - INIT_ROOT_POSE[2])).clamp(0, 1)
            progress = fraction if stand else 1.0 - fraction
            settled = endpoint_is_settled(env, progress, target_stand, command.joint_poses)
            streak = torch.where(settled, streak + 1, 0)
            fallen |= (height < 0.025) | (-robot.data.projected_gravity_b[:, 2] < 0.5)
            error = (robot.data.joint_pos - command.joint_poses[int(stand)]).abs()
            tilt = torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1))
            feet_contact = (env.scene["feet_ground_contact"].data.found > 0).reshape(env.num_envs, -1).all(-1)
            plate_contact = (env.scene["standup_plate_ground"].data.found > 0).reshape(env.num_envs, -1).any(-1)
            # This search score guides candidates toward the existing endpoint criteria.
            instant = 2 * progress + 1.5 * torch.exp(-2 * error.amax(-1)) + 1.0 * torch.exp(-3 * tilt)
            instant += 0.4 * feet_contact + 0.3 * (plate_contact != stand) + settled.float()
            upright = (height > 0.025) & (-robot.data.projected_gravity_b[:, 2] > 0.5)
            instant = torch.where(upright, instant, 0.0)
            peak = torch.maximum(peak, instant)
            sums += instant
            if step >= round((seconds - 2) / env.step_dt):
                last_score += instant

        steps_taken += steps
        if not (env.episode_length_buf == steps_taken).all():
            raise RuntimeError("An environment reset during the continuous rollout")
        passed = (streak >= round(2 / env.step_dt)) & ~fallen
        metric = (
            last_score / (2 / env.step_dt) + 0.25 * sums / (seconds / env.step_dt)
            + torch.clamp(streak, max=100.0) / 50.0 - 0.4 * fallen + peak
        )
        score += torch.where(chain, metric, metric * 0.03)
        chain &= passed
        score += 2.0 * chain
        stages.append({
            "pass_count": int(passed.sum().item()),
            "chain": int(chain.sum().item()),
            "median_height_mm": round(1000 * height.median().item(), 1),
            "median_end_worst_deg": round(float(error.amax(-1).median().rad2deg()), 1),
        })
    return score, chain, stages, (inputs, labels)


def search(
    output: Path,
    *,
    mode: str,
    population: int,
    repeats: int,
    generations: int,
    seed: int,
    stance: Mapping[str, float] | None = None,
    prior: Path | None = None,
    device: str = "cuda:0",
) -> list[Path]:
    """Run the seeded population search and save each generation's best teacher."""
    if mode not in PHASES or population < 4 or repeats < 1 or generations < 1:
        raise ValueError("Expected a rollout mode, population >= 4, and positive repeats/generations")
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    env = make_env(population * repeats, seed, stand_start=mode in ("sit", "stand"), device=device)
    saved = []
    try:
        controller = Feedback(env, stance)
        mean = torch.zeros(len(NAMES), device=env.device)
        std = mean.new_tensor(SIGMA)
        if prior is not None:
            prior_params = mean.new_tensor(json.loads(prior.read_text())["params"])
            if prior_params.numel() > len(NAMES) or not torch.isfinite(prior_params).all():
                raise ValueError("Invalid teacher search prior")
            mean[:len(prior_params)] = prior_params
        current = mean.clone()
        for generation in range(generations):
            candidates = mean + torch.randn(population, len(mean), device=env.device) * std
            candidates[0] = current
            candidates[1] = mean
            repeated = candidates.repeat_interleave(repeats, dim=0)
            values, passed, stages, _ = rollout(env, controller, repeated, seed + generation, mode)
            scores = values.reshape(population, -1).mean(-1) + 3 * passed.reshape(population, -1).float().mean(-1)
            indices = torch.topk(scores, max(4, population // 16)).indices
            elites = candidates[indices]
            current = elites[0].clone()
            mean = torch.lerp(mean, elites.mean(0), 0.75)
            std = torch.maximum(torch.lerp(std, elites.std(0), 0.6), mean.new_tensor(SIGMA) * 0.10)
            report = {
                "generation": generation,
                "mode": mode,
                "score": scores[indices[0]].item(),
                "best_passes": passed.reshape(population, -1)[indices[0]].sum().item(),
                "stages": stages,
                "params": current.cpu().tolist(),
                "names": NAMES,
            }
            path = output / f"{mode}-{generation:02d}.json"
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            saved.append(path)
            print("SEARCH", generation, "score", report["score"], "best passes", report["best_passes"], "stages", stages, flush=True)
    finally:
        env.close()
    return saved
