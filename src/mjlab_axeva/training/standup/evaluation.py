"""Test the exported network with discrete commands and no intermediate resets."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np
import onnx
import onnxruntime as ort
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab_axeva.robot.standup_robot_cfg import INIT_ROOT_POSE, STAND_ROOT_HEIGHT
from mjlab_axeva.tasks.standup_env_cfg import TASK_ID, endpoint_is_settled


TRANSITION_S = 8.0
REQUIRED_END_HOLD_S = 2.0
ZERO_HOLD_S = 2.0
COLD_INIT_S = 4.0
FORCED_PROTOCOLS = ("commanded_cycle", "cold_init_cycle")
COMMANDED_CYCLE = (
    ("rise", 1, True),
    ("hold_stand", 0, True),
    ("sit", -1, False),
    ("hold_init", 0, False),
)
PROTOCOLS = {
    "direct": (
        ("rise", 1, True),
        ("sit", -1, False),
        ("rise_again", 1, True),
    ),
    "zero_holds": COMMANDED_CYCLE + (
        ("rise_again", 1, True),
        ("hold_stand_again", 0, True),
    ),
    "commanded_cycle": COMMANDED_CYCLE,
    "cold_init_cycle": (("cold_init", 0, False),) + COMMANDED_CYCLE,
}


def evaluate(runtime, protocol, n, seed, device):
    cfg = load_env_cfg(TASK_ID, play=True)
    cfg.seed = seed
    cfg.scene.num_envs = n
    cfg.commands["val"].stand_start_fraction = 0.0
    cfg.auto_reset = False
    cfg.terminations = {}
    env = ManagerBasedRlEnv(cfg, device=device)
    try:
        dt = env.step_dt
        robot = env.scene["robot"]
        term = env.command_manager.get_term("val")
        phases = {}
        chain = torch.ones(n, dtype=torch.bool, device=device)
        installed = term.command[:, 0]
        start = INIT_ROOT_POSE[2]
        height_range = STAND_ROOT_HEIGHT - start
        step_count = 0
        with torch.inference_mode():
            obs, _ = env.reset(seed=seed)
            assert (obs["actor"].shape == (n, 49)
                    and env.action_manager.total_action_dim == 14
                    and not term.starts_standing.any())
            forced = protocol in FORCED_PROTOCOLS
            if forced:
                torch.testing.assert_close(robot.data.joint_pos, term.joint_poses[0].expand(n, -1))
                metadata = runtime.get_modelmeta().custom_metadata_map
                action_term = env.action_manager.get_term("joint_pos")
                assert list(action_term.target_names) == list(robot.joint_names) == metadata["joint_names"].split(",")
                assert list(env.observation_manager.active_terms["actor"]) == metadata["observation_names"].split(",")
                assert action_term.scale == float(metadata["action_scale"]) == 1.0
                np.testing.assert_allclose(action_term.offset[0].cpu().numpy(),
                                           np.fromstring(metadata["default_joint_pos"], sep=","),
                                           atol=0.000501, rtol=0)
            for phase, val, wants_stand in PROTOCOLS[protocol]:
                eligible = chain.clone()
                if val == 0 and not forced:
                    installed[eligible] = 0
                else:
                    installed.fill_(val)
                duration = ZERO_HOLD_S if val == 0 else TRANSITION_S
                if phase == "cold_init":
                    duration = COLD_INIT_S
                steps = round(duration / dt)
                required_streak = round(REQUIRED_END_HOLD_S / dt)
                if val == 0 and phase != "cold_init":
                    required_streak = steps
                target_stand = torch.full_like(chain, wants_stand)
                streak = torch.zeros(n, dtype=torch.long, device=device)
                fallen = torch.zeros_like(chain)
                max_height = torch.full((n,), -torch.inf, device=device)

                for _ in range(steps):
                    if forced:
                        installed.fill_(val)
                    obs["actor"][:, 48].copy_(installed)
                    input_data = np.ascontiguousarray(obs["actor"].cpu().numpy(), dtype=np.float32)
                    if not np.isfinite(input_data).all():
                        raise ValueError("non-finite actor observation during evaluation")
                    if forced and not np.all(input_data[:, -1] == val):
                        raise RuntimeError(f"{phase}: ONNX input did not receive command {val}")
                    action = np.concatenate([
                        runtime.run(["actions"], {"obs": sample[None, :]})[0] for sample in input_data
                    ])
                    if not np.isfinite(action).all():
                        raise ValueError("non-finite action during evaluation")
                    obs, _, terminated, truncated, _ = env.step(torch.from_numpy(action))
                    assert not (terminated | truncated).any()
                    data = robot.data
                    height = data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
                    max_height = torch.maximum(max_height, height)
                    height_fraction = ((height - start) / height_range).clamp(0, 1)
                    progress = height_fraction if wants_stand else 1.0 - height_fraction
                    steady = endpoint_is_settled(env, progress, target_stand, term.joint_poses)
                    streak = torch.where(steady, streak + 1, 0)
                    fallen |= (height < 0.025) | (-data.projected_gravity_b[:, 2] < 0.5)

                step_count += steps
                assert (env.episode_length_buf == step_count).all(), "episode reset detected"
                success = (streak >= required_streak) & ~fallen
                if val == 0 and not forced:
                    success &= eligible
                chain &= success
                errors = (data.joint_pos - term.joint_poses[int(wants_stand)]).abs()
                worst_error, worst_joint = errors.max(dim=-1)
                support = (env.scene["standup_plate_ground"].data.found > 0).reshape(n, -1).any(-1)
                feet = env.scene["feet_ground_contact"].data.found
                both_feet = (feet > 0).reshape(n, -1).all(-1)
                head = robot.joint_names.index("head_yaw")
                results = []
                for i in range(n):
                    passed = bool(success[i].item())
                    valid = bool(eligible[i].item())
                    hold_s = streak[i].item() * dt
                    results.append({
                        "eligible": valid,
                        "passed": passed,
                        "settle_s": (steps - streak[i].item() + 1) * dt if passed and val != 0 else None,
                        "ending_hold_s": hold_s,
                        "final_height_mm": height[i].item() * 1000.0,
                        "max_height_mm": max_height[i].item() * 1000.0,
                        "worst_joint_error_deg": float(np.degrees(worst_error[i].item())),
                        "worst_joint": robot.joint_names[worst_joint[i].item()],
                        "plate_contact": bool(support[i].item()),
                        "both_soles_contact": bool(both_feet[i].item()),
                        "head_yaw_deg": float(np.degrees(data.joint_pos[i, head].item())),
                        "fallen": bool(fallen[i].item()),
                    })
                phases[phase] = results
                qualified = [row for row in results if row["eligible"] and row["passed"]]
                times = [row["settle_s"] for row in qualified if row["settle_s"] is not None]
                print(f"RESULT {protocol} {phase} held {len(qualified)}/{eligible.sum().item()} eligible "
                      f"({success.sum().item()}/{n} individually), median settle "
                      f"{median(times) if times else None} s", flush=True)
        print(f"RESULT {protocol} complete cycles {chain.sum().item()}/{n} in {step_count} steps, no resets",
              flush=True)
        return {"dt_s": dt, "steps": step_count, "complete_cycles": int(chain.sum().item()), "phases": phases}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--protocol", choices=tuple(PROTOCOLS),
                        help="commanded_cycle sends +1, 0, -1, 0 to all trials. cold_init_cycle first holds init for 4 s.")
    args = parser.parse_args()
    onnx.checker.check_model(args.onnx)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    runtime = ort.InferenceSession(str(args.onnx), sess_options=options, providers=["CPUExecutionProvider"])
    assert (runtime.get_inputs()[0].name, runtime.get_inputs()[0].shape) == ("obs", [1, 49])
    assert (runtime.get_outputs()[0].name, runtime.get_outputs()[0].shape) == ("actions", [1, 14])
    assert runtime.get_modelmeta().custom_metadata_map["command_names"] == "val"
    result = {
        "model": args.onnx.name,
        "model_sha256": hashlib.sha256(args.onnx.read_bytes()).hexdigest(),
        "seed": args.seed,
        "trials_per_protocol": args.num_envs,
        "transition_s": TRANSITION_S,
        "required_final_hold_s": REQUIRED_END_HOLD_S,
        "zero_hold_s": ZERO_HOLD_S,
        "cold_init_s": COLD_INIT_S,
        "protocols": {
            protocol: evaluate(runtime, protocol, args.num_envs, args.seed + index, args.device)
            for index, protocol in enumerate((args.protocol,) if args.protocol else ("direct", "zero_holds"))
        },
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.protocol in FORCED_PROTOCOLS and result["protocols"][args.protocol]["complete_cycles"] != args.num_envs:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
