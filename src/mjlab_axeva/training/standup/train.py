"""Generate teachers, train the 49-input actor, and validate its exported ONNX."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import subprocess
import sys

from .config import TrainingConfig


def write_json(path: Path, data: dict | list) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def select_round(rows: list[dict], *, cold: bool, smoke: bool = False) -> int:
    """Choose the latest complete development round before any held-out tests."""
    required = ("cycle", "cold_init", "cold_cycle") if cold else ("cycle",)
    eligible = [row for row in rows if all(row[key] == row["n"] for key in required)]
    if not eligible:
        if not smoke:
            raise RuntimeError("No training round passed all development trials")
        return max(rows, key=lambda row: (sum(row[key] for key in required), row["round"]))["round"]
    return eligible[-1]["round"]


def freeze_candidate(source: Path, destination: Path, rows: list[dict], *, cold: bool, smoke: bool) -> Path:
    import onnx

    selected = select_round(rows, cold=cold, smoke=smoke)
    model = source / f"round_{selected}.onnx"
    checkpoint = source / f"model_{selected}.pt"
    graph = onnx.load(model)
    onnx.checker.check_model(graph)
    shapes = [[d.dim_value for d in item.type.tensor_type.shape.dim]
              for item in (*graph.graph.input, *graph.graph.output)]
    if shapes != [[1, 49], [1, 14]]:
        raise ValueError(f"Unexpected ONNX shapes {shapes}")
    destination.mkdir()
    shutil.copyfile(model, destination / "policy.onnx")
    shutil.copyfile(checkpoint, destination / "model.pt")
    write_json(destination / "selection.json", {
        "selected_round": selected,
        "rule": "latest round passing every required development trial",
        "smoke_only": smoke,
        "cold": cold,
        "development": rows,
        "selected_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    })
    return destination / "model.pt"


def record_source(output: Path) -> dict:
    package = Path(__file__).resolve().parents[2]
    root = package.parents[1]
    files = [*package.rglob("*.py"), *package.rglob("*.json"), *package.rglob("*.xml")]
    files += list((package / "robot/axeva/assets").glob("*.stl"))
    files += [root / name for name in ("pyproject.toml", "uv.lock") if (root / name).is_file()]
    hashes = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted(files)}
    write_json(output / "source-files.json", hashes)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    commit = git.stdout.strip() if git.returncode == 0 else None
    if commit:
        patch = subprocess.run(["git", "diff", "--binary", "HEAD"], cwd=root, capture_output=True, check=True)
        (output / "source.patch").write_bytes(patch.stdout)
    return {"git_commit": commit, "source_root": str(root),
            "versions": {name: version(name) for name in
                         ("mjlab-axeva", "mujoco", "mujoco-warp", "warp-lang", "torch", "onnxruntime", "scipy")}}


def validate_teacher(candidates: list[Path], preferred: int, stance: dict,
                     report_path: Path, num_envs: int, seed: int, *,
                     cold_stand: bool, smoke: bool, device: str) -> Path:
    """Recheck the recorded teacher first, then generated alternatives in generation order."""
    import torch

    from .learning import collect_cold
    from .teacher import Feedback, make_env, rollout

    torch.manual_seed(seed)
    env = make_env(num_envs, seed, device=device)
    reports = []
    order = [preferred, *(i for i in range(len(candidates)) if i != preferred)]
    try:
        teacher = Feedback(env, stance)
        for index in order:
            candidate = candidates[index]
            parameters = torch.tensor(json.loads(candidate.read_text())["params"],
                                      device=device).expand(num_envs, -1)
            if cold_stand:
                _, _, count = collect_cold(
                    env, teacher, parameters, lambda state: teacher.act(state, parameters),
                    seed, mixture=1.0, stand=True, save=False,
                )
                phases = []
            else:
                _, passed, phases, _ = rollout(
                    env, teacher, parameters, seed, "cycle", transition_s=8.0,
                )
                count = int(passed.sum())
            reports.append(dict(candidate=candidate.name, passed=count, n=num_envs, phases=phases))
            write_json(report_path, dict(seed=seed, trials=reports, smoke_only=smoke))
            print("TEACHER_VALIDATION", candidate.name, count, num_envs, flush=True)
            if count == num_envs or smoke:
                write_json(report_path, dict(seed=seed, trials=reports, selected=candidate.name,
                                             smoke_only=smoke))
                return candidate
        raise RuntimeError(f"No generated teacher passed all {num_envs} development trials")
    finally:
        env.close()


def run(output: Path, config: TrainingConfig, *, smoke: bool, device: str) -> None:
    import torch

    from .learning import train_actor, train_cold
    from .stance import generate_stance
    from .teacher import search

    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("Stand-up training requires an NVIDIA CUDA device")
    config.validate()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", asdict(config))
    manifest = {"status": "running", "smoke_only": smoke, "device": device}
    stage = "source_record"
    try:
        write_json(output / "run.json", manifest)
        manifest.update(gpu=torch.cuda.get_device_name(torch.device(device)), **record_source(output))
        stage = "stance"
        stance_path = output / "standing-target.json"
        generate_stance(stance_path)
        stance = json.loads(stance_path.read_text())["joint_pos_rad"]["stand"]
        stage = "rise_search"
        print(f"STAGE {stage}", flush=True)
        candidates = search(
            output / "rise", mode="rise", population=config.rise_population,
            repeats=config.rise_repeats, generations=config.rise_generations,
            seed=config.rise_seed, stance=stance, device=device,
        )
        stage = "teacher_validation"
        teacher_path = validate_teacher(
            candidates, config.rise_generation, stance, output / "teacher-validation.json",
            config.teacher_validation_envs, config.teacher_validation_seed,
            cold_stand=False, smoke=smoke, device=device,
        )
        stage = "actor"
        print(f"STAGE {stage}", flush=True)
        base_rows = train_actor(
            teacher_path, stance_path, output / "actor", num_envs=config.actor_envs,
            updates=config.actor_updates, seed=config.actor_seed,
            rounds=config.actor_rounds, device=device,
        )
        checkpoint = freeze_candidate(output / "actor", output / "selected", base_rows,
                                      cold=False, smoke=smoke)
        stage = "stand_search"
        print(f"STAGE {stage}", flush=True)
        candidates = search(
            output / "cold-stand", mode="stand", population=config.stand_population,
            repeats=config.stand_repeats, generations=config.stand_generations,
            seed=config.stand_seed, stance=stance, device=device,
        )
        stage = "stand_teacher_validation"
        stand_teacher = validate_teacher(
            candidates, config.stand_generation, stance, output / "stand-teacher-validation.json",
            config.teacher_validation_envs, config.teacher_validation_seed + 1,
            cold_stand=True, smoke=smoke, device=device,
        )
        stage = "cold_actor"
        print(f"STAGE {stage}", flush=True)
        cold_rows = train_cold(
            checkpoint, teacher_path, stand_teacher, stance_path,
            output / "cold-actor", num_envs=config.cold_envs, updates=config.cold_updates,
            seed=config.cold_seed, rounds=config.cold_rounds, device=device,
        )
        final_dir = output / ("smoke-candidate" if smoke else "final")
        freeze_candidate(output / "cold-actor", final_dir, cold_rows, cold=True, smoke=smoke)
        stage = "onnx_acceptance"
        print(f"STAGE {stage}", flush=True)
        accepted = True
        for protocol, seed in (("commanded_cycle", config.evaluation_seed),
                               ("cold_init_cycle", config.cold_evaluation_seed)):
            report_path = final_dir / f"{protocol}.json"
            command = [sys.executable, "-m", "mjlab_axeva.training.standup.evaluation",
                       str(final_dir / "policy.onnx"), str(report_path), "--protocol", protocol,
                       "--device", device, "--num-envs", str(config.evaluation_envs), "--seed", str(seed)]
            result = subprocess.run(command, check=False)
            # Smoke tolerates a failed policy, but still requires a complete valid report.
            report = json.loads(report_path.read_text())
            complete = report["protocols"][protocol]["complete_cycles"] == config.evaluation_envs
            if result.returncode not in (0, 1):
                raise RuntimeError(f"{protocol} evaluator failed with {result.returncode}")
            accepted &= result.returncode == 0 and complete
        if not smoke and not accepted:
            raise RuntimeError("Exported ONNX failed held-out continuous-cycle acceptance")
        manifest.update(status="smoke_completed" if smoke else "accepted", accepted=accepted,
                        model=str((final_dir / "policy.onnx").relative_to(output)))
        print(f"RESULT {manifest['status']} {final_dir / 'policy.onnx'}", flush=True)
    except Exception as error:
        manifest.update(status="failed", stage=stage, error=str(error))
        raise
    finally:
        write_json(output / "run.json", manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--config", type=Path, help="JSON overrides for recorded training parameters")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true", help="Exercise every stage with small workloads")
    args = parser.parse_args()
    overrides = json.loads(args.config.read_text()) if args.config else {}
    config = TrainingConfig(**overrides)
    if args.smoke:
        config = config.smoke()
    run(args.output.resolve(), config, smoke=args.smoke, device=args.device)


if __name__ == "__main__":
    main()
