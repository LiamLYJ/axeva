"""Play the Axeva init/stand ONNX in Viser with a typed, live val command."""

import argparse
from pathlib import Path

import onnxruntime as ort
import torch
import viser
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.viewer import ViserPlayViewer
from tensordict import TensorDict

from mjlab_axeva.tasks.standup_env_cfg import TASK_ID, TransitionCommand


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--seed", type=int, default=137)
    args = parser.parse_args()

    torch.set_num_threads(1)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(args.onnx), sess_options=options, providers=["CPUExecutionProvider"],
    )
    (model_input,) = session.get_inputs()
    (model_output,) = session.get_outputs()
    if (
        model_input.shape != [1, 49]
        or model_output.shape != [1, 14]
        or session.get_modelmeta().custom_metadata_map.get("command_names") != "val"
    ):
        parser.error("expected the Axeva 49→14 transition ONNX with the val command")

    cfg = load_env_cfg(TASK_ID, play=True)
    cfg.seed = args.seed
    cfg.scene.num_envs = 1
    cfg.commands["val"].stand_start_fraction = 0.0
    cfg.terminations = {}
    cfg.auto_reset = False
    env = ManagerBasedRlEnv(cfg, device="cpu")

    try:
        term = env.command_manager.get_term("val")
        assert isinstance(term, TransitionCommand)

        def policy(obs: TensorDict) -> torch.Tensor:
            term.apply_viewer_command()
            actor = obs["actor"]
            actor[:, -1] = term.command[:, 0]
            (action,) = session.run([model_output.name], {model_input.name: actor.numpy()})
            return torch.from_numpy(action)

        server = viser.ViserServer(host="127.0.0.1", port=args.port, label="Axeva · init / stand")
        try:
            server.initial_camera.position = (0.34, -0.30, 0.20)
            server.initial_camera.look_at = (0.0, 0.0, 0.08)
            viewer = ViserPlayViewer(RslRlVecEnvWrapper(env), policy, viser_server=server)
            viewer.pause()
            print(f"Axeva command viewer http://127.0.0.1:{server.get_port()}/", flush=True)
            viewer.run()
        finally:
            server.stop()
    finally:
        env.close()


if __name__ == "__main__":
    main()
