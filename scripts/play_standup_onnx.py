"""Play the Axeva init/stand ONNX with live commands in Viser or native MuJoCo."""

import argparse
from pathlib import Path

import mujoco
import onnxruntime as ort
import torch
import viser
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer
from mjlab.viewer.base import ViewerAction
from mjlab.viewer.native.keys import KEY_DOWN, KEY_LEFT, KEY_UP
from tensordict import TensorDict

from mjlab_axeva.tasks.standup_env_cfg import TASK_ID, TransitionCommand


class StandupNativeViewer(NativeMujocoViewer):
    """Apply arrow-key commands on the simulation thread."""

    val = 0

    def _safe_key_callback(self, key: int) -> None:
        values = {KEY_UP: 1, KEY_LEFT: 0, KEY_DOWN: -1}
        if key in values:
            self.request_action("SET_VAL", values[key])
        else:
            super()._safe_key_callback(key)

    def _handle_custom_action(self, action, payload) -> bool:
        if action == ViewerAction.CUSTOM and payload in (-1, 0, 1):
            self.val = int(payload)
            if self.get_status().paused:
                self.resume()
            return True
        return super()._handle_custom_action(action, payload)

    def reset_environment(self) -> None:
        super().reset_environment()
        self.val = 0
        self.pause()

    def setup(self) -> None:
        super().setup()
        with self.viewer.lock():
            self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_SCLINERTIA] = 0
            self.viewer.opt.frame = mujoco.mjtFrame.mjFRAME_NONE
        print("Native ONNX viewer ready. Up: stand, Left: hold, Down: sit.", flush=True)

    def _set_status_overlay(self, viewer) -> None:
        status = self.get_status()
        env = self.env.unwrapped
        height = env.scene["robot"].data.root_link_pos_w[0, 2] - env.scene.env_origins[0, 2]
        viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                          "ONNX command\nBase height\nSimulation\nUp / Left / Down",
                          f"val = {self.val:+d}\n{height.item()*1000:.1f} mm\n"
                          f"{'Paused' if status.paused else 'Running'}\nStand / Hold / Sit"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("--viewer", choices=("viser", "native"), default="viser",
                        help="Use mjpython for the native viewer on macOS.")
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
    if args.viewer == "native":
        cfg.viewer.origin_type = cfg.viewer.OriginType.WORLD
        cfg.viewer.lookat = (0.0, 0.0, 0.126)
        cfg.viewer.distance = 0.58
        cfg.viewer.elevation = -12.0
        cfg.viewer.azimuth = 135.0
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

        wrapped = RslRlVecEnvWrapper(env)
        if args.viewer == "native":
            def native_policy(obs: TensorDict) -> torch.Tensor:
                term.command[0, 0] = native.val
                return policy(obs)

            native = StandupNativeViewer(wrapped, native_policy)
            native.pause()
            native.run()
            return

        server = viser.ViserServer(host="127.0.0.1", port=args.port, label="Axeva · init / stand")
        try:
            server.initial_camera.position = (0.34, -0.30, 0.20)
            server.initial_camera.look_at = (0.0, 0.0, 0.08)
            viewer = ViserPlayViewer(wrapped, policy, viser_server=server)
            viewer.pause()
            print(f"Axeva command viewer http://127.0.0.1:{server.get_port()}/", flush=True)
            viewer.run()
        finally:
            server.stop()
    finally:
        env.close()


if __name__ == "__main__":
    main()
