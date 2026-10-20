"""Rescuer task registration.

Imported by mjlab at startup through the ``mjlab.tasks`` entry point declared
in pyproject.toml (same mechanism as mjlab_microduck), which makes the task
show up in ``uv run list-envs`` and trainable via ``uv run train``.
"""

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from mjlab_rescuer.tasks.flat_env_cfg import (
    RescuerRlCfg,
    make_rescuer_flat_env_cfg,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-Rescuer",
    env_cfg=make_rescuer_flat_env_cfg(),
    play_env_cfg=make_rescuer_flat_env_cfg(play=True),
    rl_cfg=RescuerRlCfg,
    runner_cls=VelocityOnPolicyRunner,
)
