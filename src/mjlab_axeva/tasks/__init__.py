"""Axeva task registration.

Imported by mjlab at startup through the ``mjlab.tasks`` entry point declared
in pyproject.toml (same mechanism as mjlab_microduck), which makes the task
show up in ``uv run list-envs`` and trainable via ``uv run train``.
"""

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from mjlab_axeva.tasks.velocity_env_cfg import (
    AxevaVelocityRlCfg,
    make_axeva_velocity_env_cfg,
)

from mjlab_axeva.tasks.standup_env_cfg import (
    TASK_ID as STANDUP_TASK_ID,
    AxevaStandupRlCfg,
    make_axeva_standup_env_cfg,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-Axeva",
    env_cfg=make_axeva_velocity_env_cfg(),
    play_env_cfg=make_axeva_velocity_env_cfg(play=True),
    rl_cfg=AxevaVelocityRlCfg,
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id=STANDUP_TASK_ID,
    env_cfg=make_axeva_standup_env_cfg(),
    play_env_cfg=make_axeva_standup_env_cfg(play=True),
    rl_cfg=AxevaStandupRlCfg,
    runner_cls=VelocityOnPolicyRunner,
)
