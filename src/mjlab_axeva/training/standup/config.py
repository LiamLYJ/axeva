"""Reproduction parameters for the December 4 stand-up experiment."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class TrainingConfig:
    rise_population: int = 768
    rise_repeats: int = 2
    rise_generations: int = 12
    rise_generation: int = 2
    rise_seed: int = 702
    stand_population: int = 256
    stand_repeats: int = 2
    stand_generations: int = 5
    stand_generation: int = 4
    stand_seed: int = 1822
    teacher_validation_envs: int = 12
    teacher_validation_seed: int = 830
    actor_envs: int = 160
    actor_updates: int = 2500
    actor_rounds: int = 6
    actor_seed: int = 1542
    cold_envs: int = 128
    cold_updates: int = 1800
    cold_rounds: int = 4
    cold_seed: int = 5107
    evaluation_envs: int = 32
    evaluation_seed: int = 2401
    cold_evaluation_seed: int = 2402

    def validate(self) -> None:
        for name, value in vars(self).items():
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
            if not name.endswith(("seed", "generation")) and value == 0:
                raise ValueError(f"{name} must be positive")
        if self.rise_generation >= self.rise_generations:
            raise ValueError("rise_generation must be below rise_generations")
        if self.stand_generation >= self.stand_generations:
            raise ValueError("stand_generation must be below stand_generations")
        if self.actor_rounds > 6 or self.cold_rounds > 4:
            raise ValueError("The recorded schedule supports at most 6 actor and 4 cold rounds")

    def smoke(self) -> "TrainingConfig":
        return replace(
            self, rise_population=8, rise_repeats=1,
            rise_generations=self.rise_generation + 1,
            stand_population=8, stand_repeats=1,
            stand_generations=self.stand_generation + 1,
            teacher_validation_envs=2,
            actor_envs=4, actor_updates=2, actor_rounds=1,
            cold_envs=4, cold_updates=2, cold_rounds=1, evaluation_envs=2,
        )
