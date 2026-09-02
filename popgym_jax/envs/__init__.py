"""Collection and registration metadata for all POPGym JAX environments."""

from popgym_jax.envs.autoencode import (
    Autoencode,
    AutoencodeEasy,
    AutoencodeHard,
    AutoencodeMedium,
)
from popgym_jax.envs.battleship import (
    Battleship,
    BattleshipEasy,
    BattleshipHard,
    BattleshipMedium,
)
from popgym_jax.envs.concentration import (
    Concentration,
    ConcentrationEasy,
    ConcentrationHard,
    ConcentrationMedium,
)
from popgym_jax.envs.count_recall import (
    CountRecall,
    CountRecallEasy,
    CountRecallHard,
    CountRecallMedium,
)
from popgym_jax.envs.higher_lower import (
    HigherLower,
    HigherLowerEasy,
    HigherLowerHard,
    HigherLowerMedium,
)
from popgym_jax.envs.labyrinth_escape import (
    LabyrinthEscape,
    LabyrinthEscapeEasy,
    LabyrinthEscapeHard,
    LabyrinthEscapeMedium,
)
from popgym_jax.envs.labyrinth_explore import (
    LabyrinthExplore,
    LabyrinthExploreEasy,
    LabyrinthExploreHard,
    LabyrinthExploreMedium,
)
from popgym_jax.envs.minesweeper import (
    MineSweeper,
    MineSweeperEasy,
    MineSweeperHard,
    MineSweeperMedium,
)
from popgym_jax.envs.multiarmed_bandit import (
    MultiarmedBandit,
    MultiarmedBanditEasy,
    MultiarmedBanditHard,
    MultiarmedBanditMedium,
)
from popgym_jax.envs.noisy_position_only_cartpole import (
    NoisyPositionOnlyCartPole,
    NoisyPositionOnlyCartPoleEasy,
    NoisyPositionOnlyCartPoleHard,
    NoisyPositionOnlyCartPoleMedium,
)
from popgym_jax.envs.noisy_position_only_pendulum import (
    NoisyPositionOnlyPendulum,
    NoisyPositionOnlyPendulumEasy,
    NoisyPositionOnlyPendulumHard,
    NoisyPositionOnlyPendulumMedium,
)
from popgym_jax.envs.position_only_cartpole import (
    PositionOnlyCartPole,
    PositionOnlyCartPoleEasy,
    PositionOnlyCartPoleHard,
    PositionOnlyCartPoleMedium,
)
from popgym_jax.envs.position_only_pendulum import (
    PositionOnlyPendulum,
    PositionOnlyPendulumEasy,
    PositionOnlyPendulumHard,
    PositionOnlyPendulumMedium,
)
from popgym_jax.envs.repeat_first import (
    RepeatFirst,
    RepeatFirstEasy,
    RepeatFirstHard,
    RepeatFirstMedium,
)
from popgym_jax.envs.repeat_previous import (
    RepeatPrevious,
    RepeatPreviousEasy,
    RepeatPreviousHard,
    RepeatPreviousMedium,
)
from popgym_jax.envs.velocity_only_cartpole import (
    VelocityOnlyCartPole,
    VelocityOnlyCartPoleEasy,
    VelocityOnlyCartPoleHard,
    VelocityOnlyCartPoleMedium,
)


def _group(*env_classes: type) -> dict[type, dict[str, str]]:
    """Build registration metadata using class names as canonical IDs."""

    return {env_cls: {"id": env_cls.__name__} for env_cls in env_classes}


DIAGNOSTIC = _group(Autoencode, RepeatPrevious, RepeatFirst, CountRecall)
DIAGNOSTIC_EASY = _group(
    AutoencodeEasy, RepeatPreviousEasy, RepeatFirstEasy, CountRecallEasy
)
DIAGNOSTIC_MEDIUM = _group(
    AutoencodeMedium, RepeatPreviousMedium, RepeatFirstMedium, CountRecallMedium
)
DIAGNOSTIC_HARD = _group(
    AutoencodeHard, RepeatPreviousHard, RepeatFirstHard, CountRecallHard
)
ALL_DIAGNOSTIC = {**DIAGNOSTIC_EASY, **DIAGNOSTIC_MEDIUM, **DIAGNOSTIC_HARD}

CONTROL = _group(
    PositionOnlyCartPole, PositionOnlyPendulum, VelocityOnlyCartPole
)
CONTROL_EASY = _group(
    PositionOnlyCartPoleEasy,
    PositionOnlyPendulumEasy,
    VelocityOnlyCartPoleEasy,
)
CONTROL_MEDIUM = _group(
    PositionOnlyCartPoleMedium,
    PositionOnlyPendulumMedium,
    VelocityOnlyCartPoleMedium,
)
CONTROL_HARD = _group(
    PositionOnlyCartPoleHard,
    PositionOnlyPendulumHard,
    VelocityOnlyCartPoleHard,
)
ALL_CONTROL = {**CONTROL_EASY, **CONTROL_MEDIUM, **CONTROL_HARD}

NOISY = _group(
    NoisyPositionOnlyCartPole, NoisyPositionOnlyPendulum, MultiarmedBandit
)
NOISY_EASY = _group(
    NoisyPositionOnlyCartPoleEasy,
    NoisyPositionOnlyPendulumEasy,
    MultiarmedBanditEasy,
)
NOISY_MEDIUM = _group(
    NoisyPositionOnlyCartPoleMedium,
    NoisyPositionOnlyPendulumMedium,
    MultiarmedBanditMedium,
)
NOISY_HARD = _group(
    NoisyPositionOnlyCartPoleHard,
    NoisyPositionOnlyPendulumHard,
    MultiarmedBanditHard,
)
ALL_NOISY = {**NOISY_EASY, **NOISY_MEDIUM, **NOISY_HARD}

GAME = _group(HigherLower, Battleship, Concentration, MineSweeper)
GAME_EASY = _group(
    HigherLowerEasy, BattleshipEasy, ConcentrationEasy, MineSweeperEasy
)
GAME_MEDIUM = _group(
    HigherLowerMedium, BattleshipMedium, ConcentrationMedium, MineSweeperMedium
)
GAME_HARD = _group(
    HigherLowerHard, BattleshipHard, ConcentrationHard, MineSweeperHard
)
ALL_GAME = {**GAME_EASY, **GAME_MEDIUM, **GAME_HARD}

NAVIGATION = _group(LabyrinthExplore, LabyrinthEscape)
NAVIGATION_EASY = _group(LabyrinthExploreEasy, LabyrinthEscapeEasy)
NAVIGATION_MEDIUM = _group(LabyrinthExploreMedium, LabyrinthEscapeMedium)
NAVIGATION_HARD = _group(LabyrinthExploreHard, LabyrinthEscapeHard)
ALL_NAVIGATION = {**NAVIGATION_EASY, **NAVIGATION_MEDIUM, **NAVIGATION_HARD}

ALL_BASE = {**DIAGNOSTIC, **CONTROL, **NOISY, **GAME, **NAVIGATION}
ALL_EASY = {
    **DIAGNOSTIC_EASY,
    **CONTROL_EASY,
    **NOISY_EASY,
    **GAME_EASY,
    **NAVIGATION_EASY,
}
ALL_MEDIUM = {
    **DIAGNOSTIC_MEDIUM,
    **CONTROL_MEDIUM,
    **NOISY_MEDIUM,
    **GAME_MEDIUM,
    **NAVIGATION_MEDIUM,
}
ALL_HARD = {
    **DIAGNOSTIC_HARD,
    **CONTROL_HARD,
    **NOISY_HARD,
    **GAME_HARD,
    **NAVIGATION_HARD,
}
ALL = {**ALL_EASY, **ALL_MEDIUM, **ALL_HARD}

# Reverse lookup used by the convenience ``popgym_jax.make(name)`` API.
ENV_REGISTRY = {metadata["id"]: env_cls for env_cls, metadata in ALL.items()}

__all__ = [name for name in globals() if not name.startswith("_")]
