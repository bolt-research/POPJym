"""POPJym environment classes and registration groups."""

from popjym.envs.autoencode import (
    Autoencode,
    AutoencodeEasy,
    AutoencodeHard,
    AutoencodeMedium,
)
from popjym.envs.battleship import (
    Battleship,
    BattleshipEasy,
    BattleshipHard,
    BattleshipMedium,
)
from popjym.envs.concentration import (
    Concentration,
    ConcentrationEasy,
    ConcentrationHard,
    ConcentrationMedium,
)
from popjym.envs.count_recall import (
    CountRecall,
    CountRecallEasy,
    CountRecallHard,
    CountRecallMedium,
)
from popjym.envs.higher_lower import (
    HigherLower,
    HigherLowerEasy,
    HigherLowerHard,
    HigherLowerMedium,
)
from popjym.envs.labyrinth_escape import (
    LabyrinthEscape,
    LabyrinthEscapeEasy,
    LabyrinthEscapeHard,
    LabyrinthEscapeMedium,
)
from popjym.envs.labyrinth_explore import (
    LabyrinthExplore,
    LabyrinthExploreEasy,
    LabyrinthExploreHard,
    LabyrinthExploreMedium,
)
from popjym.envs.minesweeper import (
    MineSweeper,
    MineSweeperEasy,
    MineSweeperHard,
    MineSweeperMedium,
)
from popjym.envs.multiarmed_bandit import (
    MultiarmedBandit,
    MultiarmedBanditEasy,
    MultiarmedBanditHard,
    MultiarmedBanditMedium,
)
from popjym.envs.noisy_position_only_cartpole import (
    NoisyPositionOnlyCartPole,
    NoisyPositionOnlyCartPoleEasy,
    NoisyPositionOnlyCartPoleHard,
    NoisyPositionOnlyCartPoleMedium,
)
from popjym.envs.noisy_position_only_pendulum import (
    NoisyPositionOnlyPendulum,
    NoisyPositionOnlyPendulumEasy,
    NoisyPositionOnlyPendulumHard,
    NoisyPositionOnlyPendulumMedium,
)
from popjym.envs.position_only_cartpole import (
    PositionOnlyCartPole,
    PositionOnlyCartPoleEasy,
    PositionOnlyCartPoleHard,
    PositionOnlyCartPoleMedium,
)
from popjym.envs.position_only_pendulum import (
    PositionOnlyPendulum,
    PositionOnlyPendulumEasy,
    PositionOnlyPendulumHard,
    PositionOnlyPendulumMedium,
)
from popjym.envs.repeat_first import (
    RepeatFirst,
    RepeatFirstEasy,
    RepeatFirstHard,
    RepeatFirstMedium,
)
from popjym.envs.repeat_previous import (
    RepeatPrevious,
    RepeatPreviousEasy,
    RepeatPreviousHard,
    RepeatPreviousMedium,
)
from popjym.envs.velocity_only_cartpole import (
    VelocityOnlyCartPole,
    VelocityOnlyCartPoleEasy,
    VelocityOnlyCartPoleHard,
    VelocityOnlyCartPoleMedium,
)


DIAGNOSTIC = (Autoencode, RepeatPrevious, RepeatFirst, CountRecall)
DIAGNOSTIC_EASY = (
    AutoencodeEasy, RepeatPreviousEasy, RepeatFirstEasy, CountRecallEasy
)
DIAGNOSTIC_MEDIUM = (
    AutoencodeMedium, RepeatPreviousMedium, RepeatFirstMedium, CountRecallMedium
)
DIAGNOSTIC_HARD = (
    AutoencodeHard, RepeatPreviousHard, RepeatFirstHard, CountRecallHard
)
ALL_DIAGNOSTIC = (*DIAGNOSTIC_EASY, *DIAGNOSTIC_MEDIUM, *DIAGNOSTIC_HARD)

CONTROL = (
    PositionOnlyCartPole, PositionOnlyPendulum, VelocityOnlyCartPole
)
CONTROL_EASY = (
    PositionOnlyCartPoleEasy,
    PositionOnlyPendulumEasy,
    VelocityOnlyCartPoleEasy,
)
CONTROL_MEDIUM = (
    PositionOnlyCartPoleMedium,
    PositionOnlyPendulumMedium,
    VelocityOnlyCartPoleMedium,
)
CONTROL_HARD = (
    PositionOnlyCartPoleHard,
    PositionOnlyPendulumHard,
    VelocityOnlyCartPoleHard,
)
ALL_CONTROL = (*CONTROL_EASY, *CONTROL_MEDIUM, *CONTROL_HARD)

NOISY = (
    NoisyPositionOnlyCartPole, NoisyPositionOnlyPendulum, MultiarmedBandit
)
NOISY_EASY = (
    NoisyPositionOnlyCartPoleEasy,
    NoisyPositionOnlyPendulumEasy,
    MultiarmedBanditEasy,
)
NOISY_MEDIUM = (
    NoisyPositionOnlyCartPoleMedium,
    NoisyPositionOnlyPendulumMedium,
    MultiarmedBanditMedium,
)
NOISY_HARD = (
    NoisyPositionOnlyCartPoleHard,
    NoisyPositionOnlyPendulumHard,
    MultiarmedBanditHard,
)
ALL_NOISY = (*NOISY_EASY, *NOISY_MEDIUM, *NOISY_HARD)

GAME = (HigherLower, Battleship, Concentration, MineSweeper)
GAME_EASY = (
    HigherLowerEasy, BattleshipEasy, ConcentrationEasy, MineSweeperEasy
)
GAME_MEDIUM = (
    HigherLowerMedium, BattleshipMedium, ConcentrationMedium, MineSweeperMedium
)
GAME_HARD = (
    HigherLowerHard, BattleshipHard, ConcentrationHard, MineSweeperHard
)
ALL_GAME = (*GAME_EASY, *GAME_MEDIUM, *GAME_HARD)

NAVIGATION = (LabyrinthExplore, LabyrinthEscape)
NAVIGATION_EASY = (LabyrinthExploreEasy, LabyrinthEscapeEasy)
NAVIGATION_MEDIUM = (LabyrinthExploreMedium, LabyrinthEscapeMedium)
NAVIGATION_HARD = (LabyrinthExploreHard, LabyrinthEscapeHard)
ALL_NAVIGATION = (*NAVIGATION_EASY, *NAVIGATION_MEDIUM, *NAVIGATION_HARD)

ALL_BASE = (*DIAGNOSTIC, *CONTROL, *NOISY, *GAME, *NAVIGATION)
ALL_EASY = (
    *DIAGNOSTIC_EASY,
    *CONTROL_EASY,
    *NOISY_EASY,
    *GAME_EASY,
    *NAVIGATION_EASY,
)
ALL_MEDIUM = (
    *DIAGNOSTIC_MEDIUM,
    *CONTROL_MEDIUM,
    *NOISY_MEDIUM,
    *GAME_MEDIUM,
    *NAVIGATION_MEDIUM,
)
ALL_HARD = (
    *DIAGNOSTIC_HARD,
    *CONTROL_HARD,
    *NOISY_HARD,
    *GAME_HARD,
    *NAVIGATION_HARD,
)
ALL = (*ALL_EASY, *ALL_MEDIUM, *ALL_HARD)

__all__ = [name for name in globals() if not name.startswith("_")]
