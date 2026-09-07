"""POPGym observability metadata, independent of Gymnasium."""

from enum import IntEnum

OBS = "obs"
STATE = "state"


class Observability(IntEnum):
    PARTIAL = 0
    FULL_IN_INFO_DICT = 1
    FULL = 2
    FULL_AND_PARTIAL = 3
