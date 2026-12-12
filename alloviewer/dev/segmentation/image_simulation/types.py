"""Declare the random generator and parameter range types used by the simulator."""
from typing import Union

import numpy as np

RNG = np.random.Generator
NumOrRange = Union[int, float, tuple[float, float], tuple[int, int]]
ChannelRange = tuple[tuple[float, float], tuple[float, float], tuple[float, float]]

