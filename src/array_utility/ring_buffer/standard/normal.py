from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import NumericArray

from .base import BaseStandardRingBuffer


@dataclass
class RingBuffer(BaseStandardRingBuffer):
    @property
    @override
    def mean(self) -> NumericArray:
        """
        Get the mean of the buffer.

        Returns
        -------
        NumericArray
            The arithmetic mean of the buffer with shape (*feature_shape).
        """
        return np.mean(self.value, axis=0)
