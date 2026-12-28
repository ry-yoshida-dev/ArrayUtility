from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

import numpy as np
from array_type import NumericArray

from .base import BaseAveragingRingBuffer


@dataclass
class AveragingRingBuffer(BaseAveragingRingBuffer):
    """
    Ring buffer for numeric vectors with cached sums.

    Vectors that leave the buffer are never subtracted from a running sum: in floating point that would leave the
    rounding error of a large vector, or a NaN, in the mean for good. Instead, the buffer is summed in two parts split
    at the write position. The rows before it only gain vectors, and the sums of the rows from it onward are computed
    once each time the write position returns to the first row. The cost per vector stays constant on average.

    Attributes
    ----------
    _older_sums : NumericArray
        Sums of the rows from each row to the last, as of the last return to the first row, with shape
        (n, *feature_shape).
    _newer_sum : NumericArray
        Sum of the rows written since then, with shape (*feature_shape).
    """

    _older_sums: NumericArray = field(init=False)
    _newer_sum: NumericArray = field(init=False)

    @override
    def _initialize_statistics(self) -> None:
        # Sums of float16 overflow easily, so they are kept in float32, as np.mean does.
        is_half = self.value.dtype == np.float16
        values = self.value.astype(np.float32) if is_half else self.value
        self._older_sums = np.cumsum(values[::-1], axis=0)[::-1]
        self._newer_sum = np.zeros_like(self._older_sums[0, ...])

    @override
    def _replace_rows(self, rows: slice[int, int], values: NumericArray) -> None:
        self.value[rows] = values
        if rows.stop == self.n:
            self._initialize_statistics()
        else:
            self._newer_sum += np.sum(
                self.value[rows], axis=0, dtype=self._newer_sum.dtype
            )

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
        mean: NumericArray = (
            self._older_sums[self._index, ...] + self._newer_sum
        ) / self.n
        return mean.astype(np.float16) if self.value.dtype == np.float16 else mean
