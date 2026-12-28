from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import NumericArray

from ..base import BaseRingBuffer


@dataclass
class BaseAveragingRingBuffer(BaseRingBuffer, ABC):
    def __post_init__(self) -> None:
        """
        Run validation and initialize the cached statistics from current buffer values.
        """
        super().__post_init__()
        self._validate_dtype()
        self._initialize_statistics()

    def _validate_dtype(self) -> None:
        """
        Optional dtype validation hook for subclasses.
        """

    @abstractmethod
    def _initialize_statistics(self) -> None:
        """
        Compute the cached statistics from the current buffer values.
        """

    @abstractmethod
    def _replace_rows(self, rows: slice[int, int], values: NumericArray) -> None:
        """
        Overwrite consecutive buffer rows and bring the cached statistics up to date.

        Parameters
        ----------
        rows : slice[int, int]
            Rows to overwrite, starting at the write position and not wrapping around.
        values : NumericArray
            New vectors with shape (rows.stop - rows.start, *feature_shape).
        """

    @override
    def update(self, value: NumericArray) -> None:
        """
        Update the buffer with a new vector.

        Parameters
        ----------
        value : NumericArray
            The new vector with shape (*feature_shape) to be stored.
        """
        self._validate_vector(value)
        self._replace_rows(slice(self._index, self._index + 1), value[None, ...])
        self._update_index()

    @override
    def extend(self, values: NumericArray) -> None:
        """
        Extend the buffer with new vectors.

        Parameters
        ----------
        values : NumericArray
            The new vectors with shape (m, *feature_shape) to be stored.
        """
        self._validate_batch(values)
        m = len(values)
        if m > self.n:
            warnings.warn(
                f"values length ({m}) exceeds buffer size ({self.n}); truncating to the last {self.n} vectors.",
                stacklevel=2,
            )
            values = values[-self.n :]
            m = self.n
        # A batch that wraps around is written in two parts, and the first must not change the second.
        if np.may_share_memory(values, self.value):
            values = values.copy()

        end_space = self.n - self._index
        if m <= end_space:
            self._replace_rows(slice(self._index, self._index + m), values)
        else:
            self._replace_rows(slice(self._index, self.n), values[:end_space])
            self._replace_rows(slice(0, m - end_space), values[end_space:])
        self._update_index(m)

    @property
    @abstractmethod
    @override
    def mean(self) -> NumericArray:
        """
        Get the representative value of the buffer.

        Returns
        -------
        NumericArray
            Representative value with shape (*feature_shape).
        """
