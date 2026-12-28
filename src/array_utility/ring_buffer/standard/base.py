from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import NumericArray

from ..base import BaseRingBuffer


@dataclass
class BaseStandardRingBuffer(BaseRingBuffer, ABC):
    def __post_init__(self) -> None:
        """
        Run base validation and subclass-specific dtype checks.
        """
        super().__post_init__()
        self._validate_dtype()

    def _validate_dtype(self) -> None:
        """
        Optional dtype validation hook for subclasses.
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
        self.value[self._index] = value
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
            self.value[self._index : self._index + m] = values
        else:
            self.value[self._index :] = values[:end_space]
            self.value[: m - end_space] = values[end_space:]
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
