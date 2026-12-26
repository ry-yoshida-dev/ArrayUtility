from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import override

import numpy as np
from array_type import NumericArray

from ..base import BaseRingBuffer


@dataclass
class BaseAveragingRingBuffer(BaseRingBuffer, ABC):
    _accumulator: NumericArray = field(init=False)

    def __post_init__(self) -> None:
        """
        Run validation and initialize cached accumulator from current buffer values.
        """
        super().__post_init__()
        self._validate_dtype()
        self._accumulator = self._sum_chunk(self.value)

    def _validate_dtype(self) -> None:
        """
        Optional dtype validation hook for subclasses.
        """

    @abstractmethod
    def _sum_chunk(self, values: NumericArray) -> NumericArray:
        """
        Convert one or more vectors into accumulated statistics.

        Parameters
        ----------
        values : NumericArray
            Values with shape (m, *feature_shape).

        Returns
        -------
        NumericArray
            Accumulated statistics with shape (*accumulator_shape).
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
        self._validate_vector_shape(value)
        old_value: NumericArray = self.value[self._index, ...]
        _ = np.add(
            self._accumulator, self._sum_chunk(value[None, ...]), out=self._accumulator
        )
        _ = np.subtract(
            self._accumulator,
            self._sum_chunk(old_value[None, ...]),
            out=self._accumulator,
        )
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
        self._validate_batch_shape(values)
        m = len(values)
        if m > self.n:
            warnings.warn(
                f"values length ({m}) exceeds buffer size ({self.n}); truncating to the last {self.n} vectors.",
                stacklevel=2,
            )
            values = values[-self.n :]
            m = self.n

        end_space = self.n - self._index
        if m <= end_space:
            old_chunk = self.value[self._index : self._index + m]
            _ = np.subtract(
                self._accumulator, self._sum_chunk(old_chunk), out=self._accumulator
            )
            _ = np.add(
                self._accumulator, self._sum_chunk(values), out=self._accumulator
            )
            self.value[self._index : self._index + m] = values
        else:
            first_values = values[:end_space]
            second_values = values[end_space:]
            old_first = self.value[self._index :]
            old_second = self.value[: m - end_space]
            _ = np.subtract(
                self._accumulator, self._sum_chunk(old_first), out=self._accumulator
            )
            _ = np.subtract(
                self._accumulator, self._sum_chunk(old_second), out=self._accumulator
            )
            _ = np.add(
                self._accumulator, self._sum_chunk(first_values), out=self._accumulator
            )
            _ = np.add(
                self._accumulator, self._sum_chunk(second_values), out=self._accumulator
            )
            self.value[self._index :] = first_values
            self.value[: m - end_space] = second_values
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
