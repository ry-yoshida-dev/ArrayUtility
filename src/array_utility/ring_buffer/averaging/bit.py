from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast, override

import numpy as np
from array_type import IntegerArray, NumericArray, UInt8Array

from .base import BaseAveragingRingBuffer


@dataclass
class BitAveragingRingBuffer(BaseAveragingRingBuffer):
    """
    Ring buffer for bit-encoded vectors with cached bit-count updates.

    The counts are integers, so adding new rows and subtracting overwritten ones is exact.
    """

    _bit_counts: IntegerArray = field(init=False)

    @override
    def _validate_dtype(self) -> None:
        """
        Validate that stored vectors are uint8 byte arrays.

        Raises
        ------
        TypeError
            If `value.dtype` is not `np.uint8`.
        """
        if self.value.dtype != np.uint8:
            raise TypeError(f"value dtype must be uint8, but got {self.value.dtype}")

    @override
    def update(self, value: NumericArray) -> None:
        """
        Update the buffer with a new vector.

        Parameters
        ----------
        value : NumericArray
            The new vector with shape (*feature_shape) to be stored.
        """
        if value.dtype != np.uint8:
            raise TypeError(f"value dtype must be uint8, but got {value.dtype}")
        super().update(value)

    @override
    def extend(self, values: NumericArray) -> None:
        """
        Extend the buffer with new vectors.

        Parameters
        ----------
        values : NumericArray
            The new vectors with shape (m, *feature_shape) to be stored.
        """
        if values.dtype != np.uint8:
            raise TypeError(f"values dtype must be uint8, but got {values.dtype}")
        super().extend(values)

    @override
    def _initialize_statistics(self) -> None:
        self._bit_counts = self._count_bits(self.value)

    @override
    def _replace_rows(self, rows: slice[int, int], values: NumericArray) -> None:
        self._bit_counts += self._count_bits(values)
        self._bit_counts -= self._count_bits(self.value[rows])
        self.value[rows] = values

    @staticmethod
    def _count_bits(values: NumericArray) -> IntegerArray:
        """
        Count the set bits at each bit position over a chunk.

        Parameters
        ----------
        values : NumericArray
            Bit-encoded values with shape (m, *feature_shape).

        Returns
        -------
        IntegerArray
            Bit-count array with shape (*feature_shape[:-1], feature_shape[-1] * 8).
        """
        return np.sum(np.unpackbits(cast(UInt8Array, values), axis=-1), axis=0)

    @property
    @override
    def mean(self) -> UInt8Array:
        """
        Get bitwise majority value over the whole buffer.

        Returns
        -------
        UInt8Array
            Bitwise-majority representative with shape (*feature_shape),
            where each bit is selected by majority vote across n entries.
        """
        majority_bits = (self._bit_counts >= (self.n / 2)).astype(np.uint8)
        return np.packbits(majority_bits, axis=-1)
