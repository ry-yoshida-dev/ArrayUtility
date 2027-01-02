from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from array_type import BoolArray, Int64Array, IntegerArray

from .read_only_view import create_read_only_view


@dataclass(frozen=True, eq=False)
class RowGroups:
    """
    How the rows of packed arrays are divided into consecutive groups (compressed sparse rows).

    A batch whose groups differ in size, such as the detections of several images, the persons of several frames or
    the crops of several pages, is held as one array per field with the rows of all groups one after another. Group
    ``g`` owns the rows ``offsets[g]:offsets[g + 1]``, and may own none. This class holds that division alone, so any
    number of packed arrays, of any type, share one instance.

    Attributes
    ----------
    offsets : Int64Array
        First row of each group followed by the number of rows N, shape (G + 1,), non-decreasing from 0. Integers of
        any width are taken and held as read-only ``int64``.

    Raises
    ------
    TypeError
        If ``offsets`` does not hold integers.
    ValueError
        If ``offsets`` is not a non-empty vector rising from 0 without decreasing.
    """

    offsets: Int64Array

    def __post_init__(self) -> None:
        offsets: Int64Array = self._integers(self.offsets, "offsets")
        if offsets.size == 0 or offsets[0] != 0 or np.any(np.diff(offsets) < 0):
            raise ValueError(f"offsets must be non-decreasing from 0. got {offsets}")
        object.__setattr__(self, "offsets", create_read_only_view(offsets))

    @classmethod
    def from_counts(cls, counts: IntegerArray) -> RowGroups:
        """
        Group rows by the number of rows of each group.

        Parameters
        ----------
        counts : IntegerArray
            Number of rows of each group, shape (G,).

        Returns
        -------
        RowGroups
            G groups of ``counts.sum()`` rows.

        Raises
        ------
        TypeError
            If ``counts`` does not hold integers.
        ValueError
            If ``counts`` is not a vector or a count is negative.
        """
        values: Int64Array = cls._integers(counts, "counts")
        if np.any(values < 0):
            raise ValueError(f"counts must not be negative. got {values}")
        offsets: Int64Array = np.zeros(values.size + 1, dtype=np.int64)
        _ = np.cumsum(values, out=offsets[1:])
        return cls(offsets)

    @classmethod
    def from_group_indices(
        cls, group_indices: IntegerArray, group_count: int
    ) -> RowGroups:
        """
        Group rows by the group of each row.

        Parameters
        ----------
        group_indices : IntegerArray
            Non-decreasing group of each row, shape (N,).
        group_count : int
            Number of groups G, which the indices alone do not tell when the last groups are empty.

        Returns
        -------
        RowGroups
            G groups of N rows.

        Raises
        ------
        TypeError
            If ``group_indices`` does not hold integers.
        ValueError
            If ``group_indices`` is not a vector, decreases or leaves ``[0, group_count)``, or ``group_count`` is
            negative.
        """
        if group_count < 0:
            raise ValueError(f"group_count must not be negative. got {group_count}")
        indices: Int64Array = cls._integers(group_indices, "group_indices")
        if np.any(np.diff(indices) < 0):
            raise ValueError(
                "group_indices must be non-decreasing: rows are packed group after group."
            )
        if indices.size and (indices[0] < 0 or indices[-1] >= group_count):
            raise ValueError(
                f"group_indices must be in [0, {group_count}). got {indices[0]} to {indices[-1]}"
            )
        groups: RowGroups = cls(
            np.searchsorted(indices, np.arange(group_count + 1)).astype(np.int64)
        )
        # Fills the cached property, so the indices are not expanded from the offsets again.
        object.__setattr__(groups, "group_indices", create_read_only_view(indices))
        return groups

    @classmethod
    def concatenate(cls, parts: Sequence[RowGroups]) -> RowGroups:
        """
        Join the groups of several packed batches, in order, as ``np.concatenate`` joins their arrays.

        Parameters
        ----------
        parts : Sequence[RowGroups]
            Groupings to join.

        Returns
        -------
        RowGroups
            The only part itself, or the groups of every part.

        Raises
        ------
        ValueError
            If ``parts`` is empty.
        """
        if not parts:
            raise ValueError("parts must contain at least one grouping.")
        if len(parts) == 1:
            return parts[0]
        return cls.from_counts(np.concatenate([part.counts for part in parts]))

    @property
    def group_count(self) -> int:
        """
        Number of groups, empty ones included.

        Returns
        -------
        int
            G.
        """
        return self.offsets.size - 1

    @property
    def row_count(self) -> int:
        """
        Number of rows of every group together, which every packed array must have.

        Returns
        -------
        int
            N.
        """
        return self.offsets.item(-1)

    @cached_property
    def counts(self) -> Int64Array:
        """
        Number of rows of each group.

        Returns
        -------
        Int64Array
            Read-only counts, shape (G,).
        """
        return create_read_only_view(np.diff(self.offsets))

    @cached_property
    def group_indices(self) -> Int64Array:
        """
        Group of each row.

        Returns
        -------
        Int64Array
            Read-only, non-decreasing indices in ``[0, G)``, shape (N,).
        """
        return create_read_only_view(
            np.repeat(np.arange(self.group_count, dtype=np.int64), self.counts)
        )

    def rows_of(self, group: int) -> slice:
        """
        Rows of one group; slicing a packed array with them gives a view of the group without copying.

        Parameters
        ----------
        group : int
            Group in ``[0, G)``.

        Returns
        -------
        slice
            ``offsets[group]:offsets[group + 1]``.

        Raises
        ------
        IndexError
            If ``group`` is out of range.
        """
        if not 0 <= group < self.group_count:
            raise IndexError(f"group must be in [0, {self.group_count}). got {group}")
        return slice(self.offsets.item(group), self.offsets.item(group + 1))

    def select(self, rows: BoolArray | IntegerArray) -> tuple[Int64Array, RowGroups]:
        """
        Keep some rows; every group stays, possibly empty.

        Index every packed array with the returned rows: ``rows, groups = groups.select(scores > 0.5)``, then
        ``scores[rows]``.

        Parameters
        ----------
        rows : BoolArray | IntegerArray
            Mask of shape (N,), or rows in any order, which may repeat.

        Returns
        -------
        tuple[Int64Array, RowGroups]
            The rows ordered by group, in the order given within a group, and the groups they form.

        Raises
        ------
        TypeError
            If ``rows`` holds neither booleans nor integers.
        ValueError
            If a mask does not have shape (N,), or the rows are not a vector.
        IndexError
            If a row is outside ``[0, N)``.
        """
        if rows.dtype == np.bool_:
            if rows.shape != (self.row_count,):
                raise ValueError(
                    f"a mask must have shape ({self.row_count},). got {rows.shape}"
                )
            kept: Int64Array = np.flatnonzero(rows).astype(np.int64)
            return (
                kept,
                RowGroups.from_group_indices(
                    self.group_indices[kept], self.group_count
                ),
            )
        indices: Int64Array = self._positions(rows, self.row_count, "rows")
        group_indices: Int64Array = self.group_indices[indices]
        order = np.argsort(group_indices, kind="stable")
        return (
            indices[order],
            RowGroups.from_group_indices(group_indices[order], self.group_count),
        )

    def select_groups(self, groups: IntegerArray) -> tuple[Int64Array, RowGroups]:
        """
        Keep some groups with all their rows, in the order given.

        Parameters
        ----------
        groups : IntegerArray
            Groups in any order, which may repeat, shape (K,).

        Returns
        -------
        tuple[Int64Array, RowGroups]
            The rows of the K groups, one group after another, and the K groups they form.

        Raises
        ------
        TypeError
            If ``groups`` does not hold integers.
        ValueError
            If ``groups`` is not a vector.
        IndexError
            If a group is outside ``[0, G)``.
        """
        positions: Int64Array = self._positions(groups, self.group_count, "groups")
        selected: RowGroups = RowGroups.from_counts(self.counts[positions])
        # A selected row is the first row of its source group plus its place within the group.
        shifts: Int64Array = self.offsets[positions] - selected.offsets[:-1]
        rows: Int64Array = shifts[selected.group_indices] + np.arange(
            selected.row_count, dtype=np.int64
        )
        return rows, selected

    @classmethod
    def _positions(
        cls, values: BoolArray | IntegerArray, length: int, name: str
    ) -> Int64Array:
        positions: Int64Array = cls._integers(values, name)
        if np.any((positions < 0) | (positions >= length)):
            raise IndexError(f"{name} must be in [0, {length}). got {positions}")
        return positions

    @staticmethod
    def _integers(values: BoolArray | IntegerArray, name: str) -> Int64Array:
        if not np.issubdtype(values.dtype, np.integer):
            raise TypeError(f"{name} must hold integers. got {values.dtype}")
        if values.ndim != 1:
            raise ValueError(f"{name} must be a vector. got shape {values.shape}")
        return values.astype(np.int64, copy=False)
