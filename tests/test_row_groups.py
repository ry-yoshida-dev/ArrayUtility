from typing import cast

import numpy as np
import pytest
from array_type import Int64Array, IntegerArray

from array_utility import RowGroups


def test_offsets_give_counts_indices_and_slices() -> None:
    groups = RowGroups(np.array([0, 2, 2, 5]))
    assert (groups.group_count, groups.row_count) == (3, 5)
    assert groups.counts.tolist() == [2, 0, 3]
    assert groups.group_indices.tolist() == [0, 0, 2, 2, 2]
    assert [groups.rows_of(group) for group in range(3)] == [
        slice(0, 2),
        slice(2, 2),
        slice(2, 5),
    ]
    for group in (-1, 3):
        with pytest.raises(IndexError, match=r"\[0, 3\)"):
            _ = groups.rows_of(group)


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.intp, np.uint32, np.uint64])
def test_offsets_of_any_integer_type_are_held_as_read_only_int64(
    dtype: type[np.integer],
) -> None:
    given: IntegerArray = np.array([0, 1, 3], dtype=dtype)
    groups = RowGroups(cast(Int64Array, given))
    for values in (groups.offsets, groups.counts, groups.group_indices):
        assert values.dtype == np.int64
        assert not values.flags.writeable
    assert given.flags.writeable


@pytest.mark.parametrize("offsets", [[], [1, 2], [0, 3, 2], [-1, 0], [[0, 1]]])
def test_malformed_offsets_are_refused(offsets: list[int]) -> None:
    with pytest.raises(ValueError, match="offsets must be"):
        _ = RowGroups(np.array(offsets, dtype=np.int64))


def test_decreasing_unsigned_offsets_are_refused() -> None:
    # The difference of unsigned integers wraps around instead of being negative.
    with pytest.raises(ValueError, match="non-decreasing"):
        _ = RowGroups(np.array([0, 3, 2], dtype=np.uint64))  # pyright: ignore[reportArgumentType]


def test_non_integers_are_refused() -> None:
    values = np.array([0.0, 1.0])
    with pytest.raises(TypeError, match="offsets must hold integers"):
        _ = RowGroups(values)
    with pytest.raises(TypeError, match="counts must hold integers"):
        _ = RowGroups.from_counts(values)
    with pytest.raises(TypeError, match="rows must hold integers"):
        _ = RowGroups(np.array([0, 2])).select(values)


def test_counts_and_group_indices_build_the_same_groups() -> None:
    from_counts = RowGroups.from_counts(np.array([0, 2, 0, 1, 0]))
    from_indices = RowGroups.from_group_indices(np.array([1, 1, 3]), group_count=5)
    assert (
        from_counts.offsets.tolist()
        == from_indices.offsets.tolist()
        == [0, 0, 2, 2, 3, 3]
    )
    assert (
        from_counts.group_indices.tolist()
        == from_indices.group_indices.tolist()
        == [1, 1, 3]
    )
    with pytest.raises(ValueError, match="negative"):
        _ = RowGroups.from_counts(np.array([1, -1]))


@pytest.mark.parametrize(
    ("indices", "group_count"),
    [([1, 0], 2), ([0, 2], 2), ([-1, 0], 2), ([0], 0), ([], -1)],
)
def test_malformed_group_indices_are_refused(
    indices: list[int], group_count: int
) -> None:
    with pytest.raises(ValueError, match="group_"):
        _ = RowGroups.from_group_indices(np.array(indices, dtype=np.int64), group_count)


def test_no_groups_and_no_rows() -> None:
    nothing = np.zeros(0, dtype=np.int64)
    for groups in (
        RowGroups.from_counts(nothing),
        RowGroups.from_group_indices(nothing, 0),
    ):
        assert (groups.group_count, groups.row_count) == (0, 0)
        assert groups.select(nothing)[1].group_count == 0
    empty = RowGroups.from_group_indices(nothing, 3)
    assert empty.counts.tolist() == [0, 0, 0]
    assert empty.select_groups(np.array([2, 0]))[0].size == 0


def test_select_by_mask_and_by_rows_keeps_every_group() -> None:
    groups = RowGroups.from_counts(np.array([2, 0, 3]))
    rows, kept = groups.select(np.array([False, True, True, False, True]))
    assert rows.tolist() == [1, 2, 4]
    assert kept.offsets.tolist() == [0, 1, 1, 3]
    # Rows are regrouped, and keep the order given within their group.
    rows, kept = groups.select(np.array([4, 1, 2, 0, 4]))
    assert rows.tolist() == [1, 0, 4, 2, 4]
    assert kept.counts.tolist() == [2, 0, 3]
    with pytest.raises(ValueError, match="mask"):
        _ = groups.select(np.array([True]))
    for row in (-1, 5):
        with pytest.raises(IndexError, match=r"rows must be in \[0, 5\)"):
            _ = groups.select(np.array([row]))


def test_select_groups_reorders_and_repeats() -> None:
    groups = RowGroups.from_counts(np.array([2, 0, 3]))
    rows, selected = groups.select_groups(np.array([2, 1, 0, 2]))
    assert rows.tolist() == [2, 3, 4, 0, 1, 2, 3, 4]
    assert selected.counts.tolist() == [3, 0, 2, 3]
    with pytest.raises(IndexError, match=r"groups must be in \[0, 3\)"):
        _ = groups.select_groups(np.array([3]))


def test_concatenate_joins_the_groups() -> None:
    first = RowGroups.from_counts(np.array([1, 2]))
    second = RowGroups.from_counts(np.array([0, 1]))
    assert RowGroups.concatenate([first]) is first
    assert RowGroups.concatenate([first, second]).offsets.tolist() == [0, 1, 3, 3, 4]
    with pytest.raises(ValueError, match="at least one"):
        _ = RowGroups.concatenate([])


def test_selections_match_a_loop_over_the_groups() -> None:
    generator = np.random.default_rng(0)
    for _ in range(50):
        counts = generator.integers(0, 5, size=6)
        groups = RowGroups.from_counts(counts)
        values = generator.random(groups.row_count)
        parts = [values[groups.rows_of(group)] for group in range(groups.group_count)]
        kept_rows, kept = groups.select(values > 0.5)
        chosen = [5, 0, 3, 0]
        picked_rows, picked = groups.select_groups(np.array(chosen))
        for group, part in enumerate(parts):
            np.testing.assert_array_equal(
                values[kept_rows][kept.rows_of(group)], part[part > 0.5]
            )
        for position, group in enumerate(chosen):
            np.testing.assert_array_equal(
                values[picked_rows][picked.rows_of(position)], parts[group]
            )
