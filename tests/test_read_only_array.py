import numpy as np
import pytest

from array_utility import ReadOnlyArray


def test_view_shares_memory_and_refuses_writes() -> None:
    values = np.arange(3.0)
    view = ReadOnlyArray.of(values)
    assert np.shares_memory(view, values)
    assert values.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        view[0] = 1.0


def test_read_only_arrays_are_returned_unchanged() -> None:
    view = ReadOnlyArray.of(np.arange(3))
    assert ReadOnlyArray.of(view) is view
