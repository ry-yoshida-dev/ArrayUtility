import numpy as np
import pytest

from array_utility import create_read_only_view


def test_view_shares_memory_and_refuses_writes() -> None:
    values = np.arange(3.0)
    view = create_read_only_view(values)
    assert np.shares_memory(view, values)
    assert values.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        view[0] = 1.0
