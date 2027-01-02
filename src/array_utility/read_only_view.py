import numpy as np


def create_read_only_view[ArrayT: np.ndarray](values: ArrayT) -> ArrayT:
    """
    Create a view that shares the memory of an array but cannot be written through.

    Use it for the arrays an immutable value type stores, as ``frozen=True`` protects only the fields, not the contents
    of the arrays. Writing to ``values`` itself stays possible and shows in the view; pass a copy to rule that out.

    Parameters
    ----------
    values : ArrayT
        Array to view. Its own writeable flag does not change.

    Returns
    -------
    ArrayT
        Read-only view of ``values``.
    """
    view: ArrayT = values.view()
    view.flags.writeable = False
    return view
