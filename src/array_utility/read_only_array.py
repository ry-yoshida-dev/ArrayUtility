import numpy as np


class ReadOnlyArray:
    """
    Read-only views of the arrays an immutable value type stores.

    ``np.asarray`` and ``np.ascontiguousarray`` return the caller's own array untouched whenever its dtype and layout
    already fit. Storing that array directly makes ``frozen=True`` a statement about the fields alone: the contents
    stay writable, so ``poses.coordinates[0, 0] = 0`` would quietly rewrite an object documented as immutable, and any
    cached quantity derived from it would be wrong.

    Taking a read-only view copies no data and closes that door. What it cannot close is the caller's own reference:
    whoever built the array can still write through it. Hand a value type an array and treat it as given away, or
    pass a copy.
    """

    @staticmethod
    def view[ArrayT: np.ndarray](values: ArrayT) -> ArrayT:
        """
        View an array so that it cannot be written through.

        Parameters
        ----------
        values : ArrayT
            Array to protect. Already read-only arrays are returned unchanged.

        Returns
        -------
        ArrayT
            View sharing the memory of ``values`` with writing disabled.
        """
        if not values.flags.writeable:
            return values
        view = values.view()
        view.flags.writeable = False
        return view
