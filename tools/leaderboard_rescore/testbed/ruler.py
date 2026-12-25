"""Stand-in for the `ruler` module that the testbed's metalens_check.py imports.

The testbed does not ship that early version of imageruler. Only the call that the script
makes is provided, answered by the current imageruler.
"""

import imageruler
import numpy as np


class morph:  # The name is the script's.
    def __init__(self, size):
        self.size = size

    def minimum_length(self, pattern):
        """Return the smaller of minimum width and spacing in micrometres."""
        pixels = imageruler.minimum_length_scale(np.asarray(pattern) > 0.5)
        return min(pixels) * self.size[0] / pattern.shape[0]
