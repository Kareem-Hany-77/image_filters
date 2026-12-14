import numpy as np

NAME = "Histogram"
INFO = "Counts how many pixels have each gray level (0-255)."


def apply(arr, arr2):
    gray = np.round(0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(int)
    hist = np.histogram(gray, bins=256, range=(0, 256))[0]
    return [("Histogram", hist, "hist")]
