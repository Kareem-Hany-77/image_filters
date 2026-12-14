import numpy as np

NAME = "Brightness"
INFO = "Adds 60 to every gray level."


def apply(arr, arr2):
    gray = np.round(0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])
    result = np.clip(gray + 60, 0, 255).astype(np.uint8)
    return [("Brightness +60", result, "gray")]
