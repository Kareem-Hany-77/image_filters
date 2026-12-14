import numpy as np

NAME = "Gray scale"
INFO = "Converts to gray: 0.299 R + 0.587 G + 0.114 B."


def apply(arr, arr2):
    gray = np.round(0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])
    return [("Gray scale", gray.astype(np.uint8), "gray")]
