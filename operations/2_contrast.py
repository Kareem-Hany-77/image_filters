import numpy as np

NAME = "Contrast"
INFO = "Contrast stretching: spreads the gray levels over the full 0-255 range."


def apply(arr, arr2):
    gray = np.round(0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])
    result = (gray - gray.min()) * (255 / (gray.max() - gray.min()))
    return [("Contrast stretch", np.clip(result, 0, 255).astype(np.uint8), "gray")]
