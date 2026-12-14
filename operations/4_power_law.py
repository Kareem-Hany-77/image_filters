import numpy as np

NAME = "Power law"
INFO = "Gamma correction (gamma = 0.5): brightens the dark areas."


def apply(arr, arr2):
    gamma = 0.5
    gray = np.round(0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])
    result = (gray / 255) ** gamma * 255
    return [("Gamma = 0.5", np.clip(result, 0, 255).astype(np.uint8), "gray")]
