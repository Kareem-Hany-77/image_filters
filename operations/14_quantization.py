import numpy as np

NAME = "Quantization"
INFO = "Reduces the number of gray levels (16, 4 and 2), over the gray range the image really uses."


def apply(arr, arr2):
    gray = np.round(0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])
    low, high = gray.min(), gray.max()

    panels = []
    for levels in (16, 4, 2):
        group = np.floor((gray - low) / (high - low + 1) * levels)      # which of the levels, 0 ... levels-1
        result = group * (255 / (levels - 1))                           # spread the levels over 0-255
        panels.append((str(levels) + " levels", result.astype(np.uint8), "gray"))
    return panels
