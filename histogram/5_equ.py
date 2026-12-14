import numpy as np

NAME = "Equalization"
INFO = "Histogram equalization: flattens the histogram to improve contrast."


def apply(arr, arr2):
    gray = np.round(0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(int)

    hist = np.histogram(gray, bins=256, range=(0, 256))[0]
    mapping = np.round(np.cumsum(hist) / gray.size * 255).astype(int)   # new level for every old level
    result = mapping[gray].astype(np.uint8)

    hist_after = np.histogram(result, bins=256, range=(0, 256))[0]
    return [("Equalized", result, "gray"), ("Histogram after", hist_after, "hist")]
