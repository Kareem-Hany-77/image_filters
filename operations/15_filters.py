import numpy as np

NAME = "Spatial filters"
INFO = "3x3 filters: mean, weighted mean, median, min and max."


def apply(arr, arr2):
    gray = np.round(0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])
    h, w = gray.shape

    # the 9 neighbours of every pixel, as 9 shifted copies of the image
    padded = np.pad(gray, 1, mode="edge")
    neighbours = np.stack([padded[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)])

    weights = np.array([1, 2, 1, 2, 4, 2, 1, 2, 1]).reshape(9, 1, 1) / 16
    results = [("Mean", neighbours.mean(axis=0)),
               ("Weighted mean", (neighbours * weights).sum(axis=0)),
               ("Median", np.median(neighbours, axis=0)),
               ("Min", neighbours.min(axis=0)),
               ("Max", neighbours.max(axis=0))]
    return [(title, r.astype(np.uint8), "gray") for title, r in results]
