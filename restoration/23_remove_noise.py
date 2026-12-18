import numpy as np

NAME = "Remove noise"
INFO = "Adds Gaussian noise, then cleans it with a 3x3 geometric mean and a 3x3 mid-point filter."


def apply(arr, arr2):
    gray = np.round(0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])
    h, w = gray.shape

    rng = np.random.default_rng(0)
    noisy = np.clip(gray + rng.normal(0, 20, gray.shape), 0, 255)

    # the 9 neighbours of every pixel, as 9 shifted copies of the image
    padded = np.pad(noisy, 1, mode="edge")
    neighbours = np.stack([padded[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)])

    geometric = np.exp(np.log(np.maximum(neighbours, 1)).mean(axis=0))      # (product of 9 values) ^ (1/9)
    midpoint = (neighbours.min(axis=0) + neighbours.max(axis=0)) / 2

    return [("Noisy (Gaussian)", noisy.astype(np.uint8), "gray"),
            ("Geometric mean", geometric.astype(np.uint8), "gray"),
            ("Mid-point", midpoint.astype(np.uint8), "gray")]
