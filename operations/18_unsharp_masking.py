import numpy as np

NAME = "Unsharp masking"
INFO = "Image + k x (image - blurred image): k = 1 is unsharp masking, k = 3 is high-boost."


def apply(arr, arr2):
    gray = np.round(0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])
    h, w = gray.shape

    # blur with a Gaussian mask (sigma = 1)
    sigma = 1
    N = int(3.7 * sigma - 0.5)
    y, x = np.mgrid[-N:N + 1, -N:N + 1]
    mask = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    mask /= mask.sum()

    padded = np.pad(gray, N, mode="edge")
    blurred = np.zeros((h, w))
    for dy in range(2 * N + 1):
        for dx in range(2 * N + 1):
            blurred += mask[dy, dx] * padded[dy:dy + h, dx:dx + w]

    edges = gray - blurred                                  # what the blur removed
    return [("Blurred", blurred.astype(np.uint8), "gray"),
            ("Unsharp masking (k=1)", np.clip(gray + 1 * edges, 0, 255).astype(np.uint8), "gray"),
            ("High-boost (k=3)", np.clip(gray + 3 * edges, 0, 255).astype(np.uint8), "gray")]
