import numpy as np

NAME = "Smoothing"
INFO = "Gaussian smoothing (sigma = 2): every pixel becomes a weighted average of its neighbours."


def apply(arr, arr2):
    gray = np.round(0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])
    h, w = gray.shape

    sigma = 2
    N = int(3.7 * sigma - 0.5)                        # mask size is (2N+1) x (2N+1)
    y, x = np.mgrid[-N:N + 1, -N:N + 1]
    mask = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    mask /= mask.sum()

    padded = np.pad(gray, N, mode="edge")
    result = np.zeros((h, w))
    for dy in range(2 * N + 1):                       # add up the shifted copies of the image
        for dx in range(2 * N + 1):
            result += mask[dy, dx] * padded[dy:dy + h, dx:dx + w]
    return [("Smoothed (sigma 2)", result.astype(np.uint8), "gray")]
