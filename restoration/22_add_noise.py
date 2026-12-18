import numpy as np

NAME = "Add noise"
INFO = "Adds salt & pepper noise (5% of the pixels) and Gaussian noise (sigma = 25)."


def apply(arr, arr2):
    gray = np.round(0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])
    rng = np.random.default_rng(0)                          # same noise every time

    # salt & pepper: some pixels become black (0), some white (255)
    chance = rng.random(gray.shape)
    salt_pepper = gray.copy()
    salt_pepper[chance < 0.025] = 0
    salt_pepper[chance > 0.975] = 255

    # gaussian: a random value (mean 0, sigma 25) is added to every pixel
    gaussian = np.clip(gray + rng.normal(0, 25, gray.shape), 0, 255)

    return [("Salt & pepper (5%)", salt_pepper.astype(np.uint8), "gray"),
            ("Gaussian (sigma 25)", gaussian.astype(np.uint8), "gray")]
