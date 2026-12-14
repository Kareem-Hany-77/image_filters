import numpy as np

NAME = "Negative"
INFO = "Inverts every color (255 - value)."


def apply(arr, arr2):
    return [("Negative", (255 - arr).astype(np.uint8), "rgb")]
