import numpy as np

NAME = "Sharpening"
INFO = "Laplacian sharpening: the image minus its Laplacian (4 and 8 neighbours)."


def apply(arr, arr2):
    gray = np.round(0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])
    h, w = gray.shape

    masks = [("Sharpened (4 neighbours)", [[0, -1, 0], [-1, 5, -1], [0, -1, 0]]),
             ("Sharpened (8 neighbours)", [[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])]

    padded = np.pad(gray, 1, mode="edge")
    panels = []
    for title, mask in masks:
        result = np.zeros((h, w))
        for dy in range(3):
            for dx in range(3):
                result += mask[dy][dx] * padded[dy:dy + h, dx:dx + w]
        panels.append((title, np.clip(result, 0, 255).astype(np.uint8), "gray"))
    return panels
