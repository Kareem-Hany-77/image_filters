import numpy as np

NAME = "Edge detection"
INFO = "Laplacian (point detection) and line detection masks: horizontal, vertical, +45 and -45."


def apply(arr, arr2):
    gray = np.round(0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])
    h, w = gray.shape

    masks = [("Laplacian (points)", [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]]),
             ("Horizontal lines", [[-1, -1, -1], [2, 2, 2], [-1, -1, -1]]),
             ("Vertical lines", [[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]]),
             ("+45 lines", [[-1, -1, 2], [-1, 2, -1], [2, -1, -1]]),
             ("-45 lines", [[2, -1, -1], [-1, 2, -1], [-1, -1, 2]])]

    padded = np.pad(gray, 1, mode="edge")
    panels = []
    for title, mask in masks:
        result = np.zeros((h, w))
        for dy in range(3):                            # add up the shifted copies of the image
            for dx in range(3):
                result += mask[dy][dx] * padded[dy:dy + h, dx:dx + w]

        result = np.abs(result)
        result = result / (np.percentile(result, 99.5) + 1e-9) * 255      # scale so the details are visible
        panels.append((title, np.clip(result, 0, 255).astype(np.uint8), "gray"))
    return panels
