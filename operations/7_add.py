import numpy as np

NAME = "Add / Sub"
INFO = "Adds and subtracts the 2nd image (resized to the same size if needed)."


def apply(arr, arr2):
    h, w, c = arr.shape
    h2, w2, _ = arr2.shape

    if (h2, w2) != (h, w):                       # resize the 2nd image: reverse mapping, 1-order
        resized = np.zeros((h, w, c))
        for y in range(h):
            for x in range(w):
                oy, ox = y * h2 / h, x * w2 / w
                y1, x1 = int(oy), int(ox)
                y2, x2 = min(y1 + 1, h2 - 1), min(x1 + 1, w2 - 1)
                dy, dx = oy - y1, ox - x1
                resized[y, x] = ((1 - dy) * (1 - dx) * arr2[y1, x1] + (1 - dy) * dx * arr2[y1, x2]
                                 + dy * (1 - dx) * arr2[y2, x1] + dy * dx * arr2[y2, x2])
        arr2 = resized

    added = np.clip(arr + arr2, 0, 255).astype(np.uint8)
    subtracted = np.clip(arr - arr2, 0, 255).astype(np.uint8)
    return [("Add", added, "rgb"), ("Subtract", subtracted, "rgb")]
