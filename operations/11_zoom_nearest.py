import numpy as np

NAME = "Zoom 0-order"
INFO = "Zooms the most detailed 30x30 area x10: reverse mapping, 0-order (nearest pixel)."


def apply(arr, arr2):
    h, w, _ = arr.shape
    gray = arr.mean(axis=2)

    # find the 30x30 square with the most detail
    _, top, left = max((gray[t:t + 30, l:l + 30].std(), t, l)
                       for t in range(0, h - 29, 30) for l in range(0, w - 29, 30))
    crop = arr[top:top + 30, left:left + 30]

    scale = 10
    # every new pixel (y, x) copies the old pixel (y // scale, x // scale)
    zoomed = crop[np.arange(30 * scale) // scale][:, np.arange(30 * scale) // scale]
    return [("Crop 30x30", crop.astype(np.uint8), "rgb"), ("Zoom x10 (0-order)", zoomed.astype(np.uint8), "rgb")]
