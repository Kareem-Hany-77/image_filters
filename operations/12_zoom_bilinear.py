import numpy as np

NAME = "Zoom 1-order"
INFO = "Zooms the most detailed 30x30 area x10: reverse mapping, 1-order (bilinear)."


def apply(arr, arr2):
    h, w, _ = arr.shape
    gray = arr.mean(axis=2)

    # find the 30x30 square with the most detail
    _, top, left = max((gray[t:t + 30, l:l + 30].std(), t, l)
                       for t in range(0, h - 29, 30) for l in range(0, w - 29, 30))
    crop = arr[top:top + 30, left:left + 30]

    scale = 10
    zoomed = np.zeros((30 * scale, 30 * scale, 3))
    for y in range(30 * scale):
        for x in range(30 * scale):
            oy, ox = y / scale, x / scale                      # where this pixel comes from
            y1, x1 = int(oy), int(ox)
            y2, x2 = min(y1 + 1, 29), min(x1 + 1, 29)
            dy, dx = oy - y1, ox - x1
            zoomed[y, x] = ((1 - dy) * (1 - dx) * crop[y1, x1] + (1 - dy) * dx * crop[y1, x2]
                            + dy * (1 - dx) * crop[y2, x1] + dy * dx * crop[y2, x2])
    return [("Crop 30x30", crop.astype(np.uint8), "rgb"), ("Zoom x10 (1-order)", zoomed.astype(np.uint8), "rgb")]
