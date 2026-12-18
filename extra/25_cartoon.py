import numpy as np

NAME = "Cartoon"
INFO = "Cartoon look: smooth flat colors, vivid cel-shading, and gentle softness."

LEVELS = 9          # brightness steps (fewer = flatter cartoon, more = smoother)
SATURATION = 1.25   # boost color vibrancy slightly
PASSES = 5          # bilateral smoothing passes
SIGMA = 30.0        # color similarity tolerance


def shift_neighbors(img, r):
    h, w = img.shape[:2]
    pad_width = [(r, r), (r, r)] + [(0, 0)] * (img.ndim - 2)
    p = np.pad(img, pad_width, mode="edge")
    return [
        p[r + dy:r + dy + h, r + dx:r + dx + w]
        for dy in range(-r, r + 1)
        for dx in range(-r, r + 1)
    ]


def bilateral_smooth(img):
    result = img.astype(np.float32)
    denom = 2.0 * SIGMA * SIGMA
    for _ in range(PASSES):
        total = np.zeros_like(result)
        weight = np.zeros(result.shape[:2] + (1,), dtype=np.float32)
        for near in shift_neighbors(result, 1):
            w = np.exp(-np.sum((near - result) ** 2, axis=2, keepdims=True) / denom)
            total += near * w
            weight += w
        result = total / weight
    return result


def cel_shade(smooth):
    gray = 0.299 * smooth[:, :, 0] + 0.587 * smooth[:, :, 1] + 0.114 * smooth[:, :, 2]
    step = 256.0 / LEVELS
    q_gray = (np.floor(gray / step).clip(0, LEVELS - 1) + 0.5) * step
    chroma = smooth - gray[:, :, None]
    return np.clip(q_gray[:, :, None] + chroma * SATURATION, 0, 255)


def apply(arr, arr2):
    smooth = bilateral_smooth(arr)
    out = cel_shade(smooth)
    return [("Cartoon", out.astype(np.uint8), "rgb")]
