import numpy as np

NAME = "Cartoon"
INFO = "Cartoon look: smooth flat color areas (edge-preserving blur + few colors) with clean black outlines."

N_COLORS = 9          # how many colors the cartoon uses
OUTLINE = 9           # window size used to find the outlines (bigger = fewer, bolder lines)


def shifted(img, r):
    """All the (2r+1)^2 shifted copies of the image (edges repeated), one by one."""
    h, w = img.shape[:2]
    pad = [(r, r), (r, r)] + [(0, 0)] * (img.ndim - 2)
    padded = np.pad(img, pad, mode="edge")
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            yield dy - r, dx - r, padded[dy:dy + h, dx:dx + w]


def bilateral(img, r=3, sigma_space=3.0, sigma_color=30.0):
    """Edge-preserving blur: a neighbour counts less when it is far away AND when its color is very different,
    so flat areas get smooth but the borders between objects stay sharp."""
    total = np.zeros_like(img)
    weight = np.zeros(img.shape[:2])
    for dy, dx, shifted_img in shifted(img, r):
        w = np.exp(-(dy * dy + dx * dx) / (2 * sigma_space ** 2)
                   - ((shifted_img - img) ** 2).sum(axis=2) / (2 * sigma_color ** 2))
        total += w[:, :, None] * shifted_img
        weight += w
    return total / weight[:, :, None]


def box_mean(img, size):
    """Average of every size x size window (fast, with a running sum)."""
    r = size // 2
    h, w = img.shape
    p = np.pad(img, r + 1, mode="edge").cumsum(axis=0).cumsum(axis=1)
    p = np.pad(p, ((1, 0), (1, 0)))
    s = 2 * r + 1
    return (p[s:s + h, s:s + w] - p[:h, s:s + w] - p[s:s + h, :w] + p[:h, :w]) / (s * s)


def kmeans_colors(img, k, iterations=8):
    """Pick k representative colors (k-means on a sample of the pixels) and paint every pixel with the closest one."""
    pixels = img.reshape(-1, 3)
    rng = np.random.default_rng(0)
    sample = pixels[rng.choice(len(pixels), min(20000, len(pixels)), replace=False)]
    centers = sample[rng.choice(len(sample), k, replace=False)]
    for _ in range(iterations):
        nearest = ((sample[:, None, :] - centers[None]) ** 2).sum(axis=2).argmin(axis=1)
        for c in range(k):
            if np.any(nearest == c):
                centers[c] = sample[nearest == c].mean(axis=0)
    labels = np.empty(len(pixels), dtype=int)
    for i in range(0, len(pixels), 100000):                      # in chunks so it does not eat memory
        chunk = pixels[i:i + 100000]
        labels[i:i + 100000] = ((chunk[:, None, :] - centers[None]) ** 2).sum(axis=2).argmin(axis=1)
    return centers[labels].reshape(img.shape)


def apply(arr, arr2):
    # 1) smooth the colors but keep the borders (twice = flatter areas)
    smooth = bilateral(bilateral(arr))

    # 2) reduce to a few colors; a little color boost first, because cartoons are bright
    gray = smooth.mean(axis=2, keepdims=True)
    boosted = np.clip(gray + (smooth - gray) * 1.35, 0, 255)
    low, high = np.percentile(boosted, 1), np.percentile(boosted, 99)         # dark pictures: stretch to the full range
    boosted = np.clip((boosted - low) / (high - low + 1e-9), 0, 1) * 255
    colors = kmeans_colors(boosted, N_COLORS)

    # 3) outlines: a pixel is a line when it is clearly darker than its surroundings (adaptive threshold)
    g = 0.299 * smooth[:, :, 0] + 0.587 * smooth[:, :, 1] + 0.114 * smooth[:, :, 2]
    g = np.clip((g - np.percentile(g, 1)) / (np.percentile(g, 99) - np.percentile(g, 1) + 1e-9), 0, 1) * 255
    g = box_mean(g, 3)                                           # tiny blur so grain does not become lines
    edges = g < box_mean(g, OUTLINE) - 4
    for _ in range(2):                                           # remove lonely dots (a line pixel needs line neighbours)
        n = box_mean(edges.astype(float), 3) * 9 - edges
        edges = edges & (n >= 2)

    cartoon = colors.copy()
    cartoon[edges] = 0                                           # black outlines

    return [("Outlines", np.where(edges, 0, 255).astype(np.uint8), "gray"),
            ("Flat colors", colors.astype(np.uint8), "rgb"),
            ("Cartoon", cartoon.astype(np.uint8), "rgb")]
