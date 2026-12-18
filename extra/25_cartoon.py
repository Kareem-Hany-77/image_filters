import numpy as np

NAME = "Cartoon"
INFO = "Cartoon look: smooth flat color areas (edge-preserving blur + few colors) with clean black outlines."

N_COLORS = 10         # how many colors the cartoon uses
LINE_STRENGTH = 1.0   # bigger = more / bolder outlines, smaller = fewer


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


def gaussian(img, sigma):
    """Gaussian blur of a 2D image (one pass along the rows, one along the columns)."""
    r = max(1, int(3 * sigma))
    k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma ** 2))
    k /= k.sum()
    h, w = img.shape
    p = np.pad(img, ((0, 0), (r, r)), mode="edge")
    img = sum(k[i] * p[:, i:i + w] for i in range(2 * r + 1))
    p = np.pad(img, ((r, r), (0, 0)), mode="edge")
    return sum(k[i] * p[i:i + h] for i in range(2 * r + 1))


def kmeans_labels(img, k, iterations=10):
    """Pick k representative colors (k-means on a sample of the pixels). Returns the colors and the closest one of every pixel."""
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
    return centers, labels.reshape(img.shape[:2])


def majority(labels, k, sigma):
    """Every pixel takes the color that is most common around it: removes speckles, makes the shapes smooth."""
    votes = np.stack([gaussian((labels == c).astype(float), sigma) for c in range(k)])
    return votes.argmax(axis=0)


def smoothstep(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def apply(arr, arr2):
    h, w, _ = arr.shape
    scale = np.clip(max(h, w) / 800, 0.6, 2.0)                   # big pictures need thicker lines / bigger smoothing

    # 1) flatten the colors but keep the borders between objects (several passes)
    smooth = arr
    for _ in range(3):
        smooth = bilateral(smooth, sigma_color=28.0)

    # 2) a color boost (cartoons are bright), then a few colors only, with clean shapes
    gray = smooth.mean(axis=2, keepdims=True)
    vivid = np.clip(gray + (smooth - gray) * 1.4, 0, 255)
    low, high = np.percentile(vivid, 1), np.percentile(vivid, 99)             # dark pictures: stretch to the full range
    vivid = np.clip((vivid - low) / (high - low + 1e-9), 0, 1) * 255
    centers, labels = kmeans_labels(vivid, N_COLORS)
    labels = majority(labels, N_COLORS, 1.0 * scale)
    colors = centers[labels]

    # 3) outlines: thin dark valleys (difference of two blurs) + strong borders between flat areas
    g = 0.299 * smooth[:, :, 0] + 0.587 * smooth[:, :, 1] + 0.114 * smooth[:, :, 2]
    g = np.clip((g - np.percentile(g, 1)) / (np.percentile(g, 99) - np.percentile(g, 1) + 1e-9), 0, 1) * 255
    valley = gaussian(g, 1.6 * scale) - gaussian(g, 0.6 * scale)              # > 0 where the pixel is darker than around it
    gx, gy = np.gradient(gaussian(g, 1.2 * scale))
    border = np.hypot(gx, gy)
    ink = np.maximum(smoothstep(valley, 1.8 / LINE_STRENGTH, 5.5 / LINE_STRENGTH),
                     smoothstep(border, 4.0 / LINE_STRENGTH, 10.0 / LINE_STRENGTH))
    ink = smoothstep(gaussian(ink, 1.0 * scale), 0.25, 0.6)                    # round the lines, smooth jagged edges
    n = gaussian(ink, 1.5 * scale)                                            # remove tiny lonely specks
    ink = ink * smoothstep(n, 0.1, 0.25)

    line_color = np.array([22.0, 18.0, 30.0])                                 # a dark ink, not pure black
    cartoon = colors * (1 - ink[:, :, None]) + line_color * ink[:, :, None]

    return [("Cartoon", np.clip(cartoon, 0, 255).astype(np.uint8), "rgb")]
