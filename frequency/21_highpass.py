import numpy as np

NAME = "High-pass"
INFO = "Frequency high-pass filters (cutoff 40): ideal, Butterworth (order 2) and Gaussian."


def apply(arr, arr2):
    gray = np.round(0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])
    h, w = gray.shape

    F = np.fft.fftshift(np.fft.fft2(gray))
    u = np.arange(h) - h // 2
    v = np.arange(w) - w // 2
    D = np.sqrt(u[:, None] ** 2 + v[None, :] ** 2)
    d0 = 40

    filters = [("Ideal", D > d0),                           # high-pass = 1 - low-pass
               ("Butterworth", 1 - 1 / (1 + (D / d0) ** 4)),
               ("Gaussian", 1 - np.exp(-D ** 2 / (2 * d0 ** 2)))]

    panels = []
    for title, H in filters:
        result = np.abs(np.real(np.fft.ifft2(np.fft.ifftshift(F * H))))
        result = result / (np.percentile(result, 99.5) + 1e-9) * 255      # scale so the edges are visible
        panels.append((title + " high-pass", np.clip(result, 0, 255).astype(np.uint8), "gray"))
    return panels
