import numpy as np

NAME = "Matching"
INFO = "Histogram matching: reshapes the histogram to look like the 2nd image."


def to_gray(a):
    return np.round(0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]).astype(int)


def equalize(gray):
    hist = np.histogram(gray, bins=256, range=(0, 256))[0]
    return np.round(np.cumsum(hist) / gray.size * 255)


def apply(arr, arr2):
    src, dst = to_gray(arr), to_gray(arr2)
    equ_src, equ_dst = equalize(src), equalize(dst)

    # for every gray level, find the destination level with the closest equalized value
    matching = np.abs(equ_dst[None, :] - equ_src[:, None]).argmin(axis=1)
    result = matching[src].astype(np.uint8)
    return [("Matched", result, "gray"), ("Destination", dst, "gray")]
