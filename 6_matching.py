import numpy as np
import matplotlib.pyplot as plt


def to_gray(a):
    return np.round(0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2])


def equalization_map(img, levels=256):
    hist = np.bincount(img.astype(int).ravel(), minlength=levels)
    run_sum = np.cumsum(hist)
    return np.round(run_sum / run_sum[-1] * (levels - 1)).astype(int)


def apply(arr, arr2=None):
    if arr2 is None:
        arr2 = arr

    src = to_gray(arr)
    dst = to_gray(arr2)

    equ_src = equalization_map(src)
    equ_dst = equalization_map(dst)

    matching = np.zeros(256, dtype=int)
    for color in range(256):
        matching[color] = np.argmin(np.abs(equ_dst - equ_src[color]))

    result = matching[src.astype(int)].astype(np.uint8)

    return {"title": "Matched", "result": result, "kind": "gray",
            "extra": ("Destination", dst, "gray"), "gray": src}


if __name__ == "__main__":
    path = r"C:\Users\PC\PycharmProjects\PythonProject\Goat.jpg"
    path2 = r"C:\Users\PC\PycharmProjects\PythonProject\Goat.jpg"
    arr = plt.imread(path)[:, :, :3].astype(np.float64)
    arr2 = plt.imread(path2)[:, :, :3].astype(np.float64)
    out = apply(arr, arr2)

    plt.subplot(1, 3, 1)
    plt.imshow(out["gray"], cmap="gray", vmin=0, vmax=255)
    plt.title("Original")
    plt.axis("off")
    plt.subplot(1, 3, 2)
    plt.imshow(out["extra"][1], cmap="gray", vmin=0, vmax=255)
    plt.title("Destination")
    plt.axis("off")
    plt.subplot(1, 3, 3)
    plt.imshow(out["result"], cmap="gray", vmin=0, vmax=255)
    plt.title("Matched")
    plt.axis("off")
    plt.show()
