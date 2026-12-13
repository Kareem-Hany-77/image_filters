import numpy as np
import matplotlib.pyplot as plt


def normalize(x):
    rng = x.max() - x.min()
    if rng == 0:  # e.g. subtracting an image from itself -> all zeros
        return np.zeros(x.shape, dtype=np.uint8)
    return np.round((x - x.min()) * (255 / rng)).astype(np.uint8)


def apply(arr, arr2=None):
    if arr2 is None:
        arr2 = arr

    img1 = arr
    img2 = arr2

    h, w, c = img1.shape
    h2, w2, _ = img2.shape

    rows_ratio = h2 / h
    cols_ratio = w2 / w
    resized = np.zeros((h, w, c))

    for new_x in range(h):
        for new_y in range(w):
            old_x = new_x * rows_ratio
            old_y = new_y * cols_ratio

            x1 = int(np.floor(old_x))
            y1 = int(np.floor(old_y))
            x2 = min(x1 + 1, h2 - 1)
            y2 = min(y1 + 1, w2 - 1)

            x_fraction = old_x - x1
            y_fraction = old_y - y1

            z1 = img2[x1, y1] * (1 - x_fraction) + img2[x2, y1] * x_fraction
            z2 = img2[x1, y2] * (1 - x_fraction) + img2[x2, y2] * x_fraction

            resized[new_x, new_y] = z1 * (1 - y_fraction) + z2 * y_fraction

    added = normalize(img1 + resized)
    subtracted = normalize(img1 - resized)

    return {"title": "Add", "result": added, "kind": "rgb",
            "extra": ("Subtract", subtracted, "rgb")}


if __name__ == "__main__":
    path = r"C:\Users\PC\PycharmProjects\PythonProject\Goat.jpg"
    path2 = r"C:\Users\PC\PycharmProjects\PythonProject\Goat.jpg"
    arr = plt.imread(path)[:, :, :3].astype(np.float64)
    arr2 = plt.imread(path2)[:, :, :3].astype(np.float64)
    out = apply(arr, arr2)

    plt.subplot(1, 2, 1)
    plt.imshow(out["result"])
    plt.title("Add")
    plt.axis("off")
    plt.subplot(1, 2, 2)
    plt.imshow(out["extra"][1])
    plt.title("Subtract")
    plt.axis("off")
    plt.show()
