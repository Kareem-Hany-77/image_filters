import numpy as np
import matplotlib.pyplot as plt


def apply(arr, arr2=None):
    gray = np.round(0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])

    hist = np.zeros(256, dtype=int)
    for v in gray.astype(int).ravel():
        hist[v] += 1

    return {"title": "Histogram", "result": hist, "kind": "hist", "extra": None}


if __name__ == "__main__":
    path = r"C:\Users\PC\PycharmProjects\PythonProject\Goat.jpg"
    arr = plt.imread(path)[:, :, :3].astype(np.float64)
    out = apply(arr)

    plt.bar(np.arange(256), out["result"], width=1.0)
    plt.title("Histogram")
    plt.xlabel("Intensity")
    plt.ylabel("# Pixels")
    plt.show()
