import numpy as np
import matplotlib.pyplot as plt


def apply(arr, arr2=None):
    gray = np.round(0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])

    levels = 256

    hist = np.zeros(levels, dtype=int)
    for v in gray.astype(int).ravel():
        hist[v] += 1

    run_sum = np.cumsum(hist)
    divide = run_sum / run_sum[-1]
    multiply = divide * (levels - 1)
    mapping = np.round(multiply).astype(int)

    result = mapping[gray.astype(int)].astype(np.uint8)

    return {"title": "Equalized", "result": result, "kind": "gray", "extra": None,
            "gray": gray, "hist": hist, "levels": levels}


if __name__ == "__main__":
    path = r"C:\Users\PC\PycharmProjects\PythonProject\Goat.jpg"
    arr = plt.imread(path)[:, :, :3].astype(np.float64)
    out = apply(arr)
    result, levels = out["result"], out["levels"]

    plt.subplot(2, 2, 1)
    plt.imshow(out["gray"], cmap="gray", vmin=0, vmax=255)
    plt.title("Original")
    plt.axis("off")
    plt.subplot(2, 2, 2)
    plt.imshow(result, cmap="gray", vmin=0, vmax=255)
    plt.title("Equalized")
    plt.axis("off")
    plt.subplot(2, 2, 3)
    plt.bar(np.arange(levels), out["hist"], width=1.0)
    plt.subplot(2, 2, 4)
    plt.bar(np.arange(levels), np.bincount(result.ravel(), minlength=levels), width=1.0)
    plt.show()
