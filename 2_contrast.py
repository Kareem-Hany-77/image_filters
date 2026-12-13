import numpy as np
import matplotlib.pyplot as plt


def apply(arr, arr2=None):
    gray = np.round(0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])

    new_min = 0
    new_max = 255

    old_min = gray.min()
    old_max = gray.max()

    result = (gray - old_min) * ((new_max - new_min) / (old_max - old_min)) + new_min
    result = np.clip(np.round(result), 0, 255).astype(np.uint8)

    print("Old range:", old_min, old_max)
    print("New range:", result.min(), result.max())

    return {"title": "Contrast", "result": result, "kind": "gray", "extra": None, "gray": gray}


if __name__ == "__main__":
    path = r"C:\Users\PC\PycharmProjects\PythonProject\Goat.jpg"
    arr = plt.imread(path)[:, :, :3].astype(np.float64)
    out = apply(arr)

    plt.subplot(1, 2, 1)
    plt.imshow(out["gray"], cmap="gray", vmin=0, vmax=255)
    plt.title("Original")
    plt.axis("off")
    plt.subplot(1, 2, 2)
    plt.imshow(out["result"], cmap="gray", vmin=0, vmax=255)
    plt.title("Contrast")
    plt.axis("off")
    plt.show()
