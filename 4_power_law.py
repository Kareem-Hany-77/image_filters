import numpy as np
import matplotlib.pyplot as plt


def apply(arr, arr2=None):
    gray = np.round(0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])

    gamma = 0.5

    result = ((gray / 255) ** gamma) * 255
    result = np.clip(np.round(result), 0, 255).astype(np.uint8)

    return {"title": "Gamma = " + str(gamma), "result": result, "kind": "gray",
            "extra": None, "gray": gray}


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
    plt.title(out["title"])
    plt.axis("off")
    plt.show()
