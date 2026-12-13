import numpy as np
import matplotlib.pyplot as plt


def apply(arr, arr2=None):
    result = (255 - arr).astype(np.uint8)
    return {"title": "Negative", "result": result, "kind": "rgb", "extra": None}


if __name__ == "__main__":
    path = r"C:\Users\PC\PycharmProjects\PythonProject\Goat.jpg"
    arr = plt.imread(path)[:, :, :3].astype(np.float64)
    out = apply(arr)

    plt.subplot(1, 2, 1)
    plt.imshow(arr.astype(np.uint8))
    plt.title("Original")
    plt.axis("off")
    plt.subplot(1, 2, 2)
    plt.imshow(out["result"])
    plt.title("Negative")
    plt.axis("off")
    plt.show()
