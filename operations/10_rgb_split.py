NAME = "RGB split"
INFO = "Splits the image into its red, green and blue channels."


def apply(arr, arr2):
    return [("Red", arr[:, :, 0], "gray"),
            ("Green", arr[:, :, 1], "gray"),
            ("Blue", arr[:, :, 2], "gray")]
