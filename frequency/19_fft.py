import numpy as np

NAME = "FFT"
INFO = "2D Fourier transform: log spectrum, phase, and the inverse transform (back to the image)."


def apply(arr, arr2):
    gray = np.round(0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])

    F = np.fft.fftshift(np.fft.fft2(gray))                  # low frequencies in the center

    spectrum = np.log(1 + np.abs(F))
    spectrum = spectrum / spectrum.max() * 255
    phase = (np.angle(F) + np.pi) / (2 * np.pi) * 255
    back = np.real(np.fft.ifft2(np.fft.ifftshift(F)))

    return [("Spectrum (log)", spectrum.astype(np.uint8), "gray"),
            ("Phase", phase.astype(np.uint8), "gray"),
            ("Inverse FFT", np.clip(back, 0, 255).astype(np.uint8), "gray")]
