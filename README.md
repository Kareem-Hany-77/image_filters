# Image Filters

A small desktop app for learning **digital image processing**. Upload a picture, pick a filter from the menu and see the result next to your original image.

The filters are short and written with plain **NumPy**. Compression also uses `zlib` (part of Python) to pack the bytes.

![Screenshot](screenshot.png)

## Features

- 25 image filters, each in its own short file: 23 from the course PDFs plus 2 extras (compression and a cartoon filter)
- Upload any picture from your computer (`.jpg`, `.png`, `.bmp`, ...)
- Original and results shown side by side (some filters show a histogram or up to 5 results at once)
- Dark interface with a smooth scrolling menu, where the extra filters have their own section

## The filters

| # | Filter | What it does | Folder |
|---|--------|--------------|--------|
| 1 | Histogram | Counts how many pixels have each gray level (0-255) | `histogram` |
| 2 | Contrast | Contrast stretching to the full 0-255 range | `operations` |
| 3 | Brightness | Adds 60 to every gray level | `operations` |
| 4 | Power law | Gamma correction (gamma = 0.5) | `operations` |
| 5 | Equalization | Histogram equalization (shows the new histogram too) | `histogram` |
| 6 | Matching | Histogram matching to a second image | `histogram` |
| 7 | Add / Sub | Adds and subtracts a second image | `operations` |
| 8 | Negative | Inverts every color (255 - value) | `operations` |
| 9 | Gray scale | `0.299 R + 0.587 G + 0.114 B` | `operations` |
| 10 | RGB split | Shows the red, green and blue channels | `operations` |
| 11 | Zoom 0-order | Zooms a 30x30 area x10, nearest neighbour (reverse mapping) | `operations` |
| 12 | Zoom 1-order | Zooms a 30x30 area x10, bilinear (reverse mapping) | `operations` |
| 13 | Smoothing | Gaussian smoothing (sigma = 2) | `operations` |
| 14 | Quantization | Reduces the gray levels to 16, 4 and 2 | `operations` |
| 15 | Spatial filters | 3x3 mean, weighted mean, median, min and max | `operations` |
| 16 | Edge detection | Laplacian (point detection) and line masks: horizontal, vertical, +45, -45 | `operations` |
| 17 | Sharpening | Laplacian sharpening with 4 and 8 neighbours | `operations` |
| 18 | Unsharp masking | Unsharp masking (k = 1) and high-boost (k = 3) | `operations` |
| 19 | FFT | Fourier transform: log spectrum, phase and inverse transform | `frequency` |
| 20 | Low-pass | Ideal, Butterworth (order 2) and Gaussian, cutoff 40 | `frequency` |
| 21 | High-pass | Ideal, Butterworth (order 2) and Gaussian, cutoff 40 | `frequency` |
| 22 | Add noise | Salt & pepper (5%) and Gaussian (sigma = 25) noise | `restoration` |
| 23 | Remove noise | Adds Gaussian noise, then cleans it with a geometric mean and a mid-point filter | `restoration` |
| 24 | Compression | Real **DCT compression** (like JPEG: 8x8 blocks, quantization, lzma): the file gets much smaller for any picture type, with a little detail lost. **Download zip** saves the compressed file | `extra` |
| 25 | Cartoon | Shows your picture in cartoon style: smooth flat colors (edge-preserving smoothing plus a few brightness steps) with clean dark outlines | `extra` |

Filters 24 and 25 are **extras that are not in the course PDFs**. In the app they sit in their own purple **EXTRA** section at the end of the menu.

Notes:

- Filters 2-6 and 13-22 work on the **gray** version of the picture. Filters 7, 8, 10, 11, 12, 24 and 25 keep the colors. Filter 23 adds noise to the gray picture and cleans it.
- *Compression* is real and **lossy**: the picture is split into 8x8 blocks, each block goes through a DCT, the coefficients are quantized (high frequencies are rounded much harder, the eye hardly sees them) and the numbers are packed with `lzma`. Colors are stored at half size. A lossless method cannot make a `.jpg` smaller (the pixels of a jpg are already the result of lossy compression), which is why this one is lossy. The title shows the real file size and the PSNR. Change `QUALITY` at the top of the file (1-100, default 40) for a smaller file or a better picture. Click **Download zip** (bottom right, only shown for this filter) to save the `.cmp` file, the restored picture (same type you uploaded) and `decompress.py` (`python decompress.py picture.cmp`, or `python decompress.py picture.cmp new.bmp` for any other type).
- The zoom filters automatically pick the most detailed 30x30 area of the picture.
- *Matching* and *Add / Sub* use a second picture, which is the same picture unless you upload a different one (see [Using the app](#using-the-app)).
- The noise filters always add the same noise (fixed random seed), so you get the same result every time.

## Project structure

```
image_filters/
├── main.py              # the app: window, menu, drawing
├── uploader.py          # the "open file" / "save as" windows, image loading, zip saving
├── README.md
├── screenshot.png
├── histogram/           # filters that work on the histogram
│   ├── 1_histogram.py
│   ├── 5_equ.py
│   └── 6_matching.py
├── operations/          # filters that work on the pixels and their neighbours
│   ├── 2_contrast.py
│   ├── 3_brightness.py
│   ├── 4_power_law.py
│   ├── 7_add.py
│   ├── 8_negative.py
│   ├── 9_gray.py
│   ├── 10_rgb_split.py
│   ├── 11_zoom_nearest.py
│   ├── 12_zoom_bilinear.py
│   ├── 13_smoothing.py
│   ├── 14_quantization.py
│   ├── 15_filters.py
│   ├── 16_edge_detection.py
│   ├── 17_sharpening.py
│   └── 18_unsharp_masking.py
├── frequency/           # filters that work in the frequency domain (Fourier)
│   ├── 19_fft.py
│   ├── 20_lowpass.py
│   └── 21_highpass.py
├── restoration/         # noise
│   ├── 22_add_noise.py
│   └── 23_remove_noise.py
└── extra/               # extras that are not in the course PDFs (own section in the menu)
    ├── 24_compression.py
    └── 25_cartoon.py
```

`main.py` only builds the interface and calls the filters. **All the filter logic lives inside the filter files.**

## Requirements

- Python 3.9 or newer
- NumPy
- Matplotlib (this also installs Pillow, which is used to read the picture)

```bash
pip install numpy matplotlib
```

Tested with Python 3.12 and Matplotlib 3.11.

## How to run

1. Download or clone the whole project (keep the folders together).
2. Open a terminal in the `image_filters` folder.
3. Run:

```bash
python main.py
```

## Using the app

1. Click **Upload image** (bottom left) and choose a picture.
2. Click a filter in the menu.
3. Optional: click **Download zip** (only for filters that can save files, at the moment *Compression*).
4. Optional: click **Upload 2nd image** to choose the second picture used by *Matching* and *Add / Sub*. Without it, the first picture is used twice, so *Matching* changes nothing and *Subtract* gives a black image.

If you upload a new picture while a filter is selected, that filter is applied to the new picture right away.

| Action | How |
|--------|-----|
| Apply a filter | Click its button |
| Scroll the menu | Mouse wheel |
| Previous / next filter | `Up` / `Down` arrow keys |

Pictures are not stored in the project. Very big photos are shrunk to 1200 pixels on the longest side so the filters stay fast. You can change this with `MAX_SIDE` at the top of `uploader.py`.

## Adding your own filter

1. Create a file in one of the folders, for example `operations/26_sepia.py`.
2. Give it a `NAME`, an `INFO` text and an `apply` function:

```python
import numpy as np

NAME = "Half bright"
INFO = "Makes the image half as bright."


def apply(arr, arr2):
    # arr  = the main image   (height x width x 3, values 0-255, float)
    # arr2 = the second image (same format)
    result = (arr / 2).astype(np.uint8)
    return [("Half bright", result, "rgb")]
```

`apply` returns a list of panels `(title, data, kind)` to show next to the original (up to 5). `kind` is:

| kind | data |
|------|------|
| `"rgb"` | a color image |
| `"gray"` | a 2D gray image (values 0-255) |
| `"hist"` | 256 numbers, drawn as a histogram |

3. Add its name to the `FILTER_FILES` list in `main.py`:

```python
"operations.26_sepia",
```

To put it in the purple **EXTRA** section instead, add it to the `EXTRA_FILES` list.

Optional: if your filter file also has a function `export(arr, arr2, name)` that returns `{file name: bytes}`, the **Download zip** button appears for it and saves those files in a zip (this is how *Compression* works).

## Troubleshooting

**The buttons do nothing in PyCharm**
PyCharm can show plots in its own side panel, which is not interactive. Turn off *Settings > Tools > Python Scientific > Show plots in tool window*, or run `python main.py` from a normal terminal.

**No file window opens when I click Upload**
The file window needs `tkinter`. It comes with Python on Windows and macOS. On Linux install it with `sudo apt install python3-tk`. Without it, the program asks for the picture path in the terminal instead.

**The menu jumps instead of gliding**
Your Matplotlib or backend does not support fast partial redraws. Everything still works, only the smooth scrolling is lost. Updating Matplotlib (`pip install -U matplotlib`) usually fixes it.

**The Add / Sub button feels slow**
This only happens when the second picture has a different size than the first, because it has to be resized pixel by pixel.
