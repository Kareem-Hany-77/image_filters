# Image Filters

A small desktop app for learning **digital image processing**. Pick a filter from the menu and see the result next to your original image.

All filters are written from scratch with plain **NumPy**, so the code is short and easy to read.

![Screenshot](screenshot.png)

## Features

- 13 image filters, each in its own short file
- Original image and result shown side by side (some filters show extra panels, like a histogram)
- Dark interface with a smooth scrolling menu
- Works with any `.jpg` / `.png` picture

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

The zoom filters automatically pick the most detailed 30x30 area of the picture. Matching and Add / Sub use a second image, which is the same picture by default (see [Using your own pictures](#using-your-own-pictures)).

## Project structure

```
image_filters/
├── main.py              # the app: window, menu, drawing
├── pic/
│   └── Goat.jpg         # the picture used by the app
├── histogram/           # filters that work on the histogram
│   ├── 1_histogram.py
│   ├── 5_equ.py
│   └── 6_matching.py
└── operations/          # all the other filters
    ├── 2_contrast.py
    ├── 3_brightness.py
    ├── 4_power_law.py
    ├── 7_add.py
    ├── 8_negative.py
    ├── 9_gray.py
    ├── 10_rgb_split.py
    ├── 11_zoom_nearest.py
    ├── 12_zoom_bilinear.py
    └── 13_smoothing.py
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

### Controls

| Action | How |
|--------|-----|
| Apply a filter | Click its button |
| Scroll the menu | Mouse wheel over the window |
| Previous / next filter | `Up` / `Down` arrow keys |

## Using your own pictures

- **Main picture:** put your image in the `pic` folder and change `IMAGE_NAME` at the top of `main.py`, or write a full path on the `IMAGE_PATH` line.
- **Second picture** (for *Matching* and *Add / Sub*): set `IMAGE2_PATH` at the top of `main.py`. By default it is the same picture, so *Matching* changes nothing and *Subtract* gives a black image. Use a different picture to see them properly.

If the picture is not found in `pic`, the app also looks next to `main.py` and in the parent folders before giving up.

## Adding your own filter

1. Create a file in `histogram` or `operations`, for example `operations/14_sepia.py`.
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

`apply` returns a list of panels `(title, data, kind)` to show next to the original (up to 3). `kind` is:

| kind | data |
|------|------|
| `"rgb"` | a color image |
| `"gray"` | a 2D gray image (values 0-255) |
| `"hist"` | 256 numbers, drawn as a histogram |

3. Add its name to the `FILTER_FILES` list in `main.py`:

```python
"operations.14_sepia",
```

## Troubleshooting

**`Could not find Goat.jpg`**
Keep the `pic` folder next to `main.py`, or point `IMAGE_PATH` to your picture.

**The buttons do nothing in PyCharm**
PyCharm can show plots in its own side panel, which is not interactive. Turn off *Settings > Tools > Python Scientific > Show plots in tool window*, or run `python main.py` from a normal terminal.

**The menu jumps instead of gliding**
Your Matplotlib or backend does not support fast partial redraws. Everything still works, only the smooth scrolling is lost. Updating Matplotlib (`pip install -U matplotlib`) usually fixes it.

**The Add / Sub button feels slow**
This only happens when the second picture has a different size than the first, because it has to be resized pixel by pixel.
