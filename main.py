import os
import sys
import importlib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# ---------------------------------------------------------------
# Settings: change these paths to your own images
# ---------------------------------------------------------------
IMAGE_NAME = "Goat.jpg"
ORIGINAL_PATH = r"C:\Users\PC\PycharmProjects\PythonProject\Goat.jpg"


def find_image(name=IMAGE_NAME):
    """Look for the image next to main.py, then in every parent folder, then at the original path."""
    folder = HERE
    while True:
        candidate = os.path.join(folder, name)
        if os.path.isfile(candidate):
            return candidate
        parent = os.path.dirname(folder)
        if parent == folder:
            break
        folder = parent
    if os.path.isfile(ORIGINAL_PATH):
        return ORIGINAL_PATH
    raise FileNotFoundError(
        "Could not find " + name + ". Put it next to main.py or set IMAGE_PATH at the top of main.py."
    )


IMAGE_PATH = find_image()    # main image  (or write your own path here)
IMAGE2_PATH = IMAGE_PATH     # 2nd image (used by Matching and Add/Sub)

# (button label, file name without .py)  -> each file has an apply(arr, arr2) function
FILTERS = [
    ("1. Histogram", "1_histogram"),
    ("2. Contrast", "2_contrast"),
    ("3. Brightness", "3_brightness"),
    ("4. Power law", "4_power_law"),
    ("5. Equalization", "5_equ"),
    ("6. Matching", "6_matching"),
    ("7. Add / Sub", "7_add"),
    ("8. Negative", "8_negative"),
]


# ---------------------------------------------------------------
# UI theme
# ---------------------------------------------------------------
BG = "#11111b"        # window background
PANEL = "#1e1e2e"     # image / histogram cards
TEXT = "#cdd6f4"
MUTED = "#7f849c"
BTN = "#313244"
BTN_HOVER = "#45475a"
ACCENT = "#89b4fa"    # active button / highlights
ERROR = "#f38ba8"

DESCRIPTIONS = {
    "1_histogram": "Counts how many pixels have each gray level (0-255).",
    "2_contrast": "Contrast stretching: spreads the gray levels to the full 0-255 range.",
    "3_brightness": "Brightness: adds a constant offset to every gray value.",
    "4_power_law": "Power-law (gamma) correction: brightens dark areas when gamma < 1.",
    "5_equ": "Histogram equalization: flattens the histogram to improve contrast.",
    "6_matching": "Histogram matching: reshapes the histogram to look like the 2nd image.",
    "7_add": "Adds and subtracts the 2nd image (resized with bilinear interpolation).",
    "8_negative": "Negative: inverts every color (255 - value).",
}


def load_rgb(path):
    return plt.imread(path)[:, :, :3].astype(np.float64)


def style_card(ax):
    ax.set_facecolor(PANEL)
    for sp in ax.spines.values():
        sp.set_color(BTN_HOVER)
        sp.set_linewidth(1.2)


def draw(ax, title, data, kind):
    ax.clear()
    style_card(ax)
    if kind == "hist":
        ax.bar(np.arange(256), data, width=1.0, color=ACCENT)
        ax.set_xlim(0, 255)
        ax.set_xlabel("Intensity", color=MUTED, fontsize=9)
        ax.set_ylabel("# Pixels", color=MUTED, fontsize=9)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.grid(axis="y", color=BTN, linewidth=0.6)
        ax.set_axisbelow(True)
    else:
        if kind == "gray":
            ax.imshow(data, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(data)
        ax.set_xticks([])
        ax.set_yticks([])
    ax.set_title(title, color=TEXT, fontsize=12, fontweight="bold", pad=10)


def placeholder(ax, message):
    ax.clear()
    style_card(ax)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.5, 0.5, message, color=MUTED, fontsize=12, ha="center", va="center",
            transform=ax.transAxes)
    ax.set_title("Result", color=TEXT, fontsize=12, fontweight="bold", pad=10)


def main():
    arr = load_rgb(IMAGE_PATH)
    arr2 = load_rgb(IMAGE2_PATH)

    modules = {name: importlib.import_module(name) for _, name in FILTERS}

    fig = plt.figure(figsize=(14, 8), facecolor=BG)
    fig.canvas.manager.set_window_title("Image Filters")

    # ---- header
    fig.text(0.02, 0.945, "Image Filters", color=TEXT, fontsize=20, fontweight="bold", va="center")
    fig.text(0.02, 0.905, os.path.basename(IMAGE_PATH), color=MUTED, fontsize=10, va="center")

    # ---- image panels (positions are changed depending on how many are shown)
    ax_orig = fig.add_axes([0, 0, 1, 1])
    ax_res = fig.add_axes([0, 0, 1, 1])
    ax_extra = fig.add_axes([0, 0, 1, 1])

    X0, X1, Y0, Y1 = 0.25, 0.98, 0.17, 0.84

    def layout(n, gap=0.025):
        w = (X1 - X0 - gap * (n - 1)) / n
        for i, ax in enumerate([ax_orig, ax_res, ax_extra][:n]):
            ax.set_position([X0 + i * (w + gap), Y0, w, Y1 - Y0])
        ax_extra.set_visible(n == 3)

    layout(2)
    draw(ax_orig, "Original", arr.astype(np.uint8), "rgb")
    placeholder(ax_res, "Pick a filter on the left")

    # ---- status line
    status = fig.text(X0, 0.09, "Tip: you can also press the keys 1-8.", color=MUTED, fontsize=11,
                      va="center")

    buttons = {}

    def set_active(active_name):
        for name, btn in buttons.items():
            on = (name == active_name)
            btn.color = ACCENT if on else BTN
            btn.hovercolor = ACCENT if on else BTN_HOVER
            btn.ax.set_facecolor(btn.color)
            btn.label.set_color(BG if on else TEXT)
            btn.label.set_fontweight("bold" if on else "normal")

    def on_click(name):
        label = dict((n, l) for l, n in FILTERS)[name]
        set_active(name)
        status.set_color(MUTED)
        status.set_text("Processing...")
        fig.canvas.draw()
        fig.canvas.flush_events()
        try:
            out = modules[name].apply(arr, arr2)
        except Exception as e:  # show the problem in the window instead of crashing
            status.set_color(ERROR)
            status.set_text("Error: " + str(e))
            fig.canvas.draw_idle()
            return

        draw(ax_res, out["title"], out["result"], out["kind"])
        gap = 0.06 if out["kind"] == "hist" else 0.025   # histogram needs room for its axis labels
        if out["extra"]:
            t, img, k = out["extra"]
            layout(3, gap)
            draw(ax_extra, t, img, k)
        else:
            layout(2, gap)
        status.set_color(TEXT)
        status.set_text(label[3:] + "  -  " + DESCRIPTIONS.get(name, ""))
        fig.canvas.draw_idle()

    # ---- side menu: 8 buttons stacked vertically
    top, bh, gap = 0.84, 0.075, 0.017
    for i, (label, name) in enumerate(FILTERS):
        y = top - bh - i * (bh + gap)
        bax = fig.add_axes([0.02, y, 0.20, bh])
        btn = Button(bax, label, color=BTN, hovercolor=BTN_HOVER)
        btn.label.set_color(TEXT)
        btn.label.set_fontsize(12)
        for sp in bax.spines.values():
            sp.set_visible(False)
        btn.on_clicked(lambda event, n=name: on_click(n))
        buttons[name] = btn

    # keyboard shortcuts 1-8
    def on_key(event):
        if event.key in list("12345678"):
            on_click(FILTERS[int(event.key) - 1][1])

    fig.canvas.mpl_connect("key_press_event", on_key)

    fig._buttons = buttons
    fig._on_click = on_click
    return fig


if __name__ == "__main__":
    main()
    plt.show()
