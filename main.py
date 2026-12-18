import os
import sys
import importlib
import time
import traceback
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox

from uploader import pick_image_path, load_rgb, image_name, pick_save_path, save_zip

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# The images are NOT stored in the code any more: the user uploads them with the buttons
# in the window ('Upload image' and 'Upload 2nd image'). The code for that is in uploader.py.

# The filter files (in the folders 'histogram', 'operations', 'frequency' and 'restoration'), in menu order.
# Every file has NAME, INFO and apply(arr, arr2) -> list of (title, data, kind) to display.
FILTER_FILES = [
    "histogram.1_histogram",
    "operations.2_contrast",
    "operations.3_brightness",
    "operations.4_power_law",
    "histogram.5_equ",
    "histogram.6_matching",
    "operations.7_add",
    "operations.8_negative",
    "operations.9_gray",
    "operations.10_rgb_split",
    "operations.11_zoom_nearest",
    "operations.12_zoom_bilinear",
    "operations.13_smoothing",
    "operations.14_quantization",
    "operations.15_filters",
    "operations.16_edge_detection",
    "operations.17_sharpening",
    "operations.18_unsharp_masking",
    "frequency.19_fft",
    "frequency.20_lowpass",
    "frequency.21_highpass",
    "restoration.22_add_noise",
    "restoration.23_remove_noise",
]

# Extra filters that are NOT in the course PDFs. They get their own section in the menu.
EXTRA_FILES = [
    "extra.24_compression",
    "extra.25_cartoon",
]
VISIBLE = 8   # how many buttons fit on screen, the menu scrolls for the rest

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
EXTRA_BTN = "#3b3050"       # the extra section has its own colors
EXTRA_HOVER = "#51426b"
EXTRA_ACCENT = "#cba6f7"
ERROR = "#f38ba8"


def style_card(ax):
    ax.set_facecolor(PANEL)
    for sp in ax.spines.values():
        sp.set_color(BTN_HOVER)
        sp.set_linewidth(1.2)


def draw(ax, title, data, kind):
    ax.clear()
    style_card(ax)
    if kind == "hist":
        ax.set_aspect("auto")       # an image before it leaves aspect = "equal", clear() doesn't reset it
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
        ax.set_aspect("equal")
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
    # the uploaded images; arr2 (used by Matching and Add/Sub) follows the main image until a 2nd one is uploaded
    state = {"arr": None, "arr2": None, "name": None, "name2": None, "own2": False}

    modules = [importlib.import_module(name) for name in FILTER_FILES + EXTRA_FILES]
    count = len(modules)
    core = len(FILTER_FILES)
    rows = count + 1                                   # + one row for the 'EXTRA' header
    row_of = [i if i < core else i + 1 for i in range(count)]
    is_extra = [i >= core for i in range(count)]

    fig = plt.figure(figsize=(14, 8), facecolor=BG)
    fig.canvas.manager.set_window_title("Image Filters")

    # ---- header
    fig.text(0.02, 0.945, "Image Filters", color=TEXT, fontsize=20, fontweight="bold", va="center")
    file_label = fig.text(0.02, 0.905, "No image yet", color=MUTED, fontsize=10, va="center")

    # ---- panels: the original + up to 5 results (positions depend on how many are shown)
    axes = [fig.add_axes([0, 0, 1, 1]) for _ in range(6)]
    X0, X1, Y0, Y1 = 0.25, 0.98, 0.17, 0.84

    def layout(n, gap=0.025):
        cols = n if n <= 4 else 3                     # more than 4 panels: 2 rows of 3
        rows = 1 if n <= 4 else 2
        row_gap = 0.09
        w = (X1 - X0 - gap * (cols - 1)) / cols
        h = (Y1 - Y0 - row_gap * (rows - 1)) / rows
        for i, ax in enumerate(axes):
            ax.set_visible(i < n)
            if i < n:
                r, c = divmod(i, cols)
                ax.set_position([X0 + c * (w + gap), Y1 - h - r * (h + row_gap), w, h])

    layout(2)
    placeholder(axes[0], "Click 'Upload image' to start")
    axes[0].set_title("Original", color=TEXT, fontsize=12, fontweight="bold", pad=10)
    placeholder(axes[1], "Pick a filter on the left")

    status = fig.text(X0, 0.09, "Upload an image first, then pick a filter. Scroll the menu with the mouse wheel or Up / Down keys.",
                      color=MUTED, fontsize=11, va="center")

    # ---------------------------------------------------------------
    # Side menu with smooth scrolling
    #   cur    = where the menu is now (in rows, can be 2.37 while it glides)
    #   target = where the mouse wheel wants it to be
    # While it glides, only the menu area is redrawn (blitting), so it stays fast.
    # ---------------------------------------------------------------
    top, bh, gap = 0.84, 0.075, 0.017
    pitch = bh + gap
    max_offset = max(0, rows - VISIBLE)
    menu = {"cur": 0.0, "target": 0.0, "active": None, "running": False, "last": 0.0,
            "bg": None, "bbox": None}
    buttons = []

    def place_buttons():
        for i, btn in enumerate(buttons):
            row = row_of[i] - menu["cur"]
            btn.ax.set_visible(-1 < row < VISIBLE)                  # also shown while sliding in / out
            btn.set_active(-0.01 <= row <= VISIBLE - 0.99)          # only whole buttons react to clicks
            btn.ax.set_position([0.02, top - bh - row * pitch, 0.20, bh])
        row = core - menu["cur"]                                    # the 'EXTRA' header
        header.set_visible(-1 < row < VISIBLE)
        header.set_position([0.02, top - bh - row * pitch, 0.20, bh])
        thumb.set_y(menu["cur"] / rows)
        thumb.set_height(VISIBLE / rows)

    def draw_menu():
        for ax in menu_axes:
            if ax.get_visible():
                fig.draw_artist(ax)

    def on_draw(event):
        # after every normal draw: remember the background behind the menu, then draw the menu on it
        region = Bbox.from_extents(0, top - VISIBLE * pitch + gap - 0.003, 0.24, top + 0.003)
        menu["bbox"] = fig.transFigure.transform_bbox(region)
        menu["bg"] = fig.canvas.copy_from_bbox(menu["bbox"])
        draw_menu()

    def refresh_menu():
        if menu["bg"] is None:                       # window not drawn yet
            fig.canvas.draw_idle()
            return
        fig.canvas.restore_region(menu["bg"])
        draw_menu()
        fig.canvas.blit(menu["bbox"])

    def tick():
        now = time.perf_counter()
        dt = min(now - menu["last"], 0.1)
        menu["last"] = now
        diff = menu["target"] - menu["cur"]
        if abs(diff) < 0.005:                        # arrived
            menu["cur"] = menu["target"]
            menu["running"] = False
            timer.stop()
        else:                                        # ease out: big steps first, small steps at the end
            menu["cur"] += diff * (1 - np.exp(-dt * 14))
        place_buttons()
        refresh_menu()

    def scroll_to(target):
        menu["target"] = float(np.clip(target, 0, max_offset))
        if not fig.canvas.supports_blit:             # no fast redraw available: just jump
            menu["cur"] = float(round(menu["target"]))
            place_buttons()
            fig.canvas.draw_idle()
        elif not menu["running"]:
            menu["running"] = True
            menu["last"] = time.perf_counter()
            timer.start()

    def set_active(index):
        menu["active"] = index
        for i, btn in enumerate(buttons):
            on = (i == index)
            accent, base, hover = (EXTRA_ACCENT, EXTRA_BTN, EXTRA_HOVER) if is_extra[i] else (ACCENT, BTN, BTN_HOVER)
            btn.color = accent if on else base
            btn.hovercolor = accent if on else hover
            btn.ax.set_facecolor(btn.color)
            btn.label.set_color(BG if on else TEXT)
            btn.label.set_fontweight("bold" if on else "normal")

    def on_click(index):
        module = modules[index]
        set_active(index)
        dax.set_visible(hasattr(module, "export"))
        if state["arr"] is None:
            status.set_color(ERROR)
            status.set_text("Upload an image first (button at the bottom left).")
            fig.canvas.draw_idle()
            return
        status.set_color(MUTED)
        status.set_text("Processing...")
        fig.canvas.draw()
        fig.canvas.flush_events()
        try:
            panels = module.apply(state["arr"], state["arr2"])
        except Exception as e:  # show the problem in the window instead of crashing
            traceback.print_exc()
            status.set_color(ERROR)
            status.set_text("Error: " + str(e))
            fig.canvas.draw_idle()
            return

        gap_w = 0.06 if any(kind == "hist" for _, _, kind in panels) else 0.025   # room for histogram labels
        layout(len(panels) + 1, gap_w)
        for ax, (title, data, kind) in zip(axes[1:], panels):
            draw(ax, title, data, kind)
        status.set_color(TEXT)
        status.set_text(str(index + 1) + ". " + module.NAME + "  -  " + module.INFO)
        fig.canvas.draw_idle()

    # ---------------------------------------------------------------
    # Upload buttons (the file dialog itself lives in uploader.py)
    # ---------------------------------------------------------------
    def upload(second):
        path = pick_image_path("Choose the 2nd image" if second else "Choose an image")
        if not path:
            return                                   # cancelled
        try:
            img = load_rgb(path)
        except Exception as e:
            traceback.print_exc()
            status.set_color(ERROR)
            status.set_text("Could not open that file: " + str(e))
            fig.canvas.draw_idle()
            return

        if second:
            state.update(arr2=img, name2=image_name(path), own2=True)
        else:
            state.update(arr=img, name=image_name(path))
            if not state["own2"]:
                state.update(arr2=img, name2=None)
            draw(axes[0], "Original", img.astype(np.uint8), "rgb")

        label = state["name"] or "No image yet"
        if state["own2"]:
            label += "   |   2nd image: " + state["name2"]
        file_label.set_text(label)

        if state["arr"] is None:
            fig.canvas.draw_idle()
        elif menu["active"] is not None:
            on_click(menu["active"])                 # run the chosen filter again on the new image
        else:
            layout(2)
            placeholder(axes[1], "Pick a filter on the left")
            status.set_color(TEXT)
            status.set_text("Loaded " + image_name(path) + ". Now pick a filter on the left.")
            fig.canvas.draw_idle()

    upload_buttons = []
    for text, second, x in (("Upload image", False, 0.02), ("Upload 2nd image", True, 0.122)):
        uax = fig.add_axes([x, 0.03, 0.098, 0.06])
        ub = Button(uax, text, color=ACCENT if not second else BTN, hovercolor=BTN_HOVER if second else "#b4befe")
        ub.label.set_color(BG if not second else TEXT)
        ub.label.set_fontsize(10)
        ub.label.set_fontweight("bold")
        for sp in uax.spines.values():
            sp.set_visible(False)
        ub.on_clicked(lambda event, sec=second: upload(sec))
        upload_buttons.append(ub)
    fig._upload_buttons = upload_buttons
    fig._upload = upload

    # ---------------------------------------------------------------
    # Download button: only shown for filters that can save a real file (they have an export function)
    # ---------------------------------------------------------------
    def download():
        index = menu["active"]
        if index is None or state["arr"] is None or not hasattr(modules[index], "export"):
            return
        stem = os.path.splitext(state["name"])[0]
        status.set_color(MUTED)
        status.set_text("Preparing the files...")
        fig.canvas.draw()
        fig.canvas.flush_events()
        try:
            files = modules[index].export(state["arr"], state["arr2"], stem)
            path = pick_save_path("Save the zip file", stem + "_" + modules[index].NAME.lower() + ".zip")
            if not path:
                status.set_text("Download cancelled.")
                fig.canvas.draw_idle()
                return
            size = save_zip(path, files)
        except Exception as e:
            traceback.print_exc()
            status.set_color(ERROR)
            status.set_text("Could not save the zip: " + str(e))
            fig.canvas.draw_idle()
            return
        status.set_color(TEXT)
        status.set_text("Saved " + os.path.basename(path) + " (" + str(round(size / 1024)) + " KB, "
                        + str(len(files)) + " files).")
        fig.canvas.draw_idle()

    dax = fig.add_axes([0.80, 0.015, 0.18, 0.055])
    download_btn = Button(dax, "Download zip", color=EXTRA_ACCENT, hovercolor="#dcc6fa")
    download_btn.label.set_color(BG)
    download_btn.label.set_fontsize(10)
    download_btn.label.set_fontweight("bold")
    for sp in dax.spines.values():
        sp.set_visible(False)
    download_btn.on_clicked(lambda event: download())
    dax.set_visible(False)
    fig._download_button = download_btn
    fig._download = download

    for i, module in enumerate(modules):
        bax = fig.add_axes([0.02, 0.5, 0.20, bh])
        btn = Button(bax, str(i + 1) + ". " + module.NAME,
                     color=EXTRA_BTN if is_extra[i] else BTN, hovercolor=EXTRA_HOVER if is_extra[i] else BTN_HOVER)
        btn.label.set_color(TEXT)
        btn.label.set_fontsize(12)
        for sp in bax.spines.values():
            sp.set_visible(False)
        btn.on_clicked(lambda event, n=i: on_click(n))
        buttons.append(btn)

    # scrollbar next to the menu
    sax = fig.add_axes([0.228, top - VISIBLE * pitch + gap, 0.006, VISIBLE * pitch - gap])
    sax.set_xlim(0, 1)
    sax.set_ylim(1, 0)
    sax.axis("off")
    sax.add_patch(Rectangle((0, 0), 1, 1, color=BTN))
    thumb = Rectangle((0, 0), 1, VISIBLE / rows, color=MUTED)
    sax.add_patch(thumb)
    sax.set_visible(rows > VISIBLE)

    # header of the extra section (a row in the menu that is not a button)
    header = fig.add_axes([0.02, 0.5, 0.20, bh])
    header.axis("off")
    header.add_patch(Rectangle((0, 0.12), 1, 0.04, color=EXTRA_ACCENT, transform=header.transAxes))
    header.text(0, 0.62, "EXTRA", color=EXTRA_ACCENT, fontsize=12, fontweight="bold", va="center")
    header.text(0.30, 0.62, "not from the PDFs", color=MUTED, fontsize=9, va="center")

    # the menu is drawn separately from the rest of the window (that is what makes it fast)
    menu_axes = [b.ax for b in buttons] + [sax, header]
    for ax in menu_axes:
        ax.set_animated(True)

    timer = fig.canvas.new_timer(interval=16)        # ~60 frames per second
    timer.add_callback(tick)

    # mouse wheel scrolls the menu, Up / Down keys pick the previous / next filter
    def on_scroll(event):
        scroll_to(menu["target"] - event.step)

    def on_key(event):
        if event.key in ("up", "down"):
            current = menu["active"] if menu["active"] is not None else (-1 if event.key == "down" else count)
            new = int(np.clip(current + (1 if event.key == "down" else -1), 0, count - 1))
            if row_of[new] < menu["target"]:
                scroll_to(row_of[new])
            elif row_of[new] > menu["target"] + VISIBLE - 1:
                scroll_to(row_of[new] - VISIBLE + 1)
            on_click(new)

    fig.canvas.mpl_connect("draw_event", on_draw)
    fig.canvas.mpl_connect("scroll_event", on_scroll)
    fig.canvas.mpl_connect("key_press_event", on_key)

    place_buttons()
    fig._buttons = buttons
    fig._menu = menu
    fig._menu_axes = menu_axes
    fig._on_click = on_click
    fig._tick = tick
    return fig


if __name__ == "__main__":
    main()
    plt.show()
