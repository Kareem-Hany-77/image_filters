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

from uploader import pick_image_path, load_rgb, image_name

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# The images are NOT stored in the code any more: the user uploads them with the buttons
# in the window ('Upload image' and 'Upload 2nd image'). The code for that is in uploader.py.

# The filter files (in the folders 'histogram' and 'operations'), in menu order.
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

    modules = [importlib.import_module(name) for name in FILTER_FILES]
    count = len(modules)

    fig = plt.figure(figsize=(14, 8), facecolor=BG)
    fig.canvas.manager.set_window_title("Image Filters")

    # ---- header
    fig.text(0.02, 0.945, "Image Filters", color=TEXT, fontsize=20, fontweight="bold", va="center")
    file_label = fig.text(0.02, 0.905, "No image yet", color=MUTED, fontsize=10, va="center")

    # ---- panels: the original + up to 3 results (positions depend on how many are shown)
    axes = [fig.add_axes([0, 0, 1, 1]) for _ in range(4)]
    X0, X1, Y0, Y1 = 0.25, 0.98, 0.17, 0.84

    def layout(n, gap=0.025):
        w = (X1 - X0 - gap * (n - 1)) / n
        for i, ax in enumerate(axes):
            ax.set_visible(i < n)
            if i < n:
                ax.set_position([X0 + i * (w + gap), Y0, w, Y1 - Y0])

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
    max_offset = max(0, count - VISIBLE)
    menu = {"cur": 0.0, "target": 0.0, "active": None, "running": False, "last": 0.0,
            "bg": None, "bbox": None}
    buttons = []

    def place_buttons():
        for i, btn in enumerate(buttons):
            row = i - menu["cur"]
            btn.ax.set_visible(-1 < row < VISIBLE)                  # also shown while sliding in / out
            btn.set_active(-0.01 <= row <= VISIBLE - 0.99)          # only whole buttons react to clicks
            btn.ax.set_position([0.02, top - bh - row * pitch, 0.20, bh])
        thumb.set_y(menu["cur"] / count)
        thumb.set_height(VISIBLE / count)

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
            btn.color = ACCENT if on else BTN
            btn.hovercolor = ACCENT if on else BTN_HOVER
            btn.ax.set_facecolor(btn.color)
            btn.label.set_color(BG if on else TEXT)
            btn.label.set_fontweight("bold" if on else "normal")

    def on_click(index):
        module = modules[index]
        set_active(index)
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

    for i, module in enumerate(modules):
        bax = fig.add_axes([0.02, 0.5, 0.20, bh])
        btn = Button(bax, str(i + 1) + ". " + module.NAME, color=BTN, hovercolor=BTN_HOVER)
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
    thumb = Rectangle((0, 0), 1, VISIBLE / count, color=MUTED)
    sax.add_patch(thumb)
    sax.set_visible(count > VISIBLE)

    # the menu is drawn separately from the rest of the window (that is what makes it fast)
    menu_axes = [b.ax for b in buttons] + [sax]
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
            if new < menu["target"]:
                scroll_to(new)
            elif new > menu["target"] + VISIBLE - 1:
                scroll_to(new - VISIBLE + 1)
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
