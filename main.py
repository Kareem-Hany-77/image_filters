import os
import sys
import importlib
import time
import traceback
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.transforms import Bbox

from uploader import pick_image_path, load_rgb, image_name, pick_save_path, save_zip

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# The images are NOT stored in the code: the user uploads them with the buttons
# in the window ('Upload Image' and '2nd Image'). The code for that is in uploader.py.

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

VISIBLE = 9  # how many rows fit on screen; the sidebar scrolls smoothly for the rest

# ---------------------------------------------------------------
# Obsidian Studio Pro Theme
# ---------------------------------------------------------------
BG           = "#0d1017"   # deep studio canvas
SIDEBAR_BG   = "#111520"   # left navigation rail
HEADER_BG    = "#111520"   # top toolbar
HEADER_PILL  = "#181f2f"   # subtle pill surface in header
CARD_BG      = "#151a26"   # image / histogram cards
BORDER       = "#22293b"   # subtle structural hairlines
BORDER_HI    = "#313d58"   # elevated border
TEXT         = "#eef2ff"   # crisp primary white-blue
MUTED        = "#8892ad"   # secondary labels
DIM          = "#555f7a"   # subtle hints / badges

BTN          = "#161b29"   # default filter button
BTN_HOVER    = "#1f273b"   # hover filter button
ACCENT       = "#38bdf8"   # electric sky active accent
ACCENT_HOVER = "#7dd3fc"
EXTRA_BTN    = "#1d172c"   # extra section base
EXTRA_HOVER  = "#2a2141"
EXTRA_ACCENT = "#a78bfa"   # soft violet extra accent
EXTRA_HOVER2 = "#c4b5fd"
SUCCESS      = "#34d399"   # ready / saved indicator
ERROR        = "#fb7185"   # error coral

# Unified accent colors: clean sky blue for all 23 core filters, soft violet for the 2 EXTRA filters
CAT_COLORS = {
    "histogram":   ACCENT,
    "operations":  ACCENT,
    "frequency":   ACCENT,
    "restoration": ACCENT,
    "extra":       EXTRA_ACCENT,
}


def get_category(module_path):
    return module_path.split(".")[0]


def style_card(ax, border_color=BORDER):
    ax.set_facecolor(CARD_BG)
    for sp in ax.spines.values():
        sp.set_color(border_color)
        sp.set_linewidth(1.1)


def set_card_title(ax, title, is_original=False):
    """Draw a polished pill-style label header cleanly above each image card."""
    badge_bg = "#12263a" if is_original else HEADER_PILL
    badge_edge = ACCENT if is_original else BORDER_HI
    fg = ACCENT if is_original else TEXT
    prefix = "●  " if is_original else ""
    ax.set_title(
        f"{prefix}{title.upper()}",
        color=fg,
        fontsize=8.6,
        fontweight="bold",
        pad=14,
        loc="left",
        bbox=dict(
            boxstyle="square,pad=0.30",
            facecolor=badge_bg,
            edgecolor=badge_edge,
            linewidth=0.85,
        ),
    )


def draw_panel(ax, title, data, kind, is_original=False):
    ax.clear()
    style_card(ax, BORDER_HI if is_original else BORDER)
    if kind == "hist":
        ax.set_aspect("auto")
        x = np.arange(256)
        ax.fill_between(x, data, color=ACCENT, alpha=0.22, linewidth=0)
        ax.plot(x, data, color=ACCENT, linewidth=1.25)
        ax.set_xlim(0, 255)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Intensity (0–255)", color=MUTED, fontsize=8.5, labelpad=4)
        ax.set_ylabel("Pixels", color=MUTED, fontsize=8.5, labelpad=4)
        ax.tick_params(colors=MUTED, labelsize=7.5, length=3, width=0.8)
        ax.grid(axis="y", color=BORDER, linewidth=0.7, linestyle="--", alpha=0.7)
        ax.set_axisbelow(True)
    else:
        if kind == "gray":
            ax.imshow(data, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(data)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    set_card_title(ax, title, is_original=is_original)


def draw_placeholder(ax, heading, subtitle, title="PREVIEW", is_original=False):
    ax.clear()
    style_card(ax, BORDER)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.5, 0.54, heading, color=TEXT, fontsize=11.5, fontweight="bold",
            ha="center", va="center", transform=ax.transAxes)
    ax.text(0.5, 0.44, subtitle, color=MUTED, fontsize=9,
            ha="center", va="center", transform=ax.transAxes)
    set_card_title(ax, title, is_original=is_original)


def make_rounded_header_button(fig, rect, label, bg_color, hover_color, fg_color, edge_color=None, fontsize=9.0):
    """Build a crisp rounded pill button for the top header bar."""
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    edge = edge_color if edge_color is not None else bg_color
    patch = Rectangle(
        (0.01, 0.04), 0.98, 0.92,
        facecolor=bg_color, edgecolor=edge, linewidth=0.9,
        transform=ax.transAxes,
    )
    ax.add_patch(patch)
    txt = ax.text(0.5, 0.5, label, color=fg_color, fontsize=fontsize,
                  fontweight="bold", ha="center", va="center", transform=ax.transAxes)

    callbacks = []
    hovered = {"on": False}

    def on_move(event):
        if not ax.get_visible():
            return
        inside = (event.inaxes == ax)
        if inside != hovered["on"]:
            hovered["on"] = inside
            patch.set_facecolor(hover_color if inside else bg_color)
            if inside and edge_color == BORDER_HI:
                patch.set_edgecolor(ACCENT)
            else:
                patch.set_edgecolor(edge)
            fig.canvas.draw_idle()

    def on_press(event):
        if ax.get_visible() and event.inaxes == ax and event.button == 1:
            for cb in callbacks:
                cb(event)

    fig.canvas.mpl_connect("motion_notify_event", on_move)
    fig.canvas.mpl_connect("button_press_event", on_press)

    class _PillHandle:
        def __init__(self, ax, patch, label):
            self.ax = ax
            self.patch = patch
            self.label = label
        def on_clicked(self, fn):
            callbacks.append(fn)

    return ax, _PillHandle(ax, patch, txt)


def main():
    # Disable default matplotlib toolbar clutter for a clean native studio look
    plt.rcParams["toolbar"] = "None"

    state = {
        "arr": None,
        "arr2": None,
        "name": None,
        "name2": None,
        "own2": False,
        "panel_data": {},  # ax -> numpy array for live RGB hover readout
    }

    all_paths = FILTER_FILES + EXTRA_FILES
    modules = [importlib.import_module(name) for name in all_paths]
    categories = [get_category(p) for p in all_paths]
    count = len(modules)
    core = len(FILTER_FILES)
    rows = count + 1  # + 1 row for the 'EXTRA' divider header
    row_of = [i if i < core else i + 1 for i in range(count)]
    is_extra = [i >= core for i in range(count)]

    fig = plt.figure(figsize=(15.5, 8.8), facecolor=BG)
    try:
        fig.canvas.manager.set_window_title("Image Filters Studio Pro")
    except Exception:
        pass

    # ---------------------------------------------------------------
    # Structural background chrome (drawn once in figure coords)
    # ---------------------------------------------------------------
    bg_ax = fig.add_axes([0, 0, 1, 1], zorder=-10)
    bg_ax.axis("off")
    # Top header bar
    bg_ax.add_patch(Rectangle((0, 0.902), 1, 0.098, facecolor=HEADER_BG, edgecolor="none"))
    bg_ax.add_patch(Rectangle((0, 0.901), 1, 0.0018, facecolor=BORDER, edgecolor="none"))
    # Left sidebar rail
    bg_ax.add_patch(Rectangle((0, 0.085), 0.235, 0.816, facecolor=SIDEBAR_BG, edgecolor="none"))
    bg_ax.add_patch(Rectangle((0.235, 0.085), 0.0016, 0.816, facecolor=BORDER, edgecolor="none"))
    # Bottom status & inspector dock
    bg_ax.add_patch(Rectangle((0, 0), 1, 0.085, facecolor=HEADER_BG, edgecolor="none"))
    bg_ax.add_patch(Rectangle((0, 0.085), 1, 0.0016, facecolor=BORDER, edgecolor="none"))

    # Subtle accent bar at the very top edge
    bg_ax.add_patch(Rectangle((0, 0.996), 0.235, 0.004, facecolor=ACCENT, edgecolor="none"))
    bg_ax.add_patch(Rectangle((0.235, 0.996), 0.765, 0.004, facecolor=BORDER, edgecolor="none"))

    # Subtle vertical separator between brand block and file/actions area in header
    bg_ax.add_patch(Rectangle((0.235, 0.922), 0.0012, 0.058, facecolor=BORDER, edgecolor="none"))

    # ---------------------------------------------------------------
    # Header Bar: Brand + File Info Pill + Performance Pill + Rounded Actions
    # ---------------------------------------------------------------
    fig.text(0.018, 0.961, "IMAGE FILTERS", color=TEXT, fontsize=14.8, fontweight="bold", va="center")
    fig.text(0.152, 0.961, "STUDIO", color=ACCENT, fontsize=7.6, fontweight="bold", va="center",
             bbox=dict(boxstyle="square,pad=0.26", facecolor="#12263a", edgecolor=ACCENT, linewidth=0.85))
    fig.text(0.018, 0.928, "Digital Image Processing Suite", color=DIM, fontsize=8.0, va="center")

    # Loaded file info pill right above the image viewport
    file_label = fig.text(
        0.258, 0.950, "No image loaded  •  Click Upload Image",
        color=MUTED, fontsize=8.7, va="center", fontweight="bold",
        bbox=dict(boxstyle="square,pad=0.34", facecolor=HEADER_PILL, edgecolor=BORDER_HI, linewidth=0.8),
    )

    # Processing time pill badge
    perf_badge = fig.text(
        0.498, 0.950, "", color=SUCCESS, fontsize=8.2, fontweight="bold",
        va="center", ha="right",
    )

    upload_buttons = []

    def upload(second):
        path = pick_image_path("Choose the 2nd image" if second else "Choose an image")
        if not path:
            return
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
            h, w = img.shape[:2]
            draw_panel(axes[0], f"Original  ({w}×{h})", img.astype(np.uint8), "rgb", is_original=True)
            state["panel_data"][axes[0]] = img.astype(np.uint8)

        h0, w0 = state["arr"].shape[:2] if state["arr"] is not None else (0, 0)
        label = f"● {state['name'] or 'No image'} ({w0}×{h0})"
        if state["own2"]:
            h2, w2 = state["arr2"].shape[:2]
            label += f"  |  2nd: {state['name2']} ({w2}×{h2})"
        file_label.set_text(label)
        file_label.set_color(TEXT)

        if state["arr"] is None:
            fig.canvas.draw_idle()
        elif menu["active"] is not None:
            on_click(menu["active"])
        else:
            layout(2)
            draw_placeholder(axes[1], "Select a filter", "Choose any of the 25 filters on the left rail", "RESULT")
            status.set_color(SUCCESS)
            status.set_text(f"Loaded {image_name(path)} ({w0}×{h0}). Pick a filter from the sidebar or press ↓.")
            fig.canvas.draw_idle()

    def download():
        index = menu["active"]
        if index is None or state["arr"] is None or not hasattr(modules[index], "export"):
            return
        stem = os.path.splitext(state["name"])[0]
        status.set_color(MUTED)
        status.set_text("Preparing export ZIP archive...")
        fig.canvas.draw()
        fig.canvas.flush_events()
        try:
            files = modules[index].export(state["arr"], state["arr2"], state["name"])
            path = pick_save_path("Save the zip file", stem + "_" + modules[index].NAME.lower() + ".zip")
            if not path:
                status.set_color(MUTED)
                status.set_text("Export cancelled.")
                fig.canvas.draw_idle()
                return
            size = save_zip(path, files)
        except Exception as e:
            traceback.print_exc()
            status.set_color(ERROR)
            status.set_text("Could not save the zip: " + str(e))
            fig.canvas.draw_idle()
            return
        status.set_color(SUCCESS)
        status.set_text(f"Saved {os.path.basename(path)}  ({round(size / 1024)} KB  •  {len(files)} files)")
        fig.canvas.draw_idle()

    def save_snapshot():
        if state["arr"] is None:
            status.set_color(ERROR)
            status.set_text("Nothing to save yet — upload an image first.")
            fig.canvas.draw_idle()
            return
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            stem = os.path.splitext(state["name"] or "output")[0]
            default_name = f"{stem}_studio.png"
            out_path = filedialog.asksaveasfilename(
                parent=root, title="Save Canvas Snapshot",
                initialfile=default_name, defaultextension=".png",
                filetypes=[("PNG image", "*.png"), ("JPEG image", "*.jpg")]
            )
            root.destroy()
            if not out_path:
                return
            fig.savefig(out_path, dpi=180, facecolor=BG)
            status.set_color(SUCCESS)
            status.set_text(f"Snapshot saved: {os.path.basename(out_path)}")
            fig.canvas.draw_idle()
        except Exception as e:
            traceback.print_exc()
            status.set_color(ERROR)
            status.set_text("Snapshot error: " + str(e))
            fig.canvas.draw_idle()

    u1_ax, u1_btn = make_rounded_header_button(
        fig, [0.515, 0.925, 0.118, 0.052], "+  Upload Image", ACCENT, ACCENT_HOVER, BG, ACCENT, 9.0
    )
    u1_btn.on_clicked(lambda event: upload(False))

    u2_ax, u2_btn = make_rounded_header_button(
        fig, [0.642, 0.925, 0.106, 0.052], "+  2nd Image", HEADER_PILL, BTN_HOVER, TEXT, BORDER_HI, 8.9
    )
    u2_btn.on_clicked(lambda event: upload(True))

    snap_ax, snap_btn = make_rounded_header_button(
        fig, [0.757, 0.925, 0.100, 0.052], "Save View", HEADER_PILL, BTN_HOVER, TEXT, BORDER_HI, 8.9
    )
    snap_btn.on_clicked(lambda event: save_snapshot())

    dax, download_btn = make_rounded_header_button(
        fig, [0.866, 0.925, 0.114, 0.052], "Export ZIP", EXTRA_ACCENT, EXTRA_HOVER2, BG, EXTRA_ACCENT, 9.0
    )
    download_btn.on_clicked(lambda event: download())
    dax.set_visible(False)

    upload_buttons.extend([u1_btn, u2_btn, snap_btn])
    fig._upload_buttons = upload_buttons
    fig._upload = upload
    fig._download_button = download_btn
    fig._download = download

    # ---------------------------------------------------------------
    # Main Viewport: Original + up to 5 result cards
    # ---------------------------------------------------------------
    axes = [fig.add_axes([0, 0, 1, 1]) for _ in range(6)]
    X0, X1, Y0, Y1 = 0.258, 0.978, 0.125, 0.842

    def layout(n, gap=0.024):
        cols = n if n <= 4 else 3
        r_count = 1 if n <= 4 else 2
        row_gap = 0.090
        w = (X1 - X0 - gap * (cols - 1)) / cols
        h = (Y1 - Y0 - row_gap * (r_count - 1)) / r_count
        for i, ax in enumerate(axes):
            ax.set_visible(i < n)
            if i < n:
                r, c = divmod(i, cols)
                ax.set_position([X0 + c * (w + gap), Y1 - h - r * (h + row_gap), w, h])

    layout(2)
    draw_placeholder(axes[0], "No image loaded", "Click '+ Upload Image' in the top bar", "ORIGINAL", is_original=True)
    draw_placeholder(axes[1], "Ready to process", "Pick any of the 25 filters on the left rail", "RESULT")

    # ---------------------------------------------------------------
    # Bottom Status & Pixel Inspector Dock
    # ---------------------------------------------------------------
    status = fig.text(
        0.018, 0.052,
        "Ready  •  Upload an image, then choose a filter from the sidebar.",
        color=MUTED, fontsize=9.5, va="center", fontweight="bold"
    )
    fig.text(
        0.018, 0.022,
        "Shortcuts:  ↑ / ↓ Next/Prev Filter   •   Mouse Wheel / Drag Scrollbar   •   Home / End Jump",
        color=DIM, fontsize=8.0, va="center"
    )
    pixel_label = fig.text(
        0.980, 0.038, "Hover image to inspect RGB",
        color=DIM, fontsize=8.5, va="center", ha="right", family="monospace"
    )

    # ---------------------------------------------------------------
    # Sidebar Header
    # ---------------------------------------------------------------
    fig.text(0.016, 0.876, "FILTERS LIBRARY", color=MUTED, fontsize=8.0, fontweight="bold", va="center")
    counter_label = fig.text(0.214, 0.876, f"0 / {count}", color=DIM, fontsize=8.0, fontweight="bold",
                             va="center", ha="right")

    # ---------------------------------------------------------------
    # Fast, Smooth Sidebar Scrolling + Draggable Scrollbar
    # ---------------------------------------------------------------
    top, bh, gap = 0.852, 0.070, 0.014
    pitch = bh + gap
    max_offset = max(0, rows - VISIBLE)
    menu = {"cur": 0.0, "target": 0.0, "active": None, "running": False, "last": 0.0,
            "bg": None, "bbox": None, "dragging": False}
    buttons = []

    def place_buttons():
        for i, btn in enumerate(buttons):
            row = row_of[i] - menu["cur"]
            vis = -0.95 < row < VISIBLE - 0.05
            if btn.ax.get_visible() != vis:
                btn.ax.set_visible(vis)
            btn.set_active(-0.01 <= row <= VISIBLE - 0.99)
            if vis:
                btn.ax.set_position([0.014, top - bh - row * pitch, 0.200, bh])
        row = core - menu["cur"]
        h_vis = -0.95 < row < VISIBLE - 0.05
        if header.get_visible() != h_vis:
            header.set_visible(h_vis)
        if h_vis:
            header.set_position([0.014, top - bh - row * pitch, 0.200, bh])
        thumb.set_y(menu["cur"] / rows)
        thumb.set_height(VISIBLE / rows)

    def draw_menu():
        for ax in menu_axes:
            if ax.get_visible():
                fig.draw_artist(ax)

    def on_draw(event):
        region = Bbox.from_extents(0, top - VISIBLE * pitch + gap - 0.006, 0.234, top + 0.006)
        menu["bbox"] = fig.transFigure.transform_bbox(region)
        menu["bg"] = fig.canvas.copy_from_bbox(menu["bbox"])
        draw_menu()

    def refresh_menu():
        if menu["bg"] is None:
            fig.canvas.draw_idle()
            return
        fig.canvas.restore_region(menu["bg"])
        draw_menu()
        fig.canvas.blit(menu["bbox"])

    def tick():
        now = time.perf_counter()
        dt = min(now - menu["last"], 0.04)
        menu["last"] = now
        diff = menu["target"] - menu["cur"]
        if abs(diff) < 0.002:
            menu["cur"] = menu["target"]
            menu["running"] = False
            timer.stop()
        else:
            # Snappy, zero-overshoot exponential easing
            menu["cur"] += diff * (1.0 - np.exp(-dt * 24.0))
        place_buttons()
        refresh_menu()

    def scroll_to(target, instant=False):
        menu["target"] = float(np.clip(target, 0, max_offset))
        if instant or not fig.canvas.supports_blit:
            menu["cur"] = menu["target"]
            place_buttons()
            refresh_menu() if fig.canvas.supports_blit else fig.canvas.draw_idle()
        elif not menu["running"]:
            menu["running"] = True
            menu["last"] = time.perf_counter()
            timer.start()

    def set_active(index):
        menu["active"] = index
        counter_label.set_text(f"{index + 1:02d} / {count}")
        counter_label.set_color(EXTRA_ACCENT if is_extra[index] else ACCENT)
        for i, btn in enumerate(buttons):
            on = (i == index)
            accent, base, hover = (
                (EXTRA_ACCENT, EXTRA_BTN, EXTRA_HOVER) if is_extra[i] else (ACCENT, BTN, BTN_HOVER)
            )
            btn.color = accent if on else base
            btn.hovercolor = accent if on else hover
            btn.ax.set_facecolor(btn.color)
            btn.label.set_color(BG if on else TEXT)
            btn.label.set_fontweight("bold" if on else "normal")
            for sp in btn.ax.spines.values():
                sp.set_color(accent if on else BORDER)
                sp.set_linewidth(1.1 if on else 0.7)

    def on_click(index):
        module = modules[index]
        set_active(index)
        dax.set_visible(hasattr(module, "export"))
        if state["arr"] is None:
            status.set_color(ERROR)
            status.set_text("Upload an image first using '+ Upload Image' in the top bar.")
            perf_badge.set_text("")
            fig.canvas.draw_idle()
            return
        status.set_color(MUTED)
        status.set_text(f"Running {module.NAME}...")
        fig.canvas.draw()
        fig.canvas.flush_events()
        t0 = time.perf_counter()
        try:
            panels = module.apply(state["arr"], state["arr2"])
        except Exception as e:
            traceback.print_exc()
            status.set_color(ERROR)
            status.set_text("Error: " + str(e))
            perf_badge.set_text("")
            fig.canvas.draw_idle()
            return
        ms = (time.perf_counter() - t0) * 1000.0
        perf_badge.set_text(f"  {ms:.0f} ms  ")

        gap_w = 0.055 if any(kind == "hist" for _, _, kind in panels) else 0.024
        layout(len(panels) + 1, gap_w)
        orig_data = state["panel_data"].get(axes[0])
        state["panel_data"] = {axes[0]: orig_data} if orig_data is not None else {}
        for ax, (title, data, kind) in zip(axes[1:], panels):
            draw_panel(ax, title, data, kind, is_original=False)
            if kind in ("rgb", "gray"):
                state["panel_data"][ax] = data

        status.set_color(TEXT)
        status.set_text(f"{index + 1:02d}. {module.NAME}   —   {module.INFO}")
        fig.canvas.draw_idle()

    # Build styled filter buttons (unchanged display style per user request)
    for i, module in enumerate(modules):
        cat = categories[i]
        bax = fig.add_axes([0.014, 0.5, 0.200, bh])
        btn_label = f"{i + 1:02d}. {module.NAME}"
        btn = Button(
            bax, btn_label,
            color=EXTRA_BTN if is_extra[i] else BTN,
            hovercolor=EXTRA_HOVER if is_extra[i] else BTN_HOVER,
        )
        btn.label.set_color(TEXT)
        btn.label.set_fontsize(9.5)
        btn.label.set_ha("center")
        btn.label.set_va("center")
        btn.label.set_position((0.5, 0.5))
        for sp in bax.spines.values():
            sp.set_color(BORDER)
            sp.set_linewidth(0.6)
        bax.add_patch(Rectangle((0.0, 0.14), 0.018, 0.72, transform=bax.transAxes,
                                facecolor=CAT_COLORS[cat], edgecolor="none", alpha=0.85))
        btn.on_clicked(lambda event, n=i: on_click(n))
        buttons.append(btn)

    # Scrollbar track & draggable thumb
    sax = fig.add_axes([0.220, top - VISIBLE * pitch + gap, 0.007, VISIBLE * pitch - gap])
    sax.set_xlim(0, 1)
    sax.set_ylim(1, 0)
    sax.axis("off")
    sax.add_patch(Rectangle((0, 0), 1, 1, color=BTN))
    thumb = Rectangle((0, 0), 1, VISIBLE / rows, color=BORDER_HI)
    sax.add_patch(thumb)
    sax.set_visible(rows > VISIBLE)

    # Section header for EXTRA filters
    header = fig.add_axes([0.014, 0.5, 0.200, bh])
    header.axis("off")
    header.add_patch(Rectangle((0, 0.16), 1, 0.035, color=EXTRA_ACCENT, transform=header.transAxes))
    header.text(0.5, 0.58, "EXTRA", color=EXTRA_ACCENT, fontsize=9.5, fontweight="bold", ha="center", va="center")

    menu_axes = [b.ax for b in buttons] + [sax, header]
    for ax in menu_axes:
        ax.set_animated(True)

    timer = fig.canvas.new_timer(interval=16)  # ~60 FPS locked
    timer.add_callback(tick)

    def _scrollbar_y_to_offset(ydata):
        if ydata is None:
            return menu["target"]
        return float(np.clip(ydata * rows - VISIBLE / 2.0, 0, max_offset))

    def on_scroll(event):
        scroll_to(menu["target"] - event.step * 1.2)

    def on_press_scroll(event):
        if event.inaxes == sax and event.button == 1:
            menu["dragging"] = True
            thumb.set_facecolor(ACCENT)
            scroll_to(_scrollbar_y_to_offset(event.ydata), instant=True)

    def on_release_scroll(event):
        if menu["dragging"]:
            menu["dragging"] = False
            thumb.set_facecolor(BORDER_HI)
            refresh_menu()

    def on_key(event):
        if event.key in ("up", "down"):
            current = menu["active"] if menu["active"] is not None else (-1 if event.key == "down" else count)
            new = int(np.clip(current + (1 if event.key == "down" else -1), 0, count - 1))
            if row_of[new] < menu["target"]:
                scroll_to(row_of[new])
            elif row_of[new] > menu["target"] + VISIBLE - 1:
                scroll_to(row_of[new] - VISIBLE + 1)
            on_click(new)
        elif event.key == "home":
            scroll_to(0)
            on_click(0)
        elif event.key == "end":
            scroll_to(max_offset)
            on_click(count - 1)
        elif event.key in ("ctrl+s", "cmd+s"):
            save_snapshot()

    last_hover = {"t": 0.0}

    def on_motion(event):
        if menu["dragging"] and event.ydata is not None and event.inaxes == sax:
            scroll_to(_scrollbar_y_to_offset(event.ydata), instant=True)
            return
        now = time.perf_counter()
        if now - last_hover["t"] < 0.06:  # cap hover readout to ~16 Hz to prevent full-canvas lag
            return
        ax = event.inaxes
        if ax in state["panel_data"] and event.xdata is not None and event.ydata is not None:
            arr = state["panel_data"][ax]
            x, y = int(event.xdata), int(event.ydata)
            if 0 <= y < arr.shape[0] and 0 <= x < arr.shape[1]:
                last_hover["t"] = now
                if arr.ndim == 3:
                    r, g, b = int(arr[y, x, 0]), int(arr[y, x, 1]), int(arr[y, x, 2])
                    pixel_label.set_text(f"({x}, {y})  RGB({r}, {g}, {b})")
                else:
                    v = int(arr[y, x])
                    pixel_label.set_text(f"({x}, {y})  Gray({v})")
                pixel_label.set_color(TEXT)
                fig.canvas.draw_idle()
                return
        if pixel_label.get_text() != "Hover image to inspect RGB":
            last_hover["t"] = now
            pixel_label.set_text("Hover image to inspect RGB")
            pixel_label.set_color(DIM)
            fig.canvas.draw_idle()

    fig.canvas.mpl_connect("draw_event", on_draw)
    fig.canvas.mpl_connect("scroll_event", on_scroll)
    fig.canvas.mpl_connect("button_press_event", on_press_scroll)
    fig.canvas.mpl_connect("button_release_event", on_release_scroll)
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("motion_notify_event", on_motion)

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
