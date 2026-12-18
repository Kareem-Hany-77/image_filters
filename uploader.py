"""Lets the user pick an image from their computer and turns it into a numpy array.

main.py calls these from here:
    pick_image_path(title)  -> opens the file dialog, returns a path (or None if cancelled)
    load_rgb(path)          -> reads any image file, returns a float array (h, w, 3) with values 0-255
    pick_save_path(...)     -> opens the 'save as' window, returns a path (or None if cancelled)
    save_zip(path, files)   -> writes {file name: bytes} into a .zip file
"""
import os
import zipfile
import numpy as np
from PIL import Image, ImageOps     # Pillow is installed together with matplotlib

# Very big photos make the pixel-by-pixel filters slow, so the longest side is capped.
# Raise it if you want full quality, lower it if a filter feels slow.
MAX_SIDE = 1200

FILE_TYPES = [
    ("Images", "*.png *.jpg *.jpeg *.bmp *.gif *.tif *.tiff *.webp"),
    ("All files", "*.*"),
]


def pick_image_path(title="Choose an image"):
    """Open the system 'open file' window. Returns the chosen path, or None if the user cancels."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:                       # Python without tkinter: ask in the console instead
        text = input(title + " (type the full path, empty = cancel): ").strip().strip('"')
        return text or None

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)         # make sure the dialog is not hidden behind the plot window
    try:
        path = filedialog.askopenfilename(parent=root, title=title, filetypes=FILE_TYPES)
    finally:
        root.destroy()
    return path or None


def pick_save_path(title="Save as", default_name="result.zip"):
    """Open the system 'save as' window for a .zip file. Returns the chosen path, or None if cancelled."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:                       # Python without tkinter: save next to the program
        return os.path.abspath(default_name)

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        path = filedialog.asksaveasfilename(parent=root, title=title, initialfile=default_name,
                                            defaultextension=".zip", filetypes=[("Zip file", "*.zip")])
    finally:
        root.destroy()
    return path or None


def save_zip(path, files):
    """Write {file name inside the zip: bytes} to a .zip file. Returns the size of the zip in bytes."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return os.path.getsize(path)


def load_rgb(path):
    """Read an image file as a float RGB array (h, w, 3), values 0-255."""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)        # phone photos: keep them the right way up
    img = img.convert("RGB")                  # handles png with alpha, gray images, etc.
    if max(img.size) > MAX_SIDE:
        scale = MAX_SIDE / max(img.size)
        img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))),
                         Image.LANCZOS)
    return np.asarray(img, dtype=np.float64)


def image_name(path):
    return os.path.basename(path)
