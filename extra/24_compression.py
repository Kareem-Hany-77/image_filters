import io
import lzma
import struct
import sys
import numpy as np
from PIL import Image

NAME = "Compression"
INFO = "Lossy compression (8x8 DCT, quantization, lzma): smaller file while keeping fine detail."

QUALITY = 50          # 1-100: higher keeps more detail, lower gives a smaller file
MAGIC = b"ICMP"
HEAD = ">4sHHB5s"     # magic, height, width, quality, original file type
SIZE = struct.calcsize(HEAD)
K = np.arange(8)
DCT = np.sqrt(2 / 8) * np.cos((2 * K[None, :] + 1) * K[:, None] * np.pi / 16)
DCT[0] /= np.sqrt(2)
ORDER = np.argsort([(r + c) * 10 + (r if (r + c) % 2 else -r) for r in range(8) for c in range(8)])


def split_blocks(plane):
    h, w = plane.shape
    return plane.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)


def join_blocks(blocks, h, w):
    return blocks.reshape(h // 8, w // 8, 8, 8).transpose(0, 2, 1, 3).reshape(h, w)


def quant_step(quality):
    # Gentler step size so details stay crisp while file size still drops
    return (1 + K[:, None] + K[None, :]) * (101 - quality) / 10 + 1


def compress(arr, ext="png", quality=QUALITY):
    h, w, _ = arr.shape
    p = np.pad(arr, [(0, -h % 16), (0, -w % 16), (0, 0)], mode="edge")
    y = p @ [0.299, 0.587, 0.114]
    cb = 128 + (p[:, :, 2] - y) * 0.564
    cr = 128 + (p[:, :, 0] - y) * 0.713
    half = lambda c: c.reshape(c.shape[0] // 2, 2, c.shape[1] // 2, 2).mean(axis=(1, 3))
    step = quant_step(quality)
    out = []
    for plane in (y, half(cb), half(cr)):
        q = np.round(DCT @ split_blocks(plane - 128) @ DCT.T / step).reshape(-1, 64)[:, ORDER].T
        q[0] = np.diff(q[0], prepend=0)
        out.append(q.astype(">i2").tobytes())
    head = struct.pack(HEAD, MAGIC, h, w, quality, ext.encode()[:5])
    return head + lzma.compress(b"".join(out), preset=6)


def decompress(data):
    magic, h, w, quality, _ = struct.unpack(HEAD, data[:SIZE])
    if magic != MAGIC:
        raise ValueError("This is not a file made by 24_compression.py")
    raw = np.frombuffer(lzma.decompress(data[SIZE:]), dtype=">i2")
    H, W = h + (-h % 16), w + (-w % 16)
    step = quant_step(quality)
    planes = []
    for ph, pw in ((H, W), (H // 2, W // 2), (H // 2, W // 2)):
        q = raw[:ph * pw].reshape(64, -1).astype(float)
        raw = raw[ph * pw:]
        q[0] = np.cumsum(q[0])
        flat = np.empty_like(q.T)
        flat[:, ORDER] = q.T
        planes.append(join_blocks(DCT.T @ (flat.reshape(-1, 8, 8) * step) @ DCT, ph, pw) + 128)
    y = planes[0]
    cb = planes[1].repeat(2, 0).repeat(2, 1)
    cr = planes[2].repeat(2, 0).repeat(2, 1)
    r = y + (cr - 128) / 0.713
    b = y + (cb - 128) / 0.564
    g = (y - 0.299 * r - 0.114 * b) / 0.587
    return np.clip(np.stack([r, g, b], axis=2)[:h, :w], 0, 255).round().astype(np.uint8)


def encode_image(picture, ext):
    fmt = Image.registered_extensions().get("." + ext.lower().lstrip("."))
    if fmt not in Image.SAVE:
        fmt, ext = "PNG", "png"
    buf = io.BytesIO()
    Image.fromarray(picture).save(buf, format=fmt, **({"quality": QUALITY} if fmt == "JPEG" else {}))
    return buf.getvalue(), ext.lower().lstrip(".")


def format_kb(n):
    return f"{n / 1024:.1f} KB" if n < 10240 else f"{n / 1024:.0f} KB"


def apply(arr, arr2):
    raw_size = arr.shape[0] * arr.shape[1] * 3
    data = compress(arr)
    back = decompress(data)
    psnr = 10 * np.log10(255 ** 2 / max(np.mean((back - np.round(arr)) ** 2), 1e-9))
    title = f"Compressed (Q{QUALITY})\n{format_kb(len(data))} ({raw_size / len(data):.1f}x smaller)  |  PSNR {psnr:.1f} dB"
    return [(title, back, "rgb")]


def export(arr, arr2, name="picture.png"):
    stem, ext = name.rsplit(".", 1) if "." in name else (name, "png")
    data = compress(arr, ext)
    restored, ext = encode_image(decompress(data), ext)
    with open(__file__, "rb") as f:
        source = f.read()
    note = f"The .cmp file is compressed (Q{QUALITY}). Run: python decompress.py {stem}.cmp\n"
    return {f"{stem}.cmp": data, f"{stem}_restored.{ext}": restored, "decompress.py": source, "README.txt": note.encode()}


if __name__ == "__main__":
    with open(sys.argv[1], "rb") as f:
        data = f.read()
    kind = struct.unpack(HEAD, data[:SIZE])[4].rstrip(b"\x00").decode()
    out = sys.argv[2] if len(sys.argv) > 2 else sys.argv[1].rsplit(".", 1)[0] + "." + kind
    pic, ext = encode_image(decompress(data), out.rsplit(".", 1)[-1])
    out = out.rsplit(".", 1)[0] + "." + ext
    with open(out, "wb") as f:
        f.write(pic)
    print("saved", out)
