"""Lossless image compression, written from scratch with NumPy (no detail is lost: you get back EVERY pixel).

Compress:    colors -> (G, R-G, B-G)  ->  predict every pixel from its neighbours (per row, the best of 4 ways)
             -> keep only the prediction errors (mostly tiny numbers) -> Huffman coding -> BYTES (a real file)
Decompress:  the same steps backwards, reading only those bytes. The picture comes back pixel-for-pixel identical.

The app compresses the picture, decompresses the bytes again and checks that the result is identical.
'Download zip' saves the compressed file, the restored picture (png) and decompress.py.
You can also decompress a file by hand:   python 24_compression.py picture.cmp
"""
import heapq
import struct
import sys
import numpy as np

NAME = "Compression"
INFO = "Lossless compression (prediction + Huffman): smaller file, every pixel identical."

MAGIC = b"ICM3"
NSYM = 512            # symbols: 0-255 = prediction errors, 256-511 = "a run of 1-256 zeros"


# ---------------------------------------------------------------
# Huffman coding helpers
# ---------------------------------------------------------------
def huffman_lengths(counts):
    """counts of all the symbols -> code length of every symbol (0 = not used). Frequent symbols get short codes."""
    counts = np.asarray(counts, dtype=np.int64)
    while True:
        used = [s for s in range(NSYM) if counts[s] > 0]
        lengths = np.zeros(NSYM, dtype=np.int64)
        if len(used) == 1:
            lengths[used[0]] = 1
            return lengths
        heap = [(int(counts[s]), s, [s]) for s in used]
        heapq.heapify(heap)
        order = NSYM
        while len(heap) > 1:
            c1, _, s1 = heapq.heappop(heap)
            c2, _, s2 = heapq.heappop(heap)
            lengths[s1] += 1
            lengths[s2] += 1
            heapq.heappush(heap, (c1 + c2, order, s1 + s2))
            order += 1
        if lengths.max() <= 15:                       # keep codes short so decoding can use a simple table
            return lengths
        counts = np.where(counts > 0, counts // 2 + 1, 0)     # flatten the counts a bit and try again


def canonical_codes(lengths):
    """code lengths -> the actual code numbers (the same lengths always give the same codes, so only lengths are stored)."""
    codes = np.zeros(NSYM, dtype=np.int64)
    code, prev = 0, 0
    for symbol in sorted((s for s in range(NSYM) if lengths[s] > 0), key=lambda s: (lengths[s], s)):
        code <<= int(lengths[symbol]) - prev
        codes[symbol] = code
        code += 1
        prev = int(lengths[symbol])
    return codes


def huffman_encode(symbols, lengths):
    """array of symbols -> (bytes, number of bits). Done for all symbols at once."""
    codes = canonical_codes(lengths)
    n_bits = lengths[symbols]
    code = codes[symbols]
    start = np.cumsum(n_bits) - n_bits
    bits = np.zeros(int(n_bits.sum()), dtype=np.uint8)
    for j in range(int(lengths.max())):               # bit number j of every code
        m = n_bits > j
        bits[start[m] + j] = (code[m] >> (n_bits[m] - 1 - j)) & 1
    return np.packbits(bits).tobytes(), len(bits)


def huffman_decode(payload, n_bits_total, lengths, count):
    """bytes -> array of 'count' symbols."""
    codes = canonical_codes(lengths)
    width = int(lengths.max())
    table_sym = np.zeros(1 << width, dtype=np.uint16)  # for every possible 'width' bits: which symbol starts with them
    table_len = np.zeros(1 << width, dtype=np.int64)
    for s in range(NSYM):
        if lengths[s] > 0:
            lo = int(codes[s]) << (width - int(lengths[s]))
            hi = (int(codes[s]) + 1) << (width - int(lengths[s]))
            table_sym[lo:hi] = s
            table_len[lo:hi] = lengths[s]
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))[:n_bits_total]
    bits = np.concatenate([bits, np.zeros(width, dtype=np.uint8)]).astype(np.int64)
    window = np.zeros(n_bits_total, dtype=np.int64)   # the next 'width' bits, for every bit position
    for j in range(width):
        window = (window << 1) | bits[j:j + n_bits_total]
    step = table_len[window].tolist()                 # if a code started here, how long would it be
    starts = np.empty(count, dtype=np.int64)
    p = 0
    for i in range(count):                            # walk from code to code
        starts[i] = p
        p += step[p]
    return table_sym[window[starts]]


# ---------------------------------------------------------------
# run-length coding: a run of zeros (very common in flat areas) becomes ONE symbol (256 + length - 1)
# ---------------------------------------------------------------
def rle_encode(symbols):
    nonzero = np.flatnonzero(symbols != 0)
    change = np.flatnonzero(np.diff(np.concatenate([[0], (symbols == 0).astype(np.int8), [0]])))
    run_start, run_len = change[0::2], change[1::2] - change[0::2]
    pieces = -(-run_len // 256)                                     # a run longer than 256 is cut into pieces
    which = np.repeat(np.arange(len(run_len)), pieces)
    index = np.arange(len(which)) - np.repeat(np.cumsum(pieces) - pieces, pieces)
    size = np.minimum(256, run_len[which] - 256 * index)
    key = np.concatenate([nonzero, run_start[which] + 256 * index])
    token = np.concatenate([symbols[nonzero].astype(np.int64), np.where(size == 1, 0, 255 + size)])
    return token[np.argsort(key, kind="stable")].astype(np.uint16)


def rle_decode(tokens):
    t = tokens.astype(np.int64)
    return np.repeat(np.where(t >= 256, 0, t), np.where(t >= 256, t - 255, 1))


# ---------------------------------------------------------------
# prediction: every row is stored with the best of 4 ways
#   0 = as it is      1 = minus the pixel on the left      2 = minus the pixel above
#   3 = minus (left + above - upper-left)   <- good on smooth gradients
# All numbers are 0-255 and wrap around (mod 256), so nothing is ever lost.
# ---------------------------------------------------------------
def predict(plane):
    p = plane.astype(np.int64)
    up = np.vstack([np.zeros((1, p.shape[1]), dtype=np.int64), p[:-1]])
    left = np.hstack([np.zeros((p.shape[0], 1), dtype=np.int64), p[:, :-1]])
    upleft = np.hstack([np.zeros((p.shape[0], 1), dtype=np.int64), up[:, :-1]])
    candidates = np.stack([p, p - left, p - up, p - (left + up - upleft)]) & 255
    signed = ((candidates + 128) & 255) - 128
    best = np.abs(signed).sum(axis=2).argmin(axis=0)                 # cheapest way for every row
    rows = np.arange(p.shape[0])
    return signed[best, rows], best


def unpredict(signed, best):
    h, w = signed.shape
    r = signed & 255
    out = np.zeros((h, w), dtype=np.int64)
    for y in range(h):
        up = out[y - 1] if y else np.zeros(w, dtype=np.int64)
        f = best[y]
        if f == 0:
            row = r[y]
        elif f == 1:
            row = np.cumsum(r[y])
        elif f == 2:
            row = r[y] + up
        else:
            row = np.cumsum(r[y] + up - np.concatenate([[0], up[:-1]]))
        out[y] = row & 255
    return out


def to_symbols(signed):                               # 0, -1, 1, -2, 2 ... -> 0, 1, 2, 3, 4 ...
    return np.where(signed >= 0, 2 * signed, -2 * signed - 1).astype(np.uint8)


def from_symbols(symbols):
    s = symbols.astype(np.int64)
    return np.where(s % 2 == 0, s // 2, -(s + 1) // 2)


# ---------------------------------------------------------------
# compress: picture -> bytes
# ---------------------------------------------------------------
def compress(arr):
    rgb = np.round(arr).astype(np.int64)
    h, w, _ = rgb.shape
    planes = [rgb[:, :, 1], (rgb[:, :, 0] - rgb[:, :, 1]) & 255, (rgb[:, :, 2] - rgb[:, :, 1]) & 255]   # G, R-G, B-G

    header = MAGIC + struct.pack(">HH", h, w)
    body = b""
    for plane in planes:
        signed, best = predict(plane)
        tokens = rle_encode(to_symbols(signed).ravel())
        lengths = huffman_lengths(np.bincount(tokens, minlength=NSYM))
        payload, n_bits = huffman_encode(tokens, lengths)
        packed_rows = np.packbits(np.unpackbits(best.astype(np.uint8)[:, None], axis=1)[:, 6:].ravel()).tobytes()
        header += lengths.astype(np.uint8).tobytes() + struct.pack(">III", n_bits, len(packed_rows), len(tokens))
        body += packed_rows + payload
    return header + body


# ---------------------------------------------------------------
# decompress: bytes -> picture
# ---------------------------------------------------------------
def decompress(data):
    if data[:4] != MAGIC:
        raise ValueError("this is not a file made by this program")
    h, w = struct.unpack(">HH", data[4:8])
    pos = 8
    infos = []
    for _ in range(3):
        lengths = np.frombuffer(data[pos:pos + NSYM], dtype=np.uint8).astype(np.int64)
        n_bits, n_rows_bytes, n_tokens = struct.unpack(">III", data[pos + NSYM:pos + NSYM + 12])
        infos.append((lengths, n_bits, n_rows_bytes, n_tokens))
        pos += NSYM + 12

    planes = []
    for lengths, n_bits, n_rows_bytes, n_tokens in infos:
        rows_bits = np.unpackbits(np.frombuffer(data[pos:pos + n_rows_bytes], dtype=np.uint8))[:2 * h]
        best = rows_bits[0::2] * 2 + rows_bits[1::2]
        pos += n_rows_bytes
        n_bytes = (n_bits + 7) // 8
        symbols = rle_decode(huffman_decode(data[pos:pos + n_bytes], n_bits, lengths, n_tokens))
        pos += n_bytes
        planes.append(unpredict(from_symbols(symbols).reshape(h, w), best))

    g = planes[0]
    return np.stack([(planes[1] + g) & 255, g, (planes[2] + g) & 255], axis=2).astype(np.uint8)


# ---------------------------------------------------------------
# what the app calls
# ---------------------------------------------------------------
_cache = {"arr": None, "data": None}


def compress_cached(arr):
    """Compress (remembered, so the Download button does not repeat the work)."""
    if _cache["arr"] is not arr:
        _cache["data"] = compress(arr)
        _cache["arr"] = arr
    return _cache["data"]


def kb(n):
    return str(round(n / 1024)) + " KB" if n >= 10240 else str(round(n / 1024, 1)) + " KB"


def apply(arr, arr2):
    raw = arr.shape[0] * arr.shape[1] * 3                # size without compression: 3 bytes per pixel
    data = compress_cached(arr)
    back = decompress(data)                              # read the picture back from the bytes only
    same = np.array_equal(back, np.round(arr).astype(np.uint8))
    return [("Compressed (lossless)\n" + kb(len(data)) + "  -  " + format(raw / len(data), ".1f") + "x smaller than "
             + kb(raw) + "\n" + ("identical to the original" if same else "NOT identical!"), back, "rgb")]


def export(arr, arr2, name="picture"):
    """Files for the 'Download zip' button: {file name inside the zip: bytes}."""
    import io
    from PIL import Image
    data = compress_cached(arr)
    png = io.BytesIO()
    Image.fromarray(decompress(data)).save(png, format="PNG", optimize=True)
    with open(__file__, "rb") as f:
        decompressor = f.read()                          # this same file is the decompressor
    return {name + ".cmp": data,
            name + "_restored.png": png.getvalue(),
            "decompress.py": decompressor,
            "README.txt": ("The .cmp file is the compressed picture (lossless: no detail is lost).\n"
                           "The _restored.png is what you get back after decompressing it: identical to the original.\n"
                           "To decompress a .cmp file yourself (needs numpy and Pillow):\n"
                           "    python decompress.py " + name + ".cmp\n").encode()}


if __name__ == "__main__":                               # python 24_compression.py file.cmp  -> file.png
    from PIL import Image
    for path in sys.argv[1:]:
        with open(path, "rb") as f:
            Image.fromarray(decompress(f.read())).save(path.rsplit(".", 1)[0] + ".png")
        print("saved", path.rsplit(".", 1)[0] + ".png")
