"""Real image compression (a small JPEG-like codec written from scratch with NumPy).

Compress:    color -> YCbCr -> chroma shrunk 2x -> 8x8 blocks -> DCT -> quantization
             -> zigzag -> run-length -> Huffman coding -> BYTES (a real file)
Decompress:  the same steps backwards, reading only those bytes.

The app compresses the picture at three qualities, decompresses the bytes again to show what you get
back, and the 'Download zip' button saves the real compressed files.
You can also decompress a file by hand:   python 24_compression.py picture_q50.cmp
"""
import heapq
import struct
import sys
import numpy as np

NAME = "Compression"
INFO = "Real compression to bytes (DCT + Huffman). Sizes vs. the uncompressed picture."
QUALITIES = (50, 10, 2)

# standard JPEG tables: how coarsely each of the 64 frequencies is rounded (luminance / color)
Q_LUMA = np.array([[16, 11, 10, 16, 24, 40, 51, 61],
                   [12, 12, 14, 19, 26, 58, 60, 55],
                   [14, 13, 16, 24, 40, 57, 69, 56],
                   [14, 17, 22, 29, 51, 87, 80, 62],
                   [18, 22, 37, 56, 68, 109, 103, 77],
                   [24, 35, 55, 64, 81, 104, 113, 92],
                   [49, 64, 78, 87, 103, 121, 120, 101],
                   [72, 92, 95, 98, 112, 100, 103, 99]])
Q_CHROMA = np.full((8, 8), 99)
Q_CHROMA[:4, :4] = [[17, 18, 24, 47], [18, 21, 26, 66], [24, 26, 56, 99], [47, 66, 99, 99]]

# zigzag order of the 64 values of a block (low frequencies first, so the zeros end up at the end)
ZIGZAG = np.array(sorted(range(64), key=lambda i: (i // 8 + i % 8,
                                                   (i // 8) if (i // 8 + i % 8) % 2 else -(i // 8))))

n_ = np.arange(8)
DCT = np.sqrt(2 / 8) * np.cos((2 * n_[None, :] + 1) * n_[:, None] * np.pi / 16)   # 8x8 DCT matrix
DCT[0] /= np.sqrt(2)

MAGIC = b"ICMP"
EOB, ZRL = 0x00, 0xF0         # 'end of block' and 'sixteen zeros' symbols


# ---------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------
def quant_table(base, quality):
    scale = 5000 / quality if quality < 50 else 200 - 2 * quality
    return np.clip(np.floor((base * scale + 50) / 100), 1, 255)


def to_blocks(channel):
    h, w = channel.shape
    return channel.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)


def from_blocks(blocks, h, w):
    return blocks.reshape(h // 8, w // 8, 8, 8).transpose(0, 2, 1, 3).reshape(h, w)


def amplitude(value, size):
    """JPEG way to write a number with 'size' bits (negative numbers are stored as value - 1)."""
    return value if value > 0 else value + (1 << size) - 1


def from_amplitude(bits, size):
    return bits if bits >= (1 << (size - 1)) else bits - (1 << size) + 1


def huffman_lengths(counts):
    """{symbol: how often} -> {symbol: code length}. Frequent symbols get short codes."""
    if len(counts) == 1:
        return {next(iter(counts)): 1}
    heap = [(c, i, [s]) for i, (s, c) in enumerate(counts.items())]
    heapq.heapify(heap)
    length = dict.fromkeys(counts, 0)
    order = len(heap)
    while len(heap) > 1:
        c1, _, s1 = heapq.heappop(heap)
        c2, _, s2 = heapq.heappop(heap)
        for s in s1 + s2:
            length[s] += 1
        heapq.heappush(heap, (c1 + c2, order, s1 + s2))
        order += 1
    return length


def canonical_codes(lengths):
    """Code lengths -> the actual codes (the same lengths always give the same codes, so only lengths are stored)."""
    codes, code, prev = {}, 0, 0
    for symbol, length in sorted(lengths.items(), key=lambda kv: (kv[1], kv[0])):
        code <<= length - prev
        codes[symbol] = format(code, "0" + str(length) + "b")
        code += 1
        prev = length
    return codes


# ---------------------------------------------------------------
# compress: picture -> bytes
# ---------------------------------------------------------------
def compress(arr, quality):
    h0, w0, _ = arr.shape
    h, w = -(-h0 // 16) * 16, -(-w0 // 16) * 16                       # pad to a multiple of 16 (repeat the border)
    rgb = np.pad(arr, ((0, h - h0), (0, w - w0), (0, 0)), mode="edge")

    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    small = lambda c: c.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))   # the eye sees color less sharply
    channels = [(y, Q_LUMA), (small(cb), Q_CHROMA), (small(cr), Q_CHROMA)]

    dc_tokens, ac_tokens = [], []          # (symbol, amplitude, size) in the order they are written
    stream = []                            # 'D' / 'A' markers so decoder and encoder agree on the order
    for channel, base in channels:
        q = quant_table(base, quality)
        coefficients = DCT @ (to_blocks(channel) - 128) @ DCT.T
        quantized = np.round(coefficients / q).astype(int).reshape(-1, 64)[:, ZIGZAG]   # most values become 0
        previous = 0
        for row in quantized:
            diff = int(row[0]) - previous
            previous = int(row[0])
            size = abs(diff).bit_length()
            dc_tokens.append((size, amplitude(diff, size), size))
            stream.append(("D", len(dc_tokens) - 1))

            run = 0
            nonzero = np.flatnonzero(row[1:]) + 1
            last = nonzero[-1] if len(nonzero) else 0
            for k in range(1, last + 1):
                v = int(row[k])
                if v == 0:
                    run += 1
                    continue
                while run > 15:
                    ac_tokens.append((ZRL, 0, 0))
                    stream.append(("A", len(ac_tokens) - 1))
                    run -= 16
                size = abs(v).bit_length()
                ac_tokens.append(((run << 4) | size, amplitude(v, size), size))
                stream.append(("A", len(ac_tokens) - 1))
                run = 0
            if last < 63:
                ac_tokens.append((EOB, 0, 0))
                stream.append(("A", len(ac_tokens) - 1))

    # Huffman tables (built from how often every symbol is used)
    def count(tokens):
        counts = {}
        for symbol, _, _ in tokens:
            counts[symbol] = counts.get(symbol, 0) + 1
        return counts

    dc_len = huffman_lengths(count(dc_tokens))
    ac_len = huffman_lengths(count(ac_tokens))
    dc_code, ac_code = canonical_codes(dc_len), canonical_codes(ac_len)

    pieces = []
    for kind, i in stream:
        symbol, value, size = dc_tokens[i] if kind == "D" else ac_tokens[i]
        pieces.append((dc_code if kind == "D" else ac_code)[symbol])
        if size:
            pieces.append(format(value, "0" + str(size) + "b"))
    bits = "".join(pieces)
    payload = np.packbits(np.frombuffer(bits.encode(), dtype=np.uint8) - 48).tobytes()

    header = MAGIC + struct.pack(">BHHI", quality, h0, w0, len(bits))
    for lengths in (dc_len, ac_len):
        header += struct.pack(">H", len(lengths)) + b"".join(struct.pack(">BB", s, l) for s, l in sorted(lengths.items()))
    return header + payload


# ---------------------------------------------------------------
# decompress: bytes -> picture
# ---------------------------------------------------------------
def decompress(data):
    if data[:4] != MAGIC:
        raise ValueError("this is not a file made by this program")
    quality, h0, w0, nbits = struct.unpack(">BHHI", data[4:13])
    pos = 13
    tables = []
    for _ in range(2):
        (n,) = struct.unpack(">H", data[pos:pos + 2])
        pos += 2
        lengths = {data[pos + 2 * i]: data[pos + 2 * i + 1] for i in range(n)}
        pos += 2 * n
        tables.append({(len(c), int(c, 2)): s for s, c in canonical_codes(lengths).items()})
    dc_decode, ac_decode = tables
    bits = np.unpackbits(np.frombuffer(data[pos:], dtype=np.uint8))[:nbits].tolist()

    h, w = -(-h0 // 16) * 16, -(-w0 // 16) * 16
    at = 0

    def read_code(table):
        nonlocal at
        code = length = 0
        while True:
            code = (code << 1) | bits[at]
            at += 1
            length += 1
            symbol = table.get((length, code))
            if symbol is not None:
                return symbol

    def read_bits(size):
        nonlocal at
        value = 0
        for b in bits[at:at + size]:
            value = (value << 1) | b
        at += size
        return value

    planes = []
    for shape, base in (((h, w), Q_LUMA), ((h // 2, w // 2), Q_CHROMA), ((h // 2, w // 2), Q_CHROMA)):
        nblocks = (shape[0] // 8) * (shape[1] // 8)
        q = quant_table(base, quality)
        quantized = np.zeros((nblocks, 64))
        previous = 0
        for n in range(nblocks):
            size = read_code(dc_decode)
            previous += from_amplitude(read_bits(size), size) if size else 0
            quantized[n, 0] = previous
            k = 1
            while k < 64:
                symbol = read_code(ac_decode)
                if symbol == EOB:
                    break
                if symbol == ZRL:
                    k += 16
                    continue
                k += symbol >> 4
                size = symbol & 15
                quantized[n, k] = from_amplitude(read_bits(size), size)
                k += 1
        coefficients = np.zeros((nblocks, 64))
        coefficients[:, ZIGZAG] = quantized
        blocks = DCT.T @ (coefficients.reshape(-1, 8, 8) * q) @ DCT + 128
        planes.append(from_blocks(blocks, *shape))

    y = planes[0]
    cb = planes[1].repeat(2, axis=0).repeat(2, axis=1) - 128
    cr = planes[2].repeat(2, axis=0).repeat(2, axis=1) - 128
    rgb = np.stack([y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb], axis=2)
    return np.clip(np.round(rgb[:h0, :w0]), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------
# what the app calls
# ---------------------------------------------------------------
_cache = {"arr": None, "files": None}


def compress_all(arr):
    """Compress at every quality (remembered, so the Download button does not repeat the work)."""
    if _cache["arr"] is not arr:
        _cache["files"] = {q: compress(arr, q) for q in QUALITIES}
        _cache["arr"] = arr
    return _cache["files"]


def kb(n):
    return str(round(n / 1024)) + " KB" if n >= 10240 else str(round(n / 1024, 1)) + " KB"


def apply(arr, arr2):
    raw = arr.shape[0] * arr.shape[1] * 3                # size without compression: 3 bytes per pixel
    panels = []
    for quality, data in compress_all(arr).items():
        back = decompress(data)                      # read the picture back from the bytes only
        panels.append(("Quality " + str(quality) + "\n" + kb(len(data)) + "  -  " + format(raw / len(data), ".0f")
                       + "x smaller", back, "rgb"))
    return panels


def export(arr, arr2, name="picture"):
    """Files for the 'Download zip' button: {file name inside the zip: bytes}."""
    import io
    from PIL import Image
    files = {}
    for quality, data in compress_all(arr).items():
        files[name + "_q" + str(quality) + ".cmp"] = data
        out = io.BytesIO()
        Image.fromarray(decompress(data)).save(out, format="PNG")
        files[name + "_q" + str(quality) + "_decoded.png"] = out.getvalue()
    with open(__file__, "rb") as f:
        files["decompress.py"] = f.read()            # this same file is the decompressor
    files["README.txt"] = ("The .cmp files are the compressed picture (made by 24_compression.py).\n"
                           "The _decoded.png files show what you get back after decompressing them.\n"
                           "To decompress a .cmp file yourself (needs numpy and Pillow):\n"
                           "    python decompress.py " + name + "_q50.cmp\n").encode()
    return files


if __name__ == "__main__":                           # python 24_compression.py file.cmp  -> file.png
    from PIL import Image
    for path in sys.argv[1:]:
        with open(path, "rb") as f:
            Image.fromarray(decompress(f.read())).save(path.rsplit(".", 1)[0] + ".png")
        print("saved", path.rsplit(".", 1)[0] + ".png")
