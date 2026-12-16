"""Görüntü yamalarından renk, doku ve şekil vektörleri çıkarır."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image


GROUPS = ("HSV", "LBP", "HOG", "Diger")
RGB_BINS = (4, 4, 4)
HSV_BINS = (8, 3, 3)
NEIGHBORS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))


def to_gray(rgb):
    return np.asarray(rgb, dtype=np.float64) @ np.array([0.299, 0.587, 0.114]) / 255.0


def to_hsv(rgb):
    colors = np.asarray(rgb, dtype=np.float64) / 255.0
    red, green, blue = np.moveaxis(colors, -1, 0)
    high, low = colors.max(-1), colors.min(-1)
    spread = high - low
    divisor = np.where(spread > 0, spread, 1)
    options = ((green - blue) / divisor, 2 + (blue - red) / divisor, 4 + (red - green) / divisor)
    hue = np.where(spread > 0, np.choose(colors.argmax(-1), options) % 6 / 6, 0)
    saturation = np.divide(spread, high, out=np.zeros_like(high), where=high > 0)
    return np.stack((hue, saturation, high), axis=-1)


def color_histogram(rgb, hsv=False):
    shape = HSV_BINS if hsv else RGB_BINS
    colors = to_hsv(rgb) if hsv else np.asarray(rgb, dtype=np.float64) / 255.0
    labels = np.clip((colors * shape).astype(int), 0, np.array(shape) - 1)
    bins = np.ravel_multi_index(np.moveaxis(labels, -1, 0), shape)
    hist = np.bincount(bins.ravel(), minlength=np.prod(shape))
    return hist / hist.sum()


def uniform_lut():
    bits = np.arange(256)[:, None] >> np.arange(8) & 1
    uniform = np.count_nonzero(bits != np.roll(bits, 1, axis=1), axis=1) <= 2
    count = int(uniform.sum())
    lut = np.full(256, count, dtype=np.uint8)
    lut[uniform] = np.arange(count)
    return lut


UNIFORM = uniform_lut()


def lbp_codes(gray):
    padded = np.pad(gray, 1, mode="edge")
    h, w = gray.shape
    binary = np.zeros(gray.shape, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(NEIGHBORS):
        neighbor = padded[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        binary |= (neighbor >= gray).astype(np.uint8) << bit
    return UNIFORM[binary]


def lbp_histogram(gray):
    hist = np.bincount(lbp_codes(gray).ravel(), minlength=59)
    return hist / hist.sum()


def hog_vector(gray):
    size, cell_width, n_bins = 64, 8, 9
    resized = np.asarray(Image.fromarray(gray.astype(np.float32)).resize((size, size), Image.Resampling.BILINEAR))
    dy, dx = np.gradient(resized)
    weight = np.hypot(dx, dy)
    angle = np.degrees(np.arctan2(dy, dx)) % 180
    bin_at = angle * n_bins / 180
    first = np.floor(bin_at).astype(int)
    remainder = bin_at - first
    cells_per_side = size // cell_width
    row, col = np.indices((size, size)) // cell_width
    cell = (row * cells_per_side + col) * n_bins
    histogram = np.zeros(cells_per_side ** 2 * n_bins)
    for offset, fraction in ((0, 1 - remainder), (1, remainder)):
        index = cell + (first + offset) % n_bins
        histogram += np.bincount(index.ravel(), weights=(weight * fraction).ravel(), minlength=histogram.size)
    histogram = histogram.reshape(cells_per_side, cells_per_side, n_bins)
    blocks = sliding_window_view(histogram, (2, 2), axis=(0, 1)).transpose(0, 1, 3, 4, 2).reshape(-1, 36)
    normalized = blocks / np.maximum(np.linalg.norm(blocks, axis=1, keepdims=True), 1e-10)
    clipped = np.minimum(normalized, 0.2)
    return (clipped / np.maximum(np.linalg.norm(clipped, axis=1, keepdims=True), 1e-10)).ravel(), histogram


def gray_cooccurrence(gray):
    levels = 16
    quantized = np.minimum((gray * levels).astype(int), levels - 1)
    h, w = gray.shape
    i, j = np.indices((levels, levels))
    values = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a, b = max(0, -dx), min(w, w - dx)
        first = quantized[:h - dy, a:b]
        second = quantized[dy:, a + dx:b + dx]
        counts = np.bincount((first * levels + second).ravel(), minlength=levels ** 2).reshape(levels, levels)
        symmetric = counts + counts.T
        probability = symmetric / symmetric.sum()
        delta2 = (i - j) ** 2
        mean = float((probability * i).sum())
        variance = float((probability * (i - mean) ** 2).sum())
        positive = probability[probability > 0]
        values.append([
            (probability * delta2).sum(), (probability / (1 + delta2)).sum(), np.linalg.norm(probability),
            (probability * (i - mean) * (j - mean)).sum() / variance if variance else 1.0,
            -np.dot(positive, np.log2(positive)),
        ])
    return np.mean(values, axis=0)


def other_features(rgb, gray):
    pixels = rgb.reshape(-1, 3).astype(np.float64) / 255.0
    mean = pixels.mean(0)
    moments = np.concatenate((mean, pixels.std(0), np.cbrt(np.mean((pixels - mean) ** 3, 0))))
    dy, dx = np.gradient(gray)
    edge = np.hypot(dx, dy)
    return np.concatenate((moments, gray_cooccurrence(gray), [edge.mean(), (edge > 0.15).mean()]))


def describe(rgb):
    gray = to_gray(rgb)
    return {"RGB": color_histogram(rgb), "HSV": color_histogram(rgb, hsv=True), "LBP": lbp_histogram(gray),
            "HOG": hog_vector(gray)[0], "Diger": other_features(rgb, gray)}


def joint_vector(blocks):
    return np.concatenate([blocks[name] for name in GROUPS])


def euclidean(a, b):
    return np.linalg.norm(a - b)


def cosine(a, b):
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    return np.dot(a, b) / scale if scale else float(not (a.any() or b.any()))


def intersection(a, b):
    return np.minimum(a, b).sum()


def chi_square(a, b):
    total = a + b
    mask = total > 0
    return 0.5 * np.sum((a[mask] - b[mask]) ** 2 / total[mask])


def bhattacharyya(a, b):
    coefficient = np.sqrt(a * b).sum()
    return np.sqrt(np.clip(1 - coefficient, 0, 1))


def group_scores(a, b, sigma):
    scaled = (a["Diger"] - b["Diger"]) / sigma
    return np.array([intersection(a["HSV"], b["HSV"]), 1 - bhattacharyya(a["LBP"], b["LBP"]),
                     np.clip(cosine(a["HOG"], b["HOG"]), 0, 1), 1 / (1 + np.sqrt(np.mean(scaled ** 2)))])
