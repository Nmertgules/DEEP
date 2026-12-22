"""Şablon skorları, fikstür ölçümleri ve NumPy eşleştiriciler."""

from time import perf_counter

import cv2
import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


METHODS = (
    "TM_SQDIFF", "TM_SQDIFF_NORMED", "TM_CCORR", "TM_CCORR_NORMED",
    "TM_CCOEFF", "TM_CCOEFF_NORMED",
)


def read_gray(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError(f"Görüntü okunamadı ({path}).")
    return image


def score_image(image, template):
    return cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)


def boxes(scores, shape, minimum):
    height, width = shape
    peak = cv2.dilate(scores, np.ones((3, 3), dtype=np.uint8))
    ys, xs = np.where((scores >= minimum) & (scores == peak))
    if not xs.size:
        return []
    rectangles = [[int(x), int(y), width, height] for x, y in zip(xs, ys)]
    values = scores[ys, xs].astype(float).tolist()
    selected = cv2.dnn.NMSBoxes(rectangles, values, 0.0, 0.30)
    return [(int(xs[i]) + width // 2, int(ys[i]) + height // 2, values[i]) for i in np.ravel(selected)]


def six_methods(image, template, out):
    height, width = template.shape
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.8), layout="constrained")
    overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    scores = {}
    for index, (ax, name) in enumerate(zip(axes.flat, METHODS), 1):
        response = cv2.matchTemplate(image, template, getattr(cv2, name))
        low, high, low_pos, high_pos = cv2.minMaxLoc(response)
        use_min = name.startswith("TM_SQDIFF")
        best, (x, y) = (low, low_pos) if use_min else (high, high_pos)
        scores[name] = {"skor": best, "sol_ust_xy": [x, y], "merkez_xy": [x + width // 2, y + height // 2]}
        heat = ax.imshow(response, cmap="viridis_r" if use_min else "viridis")
        ax.plot(x, y, "+", color="#ff6464", markersize=12, markeredgewidth=1.8)
        ax.set_title(f"{name}\n{'min' if use_min else 'maks'} {best:.4g}", fontsize=9)
        ax.set_axis_off()
        fig.colorbar(heat, ax=ax, shrink=0.7)
        cv2.circle(overlay, (x + width // 2, y + height // 2), 8 + index * 2, (65, 245, 255), 2)
    fig.savefig(out / "01_alti_skor_haritasi.png", dpi=98)
    plt.close(fig)
    cv2.imwrite(str(out / "01_en_iyi_konumlar.png"), overlay)
    return scores


def grid_axis(positions, expected):
    sorted_points = np.sort(list(positions))
    groups = np.split(sorted_points, np.flatnonzero(np.diff(sorted_points) > 32) + 1)
    if len(groups) != expected or not sorted_points.size:
        raise ValueError(f"Fikstür ızgarasında {expected} çizgi bekleniyordu, {len(groups)} aday grup bulundu.")
    return [int(round(np.median(group))) for group in groups]


def fixture_grid(image, template):
    scores = score_image(image, template)
    for minimum in (0.74, 0.65, 0.56):
        candidates = boxes(scores, template.shape, minimum)
        try:
            columns = grid_axis((x for x, _, _ in candidates), 6)
            rows = grid_axis((y for _, y, _ in candidates), 4)
        except ValueError:
            continue
        return scores, [(x, y) for y in rows for x in columns]
    raise ValueError("Fikstür görüntüsünde 4 × 6 düzeni görüntüden güvenle kurulamadı.")


def angle_bank(template):
    height, width = template.shape
    edge = int(min(height, width) * 0.16)
    bank = {}
    for angle in range(360):
        matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, 1)
        rotated = cv2.warpAffine(template, matrix, (width, height), borderMode=cv2.BORDER_REFLECT_101)
        bank[angle] = rotated[edge:height - edge, edge:width - edge].copy()
    return bank


def search_angle(image, x, y, bank):
    height, width = bank[0].shape
    dx, dy = width // 2 + 9, height // 2 + 9
    region = image[max(0, y - dy):y + dy + 1, max(0, x - dx):x + dx + 1]

    def score(angle):
        return float(score_image(region, bank[angle % 360]).max())

    coarse = max(range(0, 360, 8), key=score)
    angle = max(range(coarse - 7, coarse + 8), key=score)
    return score(angle), (angle + 180) % 360 - 180


def empty_slot(image, x, y):
    yy, xx = np.ogrid[:image.shape[0], :image.shape[1]]
    distance = (xx - x) ** 2 + (yy - y) ** 2
    inside = image[distance <= 24 ** 2]
    surround = image[(distance >= 39 ** 2) & (distance <= 49 ** 2)]
    return np.percentile(inside, 90) < np.median(surround) * 0.90


def inspect_slots(image, scores, centers, shape, threshold, bank, verify=False):
    detections = boxes(scores, shape, threshold)
    output = []
    for x, y in centers:
        match = max((value for cx, cy, value in detections if (cx - x) ** 2 + (cy - y) ** 2 <= 14 ** 2), default=None)
        angle = None
        if match is not None and not verify:
            status = "dogru"
        elif match is None and empty_slot(image, x, y):
            status = "bos"
        else:
            rotated_score, angle = search_angle(image, x, y, bank)
            if rotated_score < 0.80:
                status = "kusurlu"
            else:
                status = "egik" if abs(angle) > 3 else "dogru"
        output.append({"merkez_xy": [x, y], "durum": status, "skor": match, "aci_derece": angle})
    return output


def reference_status(slot):
    state = slot["durum"].casefold()
    if state in {"bos", "boş"}:
        return "bos"
    if state == "kusurlu":
        return "kusurlu"
    return "egik" if slot.get("aci_derece") or "eğik" in state or "ters" in state else "dogru"


def evaluate_slots(predicted, reference):
    used = set()
    for expected in reference:
        x, y = expected["merkez_xy"]
        distances = [np.hypot(x - p["merkez_xy"][0], y - p["merkez_xy"][1]) for p in predicted]
        index = int(np.argmin(distances))
        if distances[index] > 16 or index in used:
            raise ValueError("Bulunan cep merkezleri, cevap dosyasındaki 24 farklı ceple örtüşmüyor.")
        used.add(index)
        slot = predicted[index]
        slot["gercek"] = reference_status(expected)
    if len(used) != 24 or len(predicted) != 24:
        raise ValueError("Fikstür değerlendirmesi 24 cep gerektiriyor.")
    return sum(slot["durum"] == slot["gercek"] for slot in predicted)


def fixture_trials(images, template, expected, out):
    grid = {name: fixture_grid(image, template) for name, image in images.items()}
    bank = angle_bank(template)
    cases = [("A", 0.80, False), ("B", 0.60, False), ("B", 0.80, False), ("B", 0.80, True)]
    colors = {"dogru": (100, 230, 95), "bos": (220, 205, 185), "egik": (255, 190, 60), "kusurlu": (255, 70, 70)}
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.8), layout="constrained")
    report = []
    for ax, (name, threshold, verify) in zip(axes.flat, cases):
        image = images[name]
        scores, centers = grid[name]
        slots = inspect_slots(image, scores, centers, template.shape, threshold, bank, verify)
        hits = evaluate_slots(slots, expected[name]["cepler"])
        overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        for slot in slots:
            x, y = slot["merkez_xy"]
            state = slot["durum"]
            cv2.circle(overlay, (x, y), 28, colors[state], 2, cv2.LINE_AA)
            cv2.putText(overlay, state, (x - 23, y + 39), cv2.FONT_HERSHEY_SIMPLEX, 0.44, colors[state], 1, cv2.LINE_AA)
            if state != slot["gercek"]:
                cv2.circle(overlay, (x, y), 34, (250, 94, 220), 2, cv2.LINE_AA)
        ax.imshow(overlay)
        ax.set_title(f"Fikstür {name} · eşik {threshold:.2f}{' + açı' if verify else ''} · {hits}/24")
        ax.set_axis_off()
        report.append({"fikstur": name, "esik": threshold, "aci_kontrolu": verify, "uyum": hits, "cepler": slots})
    fig.savefig(out / "02_cep_siniflari.png", dpi=105)
    plt.close(fig)
    return report


def integral_sums(image, h, w):
    integral = np.pad(image, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    return integral[h:, w:] - integral[:-h, w:] - integral[h:, :-w] + integral[:-h, :-w]


def correlation(image, template, method):
    h, w = template.shape
    rows, cols = image.shape[0] - h + 1, image.shape[1] - w + 1
    if method == "direct":
        windows = sliding_window_view(image, template.shape)
        result = np.empty((rows, cols))
        for row in range(0, rows, 8):
            result[row:row + 8] = np.einsum("ijmn,mn->ij", windows[row:row + 8], template)
        return result
    if method != "fft":
        raise ValueError(f"Bilinmeyen hesaplama yöntemi ({method}).")
    F = np.fft.rfft2(image, axes=(0, 1))
    T = np.fft.rfft2(template, s=image.shape, axes=(0, 1))
    return np.fft.irfft2(F * T.conj(), s=image.shape, axes=(0, 1))[:rows, :cols]


def prepare_arrays(image, template):
    image, template = np.asarray(image, dtype=np.float64), np.asarray(template, dtype=np.float64)
    if image.ndim != 2 or template.ndim != 2 or not template.size:
        raise ValueError("Eşleştirme için iki dolu, iki boyutlu dizi gerekir.")
    if any(t > i for i, t in zip(image.shape, template.shape)):
        raise ValueError("Şablon görüntüden büyük olamaz.")
    return image, template


def my_ssd(image, template, method="fft"):
    image, template = prepare_arrays(image, template)
    squares = integral_sums(image ** 2, *template.shape)
    return np.maximum(squares - 2 * correlation(image, template, method) + np.sum(template ** 2), 0)


def my_ncc(image, template, method="fft"):
    image, template = prepare_arrays(image, template)
    centered = template - template.mean()
    local_sum = integral_sums(image, *template.shape)
    local_variance = integral_sums(image ** 2, *template.shape) - local_sum ** 2 / template.size
    numerator = correlation(image, centered, method)
    denominator = np.sqrt(np.maximum(local_variance, 0) * np.sum(centered ** 2))
    ratio = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-9)
    return np.clip(ratio, -1, 1)


def top_hits(score, reference, template):
    peaks = score.copy()
    h, w = template.shape
    hit_positions = set()
    for _ in reference:
        y, x = np.unravel_index(peaks.argmax(), peaks.shape)
        distances = [np.hypot(x + w // 2 - cx, y + h // 2 - cy) for cx, cy in reference]
        nearest = int(np.argmin(distances))
        if distances[nearest] <= 8:
            hit_positions.add(nearest)
        radius = min(h, w) // 2
        peaks[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1] = -np.inf
    return len(hit_positions)


def compare_numpy(images, template, references, out):
    image = images["A"]
    baseline = []
    for name, function, flag, optimum in (
        ("SSD", my_ssd, cv2.TM_SQDIFF, np.argmin),
        ("NCC", my_ncc, cv2.TM_CCOEFF_NORMED, np.argmax),
    ):
        start = perf_counter()
        reference = cv2.matchTemplate(image, template, flag).astype(np.float64)
        elapsed_cv = (perf_counter() - start) * 1000
        for variant in ("direct", "fft"):
            start = perf_counter()
            actual = function(image, template, variant)
            elapsed = (perf_counter() - start) * 1000
            difference = np.abs(actual - reference)
            best_reference, best_ours = optimum(reference), optimum(actual)
            gap = abs(reference.flat[best_reference] - reference.flat[best_ours])
            baseline.append({
                "algoritma": name, "yontem": variant, "maks_fark": float(difference.max()),
                "ort_fark": float(difference.mean()), "ayni_konum": bool(best_ours == best_reference),
                "en_iyi_skor_farki": float(gap), "sure_ms": round(elapsed, 2), "opencv_ms": round(elapsed_cv, 2),
            })
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 8), layout="constrained")
    gradient = np.linspace(0.49, 1.24, image.shape[1])
    ramp = np.clip(image * gradient, 0, 255).astype(np.uint8)
    robustness = []
    for row, (title, key, sample) in enumerate((("A", "A", image), ("A + eğimli ışık", "A", ramp), ("B", "B", images["B"]))):
        positions = [cell["merkez_xy"] for cell in references[key]["cepler"] if reference_status(cell) == "dogru"]
        maps = [-my_ssd(sample, template), my_ncc(sample, template)]
        ssd, ncc = (top_hits(score, positions, template) for score in maps)
        robustness.append({"durum": title, "gercek": len(positions), "ssd": ssd, "ncc": ncc})
        axes[row, 0].imshow(sample, cmap="gray")
        axes[row, 0].set_title(title)
        for col, (name, count, score) in enumerate(zip(("SSD", "NCC"), (ssd, ncc), maps), 1):
            axes[row, col].imshow(score, cmap="viridis")
            axes[row, col].set_title(f"{name} · {count}/{len(positions)}")
        for ax in axes[row]:
            ax.set_axis_off()
    fig.savefig(out / "03_ssd_ncc.png", dpi=100)
    plt.close(fig)
    return {"sayisal_karsilastirma": baseline, "isik_testi": robustness}
