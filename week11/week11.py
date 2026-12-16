"""Yerel histogram, LBP, HOG, SIFT ve ORB deneyleri."""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage import data, feature


def local_histogram_mode(gray, window=5):
    """Sekiz parlaklık aralığından yerel modu bulup görüntü seviyesine çevir."""
    if window < 1 or window % 2 == 0:
        raise ValueError("Pencere boyutu pozitif ve tek olmalı.")
    if gray.ndim != 2 or gray.dtype != np.uint8 or gray.size == 0:
        raise ValueError("Girdi, boş olmayan 8 bit gri seviye görüntü olmalı.")

    bins = gray // 32
    local_counts = []
    for index in range(8):
        mask = (bins == index).astype(np.float32)
        counts = cv2.boxFilter(
            mask, -1, (window, window), normalize=False, borderType=cv2.BORDER_REFLECT_101
        )
        local_counts.append(counts)
    return (np.argmax(local_counts, axis=0) * 32).astype(np.uint8)


def read_gray(path=None):
    if path is None:
        return data.coins()
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Görüntü okunamadı ({path}).")
    return gray


def save_panels(path, panels, columns):
    rows = (len(panels) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(3.4 * columns, 3.0 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, image, options) in zip(axes.flat, panels):
        ax.imshow(image, **options)
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=108, bbox_inches="tight")
    plt.close(fig)


def run(image_path=None, output=Path(__file__).with_name("results")):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    gray = read_gray(image_path)

    # Görev 1. Her kutu için ikili maske üzerinde toplam alarak komşu sayılır.
    gray_scale = dict(cmap="gray", vmin=0, vmax=255)
    histogram = local_histogram_mode(gray)
    raw_histogram_path = output / "01_yerel_histogram_ham.png"
    if not cv2.imwrite(str(raw_histogram_path), histogram):
        raise OSError(f"Ham histogram sonucu yazılamadı ({raw_histogram_path}).")
    save_panels(
        output / "01_yerel_histogram.png",
        [("Girdi", gray, gray_scale), ("5 × 5 komşuluk modu", histogram, gray_scale)],
        2,
    )
    windows = [(3, local_histogram_mode(gray, 3)), (5, histogram), (9, local_histogram_mode(gray, 9))]
    save_panels(
        output / "01_pencere_etkisi.png",
        [(f"{size} × {size} pencere", result, gray_scale) for size, result in windows],
        3,
    )

    # Görev 2. 16 komşu için uniform LBP kodları 0–17 arasındadır.
    lbp = feature.local_binary_pattern(gray, 16, 2, method="uniform")
    save_panels(
        output / "02_lbp.png",
        [("Girdi", gray, gray_scale), ("Uniform LBP", lbp, dict(cmap="magma", vmin=0, vmax=17))],
        2,
    )

    # Görev 3. Kenar yönlerinin düzenini gösteren ikinci çıktı HOG görselidir.
    hog_vector, hog_image = feature.hog(
        gray, orientations=8, pixels_per_cell=(16, 16), cells_per_block=(1, 1), visualize=True
    )
    high = max(float(np.percentile(hog_image, 99.8)), 1e-8)
    save_panels(
        output / "03_hog.png",
        [("Girdi", gray, gray_scale), ("Hücre yönleri", hog_image, dict(cmap="gray", vmin=0, vmax=high))],
        2,
    )

    # Görev 4 ve 5. Anahtar noktaları çiz, tanımlayıcı boyutunu ölç.
    sift_points, sift_desc = cv2.SIFT_create().detectAndCompute(gray, None)
    orb_points, orb_desc = cv2.ORB_create(nfeatures=500).detectAndCompute(gray, None)
    for file_name, title, points, flags, color in (
        ("04_sift.png", "SIFT", sift_points, cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS, (0, 210, 255)),
        ("05_orb.png", "ORB", orb_points, cv2.DRAW_MATCHES_FLAGS_DEFAULT, (255, 180, 0)),
    ):
        overlay = cv2.drawKeypoints(gray, points, None, color=color, flags=flags)
        rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        save_panels(output / file_name, [(f"{title} · {len(points)} nokta", rgb, {})], 1)

    summary = {
        "girdi": "skimage.data.coins" if image_path is None else Path(image_path).name,
        "boyut": list(gray.shape),
        "histogram_seviyeleri": np.unique(histogram).tolist(),
        "lbp_gozlenen_kod": int(np.unique(lbp).size),
        "hog_vektor_boyutu": int(hog_vector.size),
        "sift_nokta": len(sift_points),
        "sift_tanimlayici": [] if sift_desc is None else list(sift_desc.shape),
        "orb_nokta": len(orb_points),
        "orb_tanimlayici": [] if orb_desc is None else list(orb_desc.shape),
    }
    (output / "sonuclar.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="İsteğe bağlı test görüntüsü")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("results"))
    args = parser.parse_args()
    print(json.dumps(run(args.image, args.out), ensure_ascii=False, indent=2))
