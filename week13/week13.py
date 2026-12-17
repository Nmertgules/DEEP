"""Tsukuba bölge öznitelikleri ve doğru eşin bulunması."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

from features_week13 import (
    GROUPS, HSV_BINS, RGB_BINS, bhattacharyya, chi_square, cosine, describe, euclidean, group_scores,
    hog_vector, intersection, joint_vector, lbp_codes, to_gray,
)


ROOT = Path(__file__).resolve().parents[1]
SIZE = 48
METHODS = (
    ("Oklid", euclidean, -1), ("Kosinüs", cosine, 1), ("Kesişim", intersection, 1),
    ("Ki-kare", chi_square, -1), ("Bhattacharyya", bhattacharyya, -1),
)


@dataclass(frozen=True)
class Pair:
    x_ref: int
    x_candidate: int
    y: int


def read_images(assets):
    with Image.open(assets / "tsukuba_col3.png") as image:
        reference = np.asarray(image.convert("RGB"))
    with Image.open(assets / "tsukuba_col1.png") as image:
        candidates = np.asarray(image.convert("RGB"))
    with Image.open(assets / "tsukuba_truedisp_col3.png") as image:
        disparity = np.asarray(image, dtype=np.float64) * (2 / 16)
    if reference.shape != candidates.shape or reference.shape[:2] != disparity.shape:
        raise ValueError("Stereo görüntüleri ve fark haritası aynı boyutta olmalı.")
    return reference, candidates, disparity


def select_pairs(disparity, size=SIZE, stride=36):
    height, width = disparity.shape
    pairs = []
    for y in range(6, height - size + 1, stride):
        for x in range(6, width - size + 1, stride):
            window = disparity[y:y + size, x:x + size]
            valid = window[window > 0]
            if valid.size >= window.size * 0.90:
                shift = int(np.rint(np.median(valid)))
                if x + shift + size <= width:
                    pairs.append(Pair(x, x + shift, y))
    if len(pairs) < 2:
        raise ValueError("Referans fark haritasından en az iki geçerli ROI çifti çıkarılamadı.")
    return pairs


def crops(image, pairs, side):
    x_positions = [pair.x_ref if side == "reference" else pair.x_candidate for pair in pairs]
    return [image[pair.y:pair.y + SIZE, x:x + SIZE] for x, pair in zip(x_positions, pairs)]


def score_matrix(left, right, function, sign=1):
    return sign * np.array([[function(a, b) for b in right] for a in left])


def accuracy(similarity):
    correct = np.arange(len(similarity))
    ranks = (similarity > np.diagonal(similarity)[:, None]).sum(axis=1) + 1
    return {"isabet": int((similarity.argmax(axis=1) == correct).sum()), "aday": int(correct.size),
            "ortalama_dogru_es_sirasi": round(float(ranks.mean()), 3)}


def groups_matrix(left, right, sigma):
    return np.array([[group_scores(a, b, sigma) for b in right] for a in left])


def weighted_matrix(scores, weights):
    return np.average(scores, axis=-1, weights=weights)


def compare_metrics(left, right):
    results = {}
    for name in ("RGB", "HSV", "LBP", "HOG", "Diger", "Birlesik"):
        if name == "Birlesik":
            vectors_a = [joint_vector(blocks) for blocks in left]
            vectors_b = [joint_vector(blocks) for blocks in right]
        else:
            vectors_a, vectors_b = ([blocks[name] for blocks in items] for items in (left, right))
        methods = METHODS if name in {"RGB", "HSV", "LBP"} else METHODS[:2]
        results[name] = {title: accuracy(score_matrix(vectors_a, vectors_b, function, sign))
                         for title, function, sign in methods}
    return results


def stress_test(ref_features, other_image, pairs, sigma):
    noise = np.random.default_rng(1319).normal(0, 15, other_image.shape)
    modes = {
        "Normal": other_image,
        "Parlaklık +%30": other_image * 1.30,
        "Parlaklık -%30": other_image * 0.70,
        "Gürültü": other_image + noise,
        "Karanlık ve gürültü": other_image * 0.70 + noise,
    }
    samples = {name: crops(np.clip(image, 0, 255).astype(np.uint8), pairs, "candidate") for name, image in modes.items()}
    samples["90° dönüş"] = [np.rot90(patch) for patch in samples["Normal"]]
    rows = {}
    for name, patches in samples.items():
        scores = groups_matrix(ref_features, [describe(patch) for patch in patches], sigma)
        rows[name] = {group: accuracy(scores[..., i])["isabet"] for i, group in enumerate(GROUPS)}
        rows[name]["Eşit ağırlık"] = accuracy(weighted_matrix(scores, (1, 1, 1, 1)))["isabet"]
        rows[name]["HOG × 3"] = accuracy(weighted_matrix(scores, (1, 1, 3, 1)))["isabet"]
    return rows


def plot_pairs(reference, candidates, pairs, selected, output):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0), layout="constrained")
    for position, (ax, image, title) in enumerate(zip(axes, (reference, candidates), ("Col3 · sorgu", "Col1 · doğru aday"))):
        ax.imshow(image)
        ax.set_title(title)
        ax.set_axis_off()
        for color, index in enumerate(selected):
            pair = pairs[index]
            x = pair.x_ref if position == 0 else pair.x_candidate
            outline = plt.get_cmap("tab10")(color)
            ax.add_patch(Rectangle((x, pair.y), SIZE, SIZE, fill=False, edgecolor=outline, linewidth=2))
            ax.text(x + 2, pair.y + 10, str(index + 1), color="white", fontsize=9,
                    bbox={"facecolor": outline, "edgecolor": "none", "pad": 1})
    fig.savefig(output / "01_roi_ciftleri.png", dpi=115)
    plt.close(fig)


def plot_vectors(patch, features, output):
    gray = to_gray(patch)
    _, hist = hog_vector(gray)
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.1), layout="constrained")
    for ax, title, image, cmap in zip(axes[0], ("ROI", "LBP kodları", "HOG baskın yön"),
                                      (patch, lbp_codes(gray), hist.argmax(-1)), (None, "magma", "twilight")):
        ax.imshow(image, cmap=cmap)
        ax.set_title(title)
        ax.set_axis_off()
    rgb_centers = (np.indices(RGB_BINS).reshape(3, -1).T + 0.5) / RGB_BINS
    hsv_centers = (np.indices(HSV_BINS).reshape(3, -1).T + 0.5) / HSV_BINS
    palettes = (rgb_centers, hsv_to_rgb(hsv_centers), "#316784")
    for ax, title, palette in zip(axes[1], ("RGB", "HSV", "LBP"), palettes):
        bins = len(features[title])
        ax.bar(np.arange(bins), features[title], color=palette, width=0.8)
        ax.set(title=f"{title} · {bins} boyut", xlabel="Kutu", ylabel="Oran")
    fig.savefig(output / "02_oznitelik_vektorleri.png", dpi=115)
    plt.close(fig)


def plot_benchmark(similarity, selected, robustness, count, output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    show = similarity[np.ix_(selected, selected)]
    chart = axes[0].imshow(show, cmap="viridis", vmin=0, vmax=1)
    ids = selected + 1
    axes[0].set(title="Seçili ROI çiftlerinde birleşik skor", xlabel="Col1 adayı", ylabel="Col3 sorgusu",
                xticks=range(len(ids)), yticks=range(len(ids)), xticklabels=ids, yticklabels=ids)
    for i, j in np.ndindex(show.shape):
        axes[0].text(j, i, f"{show[i, j]:.2f}", ha="center", va="center", fontsize=8,
                     color="black" if show[i, j] > 0.63 else "white")
    fig.colorbar(chart, ax=axes[0], shrink=0.76)
    rows = list(robustness)
    y = np.arange(len(rows))
    for offset, label in ((-0.26, "HOG"), (0, "Eşit ağırlık"), (0.26, "HOG × 3")):
        axes[1].barh(y + offset, [robustness[row][label] / count * 100 for row in rows], height=0.24, label=label)
    axes[1].set(title="Değişim altında doğru eşleşme", xlabel="Doğruluk (%)", xlim=(0, 104), yticks=y, yticklabels=rows)
    axes[1].invert_yaxis()
    axes[1].legend(loc="lower right", fontsize=8)
    fig.savefig(output / "03_eslesme_ve_dayaniklilik.png", dpi=115)
    plt.close(fig)


def run(assets=ROOT / "week10" / "assets", output=Path(__file__).with_name("results")):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    reference, candidates, disparity = read_images(Path(assets))
    pairs = select_pairs(disparity)
    selected = np.unique(np.linspace(0, len(pairs) - 1, min(7, len(pairs)), dtype=int))
    patches = crops(reference, pairs, "reference")
    left = [describe(patch) for patch in patches]
    right = [describe(patch) for patch in crops(candidates, pairs, "candidate")]
    sigma = np.maximum(np.std([item["Diger"] for item in left], axis=0), 1e-6)
    comparison = compare_metrics(left, right)
    similarity = weighted_matrix(groups_matrix(left, right, sigma), (1, 1, 1, 1))
    robustness = stress_test(left, candidates, pairs, sigma)

    plot_pairs(reference, candidates, pairs, selected, output)
    plot_vectors(patches[selected[len(selected) // 2]], left[selected[len(selected) // 2]], output)
    plot_benchmark(similarity, selected, robustness, len(pairs), output)
    coordinates = np.array([(p.x_ref, p.x_candidate, p.y) for p in pairs])
    np.savez_compressed(
        output / "roi_vektorleri.npz",
        coordinates=coordinates,
        query=np.stack([joint_vector(patch) for patch in left]).astype(np.float32),
        gallery=np.stack([joint_vector(patch) for patch in right]).astype(np.float32),
    )
    report = {"roi_sayisi": len(pairs), "roi_boyutu": SIZE, "boyutlar": {name: int(v.size) for name, v in left[0].items()},
              "birlesik_boyut": int(joint_vector(left[0]).size), "yontemler": comparison,
              "agirlikli_yontem": accuracy(similarity), "dayaniklilik_isabetleri": robustness}
    (output / "sonuclar.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=ROOT / "week10" / "assets")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("results"))
    args = parser.parse_args()
    info = run(args.assets, args.out)
    print(json.dumps({key: info[key] for key in ("roi_sayisi", "boyutlar", "birlesik_boyut", "agirlikli_yontem", "dayaniklilik_isabetleri")},
                     indent=2, ensure_ascii=False))
