"""Caltech-101 nesne sınıflandırma deneyi."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

from classifiers14 import FEATURE_NAMES, MODELS, SAVED_MODELS, predict_all
from data14 import CLASSES, open_dataset, sample_dataset
from week13.features_week13 import color_histogram, hog_vector, lbp_histogram, to_gray


SEED = 14
SIZE = (128, 128)
DEFAULT_OUT = Path(__file__).resolve().with_name("run")
SHORT_LABELS = ("Uçak", "Moto", "Saat", "Bonsai", "Kelebek")


def open_image(filename):
    with Image.open(filename) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def l2(vector):
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector


def photo_features(filename):
    rgb = np.asarray(open_image(filename).resize(SIZE, Image.Resampling.BILINEAR))
    gray = to_gray(rgb)
    return (
        l2(color_histogram(rgb, hsv=True)),
        l2(lbp_histogram(gray)),
        l2(hog_vector(gray)[0]),
    )


def feature_matrix(samples):
    rows = [photo_features(sample.path) for sample in samples]
    layout = tuple(zip(FEATURE_NAMES, (len(block) for block in rows[0])))
    matrix = np.ascontiguousarray([np.concatenate(parts) for parts in rows], dtype=np.float32)
    labels = np.asarray([sample.label for sample in samples], dtype=np.int32).reshape(-1, 1)
    return matrix, labels, layout


def metrics(expected, actual):
    expected = expected.ravel()
    actual = np.asarray(actual).ravel()
    if expected.shape != actual.shape:
        raise ValueError("Tahmin sayısı ve etiket sayısı farklı.")
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(matrix, (expected, actual), 1)
    correct = int(np.trace(matrix))
    return {"dogru": correct, "toplam": len(expected),
            "dogruluk": correct / len(expected), "matris": matrix.tolist()}


def split_csv(path, train, test):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("kume", "sinif", "dosya"))
        for label, items in (("egitim", train), ("test", test)):
            writer.writerows((label, CLASSES[sample.label], sample.name) for sample in items)


def model_comparison_plot(path, report):
    fig, axes = plt.subplots(3, 3, figsize=(12, 10), layout="constrained")
    for ax, (name, row) in zip(axes.flat, report.items()):
        matrix = np.asarray(row["matris"])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max())
        for i, j in np.ndindex(matrix.shape):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() * 0.58 else "#122641")
        ax.set_xticks(range(len(CLASSES)), SHORT_LABELS, rotation=30, ha="right", fontsize=7)
        ax.set_yticks(range(len(CLASSES)), SHORT_LABELS, fontsize=7)
        ax.set_title(f"{name.replace('_', ' ')} · %{row['dogruluk'] * 100:.1f}", fontsize=10)
    fig.supxlabel("Tahmin edilen sınıf")
    fig.supylabel("Gerçek sınıf")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def mistake_examples(test, predictions, ranking, count=5):
    examples = []
    seen = set()
    for name in ranking:
        for i, sample in enumerate(test):
            predicted = int(predictions[name][i])
            if predicted == sample.label or i in seen:
                continue
            examples.append({"i": i, "model": name, "resim": sample.name,
                             "gercek": CLASSES[sample.label], "tahmin": CLASSES[predicted]})
            seen.add(i)
            if len(examples) == count:
                return examples
    return examples


def mistakes_plot(path, test, examples):
    if not examples:
        return
    fig, axes = plt.subplots(1, len(examples), figsize=(2.7 * len(examples), 3.3),
                             squeeze=False, layout="constrained")
    for ax, item in zip(axes.flat, examples):
        ax.imshow(open_image(test[item["i"]].path))
        ax.set_title(f"{item['gercek']} → {item['tahmin']}\n{item['resim'].split('/')[-1]}", fontsize=9)
        ax.set_xlabel(item["model"].replace("_", " "), fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for edge in ax.spines.values():
            edge.set_visible(False)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def predictions_csv(path, test, predictions):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("dosya", "gercek", *predictions))
        for i, sample in enumerate(test):
            writer.writerow((sample.name, CLASSES[sample.label],
                             *(CLASSES[values[i]] for values in predictions.values())))


def run(source=None, output=DEFAULT_OUT, seed=SEED):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    with open_dataset(source, output / "caltech-101.zip") as (root, provenance):
        train, test = sample_dataset(root, seed)
        x, y, layout = feature_matrix(train)
        q, truth, test_layout = feature_matrix(test)
        if layout != test_layout or x.dtype != np.float32 or y.dtype != np.int32:
            raise ValueError("Öznitelik veya etiket biçimi geçersiz.")
        split_csv(output / "bolunme.csv", train, test)
        np.savez_compressed(output / "features.npz", X_train=x, y_train=y, X_test=q, y_test=truth)
        print(f"{len(train)} eğitim / {len(test)} test · {x.shape[1]} öznitelik", flush=True)

        # Bütün modeller ve özellik seçenekleri baştan sabit. Her eğitim yalnız x ve y ile yapılır.
        all_predictions = {}
        variants = {"hepsi": (slice(None), layout)}
        offset = 0
        for name, width in layout:
            variants[name] = (slice(offset, offset + width), ((name, width),))
            offset += width

        for name, (columns, groups) in variants.items():
            print(f"Model eğitimi · {name}", flush=True)
            all_predictions[name] = predict_all(
                np.ascontiguousarray(x[:, columns]), y,
                np.ascontiguousarray(q[:, columns]), groups, seed, output / "models" / name,
            )

        # Test etiketleri ilk kez bu aşamada değerlendirme için kullanılır.
        baseline = all_predictions["hepsi"]
        comparison = {name: metrics(truth, baseline[name]) for name in MODELS}
        ranking = sorted(comparison, key=lambda name: -comparison[name]["dogruluk"])
        best = ranking[0]
        ablation = {name: {"boyut": sum(width for _, width in groups),
                           **metrics(truth, all_predictions[name][best])}
                    for name, (_, groups) in variants.items()}
        examples = mistake_examples(test, baseline, ranking)
        mistakes_plot(output / "yanlis_siniflandirmalar.jpg", test, examples)
        model_comparison_plot(output / "karisiklik_matrisleri.png", comparison)
        predictions_csv(output / "tahminler.csv", test, baseline)

    summary = {
        "veri": provenance,
        "seed": seed,
        "opencv": cv2.__version__,
        "siniflar": list(CLASSES),
        "dagilim": {name: {"egitim": int((y == i).sum()), "test": int((truth == i).sum())}
                    for i, name in enumerate(CLASSES)},
        "X_egitim": list(x.shape), "X_test": list(q.shape),
        "etiket_egitim": list(y.shape), "etiket_test": list(truth.shape),
        "X_tipi": str(x.dtype), "etiket_tipi": str(y.dtype),
        "gruplar": dict(layout),
        "modeller": comparison,
        "en_iyi": best,
        "ozellik_karsilastirmasi": ablation,
        "yanlis_ornekler": examples,
        "yeniden_yuklenen_modeller": [
            f"models/{variant}/{name}.xml.gz" for variant in variants for name in SAVED_MODELS
        ],
    }
    (output / "sonuclar.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Caltech arşivi veya sınıf klasörlerinin bulunduğu dizin")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Deney çıktı dizini")
    args = parser.parse_args()
    report = run(args.data, args.out)
    print(f"En yüksek test doğruluğu · {report['en_iyi']} · %{100 * report['modeller'][report['en_iyi']]['dogruluk']:.2f}")
