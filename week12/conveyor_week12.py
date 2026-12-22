"""Konveyör tespiti, iz sürme ve çizgi geçişi değerlendirmesi."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import hypot

import cv2
import matplotlib.pyplot as plt
import numpy as np

from matching_week12 import boxes, score_image


LINE_X = 480


def open_video(path):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise OSError(f"Video okunamadı ({path}).")
    return capture


def scan_video(path, template, annotations=None, minimum=0.45):
    capture = open_video(path)
    frames, by_type = [], defaultdict(list)
    h, w = template.shape
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            index = len(frames)
            if frame.shape[1] <= LINE_X:
                raise ValueError(f"Video genişliği {LINE_X} pikseldeki sayım çizgisini kapsamalı.")
            scores = score_image(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), template)
            frames.append(boxes(scores, template.shape, minimum))
            if annotations is not None and index < len(annotations) and index % 3 == 0:
                for item in annotations[index]:
                    cx, cy = item["merkez_xy"]
                    x, y = int(round(cx)) - w // 2, int(round(cy)) - h // 2
                    if 5 <= x < scores.shape[1] - 5 and 5 <= y < scores.shape[0] - 5:
                        by_type[item["tur"]].append(float(scores[y - 5:y + 6, x - 5:x + 6].max()))
    finally:
        capture.release()
    if not frames:
        raise ValueError(f"Videodan kare alınamadı ({path}).")
    return frames, dict(by_type)


@dataclass
class Track:
    uid: int
    x: int
    y: int
    frame: int
    vx: float = 0.0
    vy: float = 0.0
    counted: bool = False


def track_crossings(frames, threshold, line=LINE_X, max_miss=3):
    active, crossings, annotated = [], [], []
    next_id = 0
    for number, all_detections in enumerate(frames):
        detections = [(x, y, score) for x, y, score in all_detections if score >= threshold]
        active = [item for item in active if number - item.frame <= max_miss + 1]
        pairs = []
        for i, item in enumerate(active):
            gap = number - item.frame
            predicted = (item.x + item.vx * gap, item.y + item.vy * gap)
            for j, (x, y, _) in enumerate(detections):
                distance = hypot(x - predicted[0], y - predicted[1])
                if distance <= 24 + 3 * gap:
                    pairs.append((distance, i, j))
        used_tracks, used_detections, labelled = set(), set(), []
        for _, i, j in sorted(pairs):
            if i in used_tracks or j in used_detections:
                continue
            used_tracks.add(i)
            used_detections.add(j)
            item = active[i]
            x, y, score = detections[j]
            gap = number - item.frame
            if not item.counted and item.x < line <= x:
                fraction = (line - item.x) / (x - item.x)
                crossings.append(int(np.ceil(item.frame + fraction * gap)))
                item.counted = True
            item.vx, item.vy = (x - item.x) / gap, (y - item.y) / gap
            item.x, item.y, item.frame = x, y, number
            labelled.append((item.uid, x, y, score))
        for j, (x, y, score) in enumerate(detections):
            if j not in used_detections:
                next_id += 1
                active.append(Track(next_id, x, y, number))
                labelled.append((next_id, x, y, score))
        annotated.append(labelled)
    return sorted(crossings), annotated


def score_crossings(predicted, truth, tolerance=2):
    targets = [int(event["kare"]) for event in truth if event["tur"] == "hedef"]
    distractors = [(int(event["kare"]), event["tur"]) for event in truth if event["tur"] != "hedef"]
    pairs = [(abs(p - target), i, j) for i, p in enumerate(predicted)
             for j, target in enumerate(targets) if abs(p - target) <= tolerance]
    used_predictions, used_targets = set(), set()
    for _, i, j in sorted(pairs):
        if i not in used_predictions and j not in used_targets:
            used_predictions.add(i)
            used_targets.add(j)
    false_types = Counter()
    for i, frame in enumerate(predicted):
        if i not in used_predictions:
            candidates = [(abs(frame - moment), kind) for moment, kind in distractors if abs(frame - moment) <= tolerance]
            false_types[min(candidates)[1] if candidates else "bilinmeyen"] += 1
    return {"sayilan": len(predicted), "beklenen": len(targets), "dogru": len(used_targets),
            "kacan": len(targets) - len(used_targets), "yanlis": sum(false_types.values()),
            "yanlis_tur": dict(false_types)}


def write_counted_video(path, out, labelled, crossings, shape, line=LINE_X):
    capture = open_video(path)
    writer = None
    sample = crossings[len(crossings) // 2] if crossings else len(labelled) // 2
    count = np.searchsorted(crossings, np.arange(len(labelled)), side="right")
    h, w = shape
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        dimensions = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, dimensions)
        if not writer.isOpened():
            raise OSError(f"Sayaçlı video yazılamadı ({out}).")
        for number, entries in enumerate(labelled):
            ok, frame = capture.read()
            if not ok:
                raise OSError(f"Video tekrar okunurken {number}. kare eksik.")
            cv2.line(frame, (line, 0), (line, dimensions[1] - 1), (23, 218, 245), 2)
            for uid, x, y, score in entries:
                cv2.rectangle(frame, (x - w // 2, y - h // 2), (x + w // 2, y + h // 2), (75, 235, 120), 2)
                cv2.putText(frame, f"#{uid} {score:.2f}", (x - w // 2, max(y - h // 2 - 5, 13)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (75, 235, 120), 1, cv2.LINE_AA)
            cv2.rectangle(frame, (12, 10), (210, 53), (18, 18, 18), -1)
            cv2.putText(frame, f"Sayac: {count[number]}", (22, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                        (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(frame)
            if number == sample:
                cv2.imwrite(str(out.with_suffix(".jpg")), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
    finally:
        capture.release()
        if writer is not None:
            writer.release()


def threshold_trials(frames, reference):
    rows = []
    for percent in range(50, 91):
        threshold = percent / 100
        predicted, _ = track_crossings(frames, threshold)
        rows.append({"esik": threshold, **score_crossings(predicted, reference)})
    return rows


def clean_ranges(rows):
    valid = np.array([row["esik"] for row in rows if not (row["yanlis"] or row["kacan"])])
    if not valid.size:
        return []
    groups = np.split(valid, np.flatnonzero(np.diff(valid) > 0.011) + 1)
    return [[float(group[0]), float(group[-1])] for group in groups]


def threshold_plots(rows, regular_scores, alternate_scores, out):
    friendly = {"hedef": "Hedef", "square": "Kare pul", "hex": "Altıgen somun"}
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.6), layout="constrained")
    for name in ("dogru", "yanlis", "kacan"):
        axes[0].plot([row["esik"] for row in rows], [row[name] for row in rows], label=name)
    axes[0].set(title="Geçiş sayımının eşik etkisi", xlabel="Eşik", ylabel="Adet")
    axes[0].legend()
    for ax, title, scores in zip(axes[1:], ("Bant şablonu", "Fikstür şablonu"), (regular_scores, alternate_scores)):
        for kind, values in scores.items():
            ax.hist(values, bins=np.linspace(-0.15, 1, 35), density=True, alpha=0.5, label=friendly.get(kind, kind))
        ax.set(title=title, xlabel="Benzerlik", ylabel="Yoğunluk")
        if scores:
            ax.legend(fontsize=8)
    fig.savefig(out / "05_esik_ve_sablon.png", dpi=106)
    plt.close(fig)
