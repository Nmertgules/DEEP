"""Ders veri setini açar ve bağımsız deneme verisini üretir."""

from contextlib import contextmanager
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np


ARCHIVE = "template_matching_veri_seti.zip"
FIXTURES = ("A", "B")
VIDEOS = ("kolay", "zor")
REQUIRED = {
    "sablon_parca.png", "sablon_konveyor.png",
    *(f"fikstur_{name}.png" for name in FIXTURES),
    *(f"fikstur_{name}_dogru_cevap.json" for name in FIXTURES),
    *(f"konveyor_{name}.mp4" for name in VIDEOS),
    *(f"konveyor_{name}_dogru_cevap.json" for name in VIDEOS),
    *(f"konveyor_{name}_kare_kutulari.json" for name in VIDEOS),
}


def default_source():
    here = Path(__file__).resolve().parent
    for candidate in (Path.cwd() / ARCHIVE, here / ARCHIVE, here / "assets"):
        if candidate.is_file() or (candidate.is_dir() and all((candidate / name).is_file() for name in REQUIRED)):
            return candidate
    return None


def check_data(folder):
    missing = sorted(name for name in REQUIRED if not (folder / name).is_file())
    if missing:
        raise ValueError("Veri setinde eksik dosyalar: " + ", ".join(missing))


@contextmanager
def open_dataset(source=None, demo=False):
    if not demo:
        source = Path(source).expanduser() if source is not None else default_source()
        if source is None:
            raise FileNotFoundError(f"{ARCHIVE} dosyasını --data ile seçin veya --demo kullanın.")
        if source.is_dir():
            check_data(source)
            yield source
            return

    with TemporaryDirectory(prefix="deep-week12-") as temp:
        folder = Path(temp)
        if demo:
            create_demo(folder)
        else:
            with ZipFile(source) as archive:
                extracted = set()
                for item in archive.infolist():
                    name = Path(item.filename.replace("\\", "/")).name
                    if item.is_dir() or name not in REQUIRED:
                        continue
                    if name in extracted:
                        raise ValueError(f"Arşivde aynı dosyadan iki tane var ({name}).")
                    with archive.open(item) as stream, (folder / name).open("wb") as target:
                        shutil.copyfileobj(stream, target)
                    extracted.add(name)
        check_data(folder)
        yield folder


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def part_patch(size, base, kind="hedef"):
    patch = np.full((size, size), base, np.uint8)
    c = size // 2
    if kind == "square":
        cv2.rectangle(patch, (c - 18, c - 18), (c + 18, c + 18), 192, -1, cv2.LINE_AA)
        cv2.circle(patch, (c, c), 9, 94, -1, cv2.LINE_AA)
    elif kind == "hex":
        angle = np.arange(6) * np.pi / 3
        vertices = np.rint(c + 22 * np.column_stack([np.cos(angle), np.sin(angle)])).astype(np.int32)
        cv2.fillConvexPoly(patch, vertices, 198, cv2.LINE_AA)
        cv2.circle(patch, (c, c), 11, 80, -1, cv2.LINE_AA)
    else:
        cv2.circle(patch, (c, c), 25, max(27, base - 16), -1, cv2.LINE_AA)
        cv2.circle(patch, (c, c), 19, 210, -1, cv2.LINE_AA)
        cv2.rectangle(patch, (c + 3, c - 25), (c + 14, c - 12), 246, -1, cv2.LINE_AA)
        cv2.circle(patch, (c - 7, c + 2), 7, 104, -1, cv2.LINE_AA)
        cv2.circle(patch, (c + 7, c + 8), 5, 147, -1, cv2.LINE_AA)
        cv2.line(patch, (c - 11, c - 10), (c + 3, c - 10), 167, 2, cv2.LINE_AA)
    return patch


def turn_patch(patch, angle, base):
    height, width = patch.shape
    transform = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, 1)
    return cv2.warpAffine(patch, transform, (width, height), borderValue=base)


def fixture_patch():
    patch = part_patch(68, 94)
    cv2.circle(patch, (34, 34), 30, 166, 5, cv2.LINE_AA)
    for start in (18, 111, 204, 297):
        cv2.ellipse(patch, (34, 34), (30, 30), 0, start, start + 24, 60, 5, cv2.LINE_AA)
    return patch


def place(image, patch, x, y):
    height, width = patch.shape
    left, top = x - width // 2, y - height // 2
    a, b = max(left, 0), max(top, 0)
    c, d = min(left + width, image.shape[1]), min(top + height, image.shape[0])
    if a < c and b < d:
        image[b:d, a:c] = patch[b - top:d - top, a - left:c - left]


def demo_fixture(folder, key, rng):
    base = 94
    image = np.full((530, 750), base, np.uint8)
    patch = fixture_patch()
    masks = {"A": {1, 10, 19}, "B": {0, 9, 14, 23}}
    angles = {"A": {21: 90}, "B": {3: 6, 18: 35}}
    cells = []
    for row, y in enumerate((98, 208, 318, 428)):
        for col, x in enumerate((104, 212, 320, 428, 536, 644)):
            index = 6 * row + col
            cell = {"satir": row, "sutun": col, "merkez_xy": [x, y], "durum": "dolu"}
            if index in masks[key]:
                cv2.circle(image, (x, y), 30, 166, 5, cv2.LINE_AA)
                cv2.circle(image, (x, y), 25, 35, -1, cv2.LINE_AA)
                cell["durum"] = "bos"
            elif key == "B" and index == 22:
                broken = patch.copy()
                cv2.rectangle(broken, (12, 15), (33, 55), 71, -1)
                cv2.circle(broken, (43, 30), 10, 68, -1)
                place(image, broken, x, y)
                cell["durum"] = "kusurlu"
            else:
                angle = angles[key].get(index, 0)
                place(image, turn_patch(patch, angle, base) if angle else patch, x, y)
                if angle:
                    cell["aci_derece"] = angle
            cells.append(cell)
    if key == "B":
        gradient = np.linspace(0.68, 1.12, image.shape[1], dtype=np.float32)
        noisy = image.astype(np.float32) * gradient + rng.normal(0, 2.8, image.shape)
        image = cv2.GaussianBlur(np.clip(noisy, 0, 255).astype(np.uint8), (3, 3), 0.72)
    cv2.imwrite(str(folder / f"fikstur_{key}.png"), image)
    write_json(folder / f"fikstur_{key}_dogru_cevap.json", {"cepler": cells})


def demo_video(folder, name, rng):
    width, height, frames = 960, 540, 220
    x_line, speed, base = 480, 6, 62
    main_times = (24, 49, 75, 101, 126, 152, 177, 203) if name == "kolay" else (28, 55, 82, 109, 136, 163, 191)
    tracks = [(time, (184, 265, 347)[i % 3], "hedef") for i, time in enumerate(main_times)]
    if name == "zor":
        tracks.extend((time, 225 if i % 2 else 306, "square" if i % 2 else "hex")
                      for i, time in enumerate((40, 70, 98, 125, 155, 184)))
    patches = {kind: part_patch(66, base, kind) for kind in ("hedef", "square", "hex")}
    background = np.full((height, width), base, np.uint8)
    background[:125] = 32
    background[410:] = 32
    for y in (128, 405):
        cv2.line(background, (0, y), (width - 1, y), 118, 3)
    path = folder / f"konveyor_{name}.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, height))
    if not writer.isOpened():
        raise OSError(f"Demo videosu açılamadı ({path}).")
    annotations = []
    try:
        for frame in range(frames):
            image = background.copy()
            objects = []
            for time, y, kind in tracks:
                x = x_line + speed * (frame - time)
                if -33 < x < width + 33:
                    angle = 8 * np.sin(0.038 * frame + time / 17) if name == "zor" else 0
                    if name == "zor" and kind == "hedef" and time in (82, 163):
                        angle += 19 if time == 82 else -19
                    patch = turn_patch(patches[kind], angle, base) if angle else patches[kind]
                    place(image, patch, x, y)
                    if 0 <= x < width:
                        objects.append({"merkez_xy": [x, y], "tur": kind})
            if name == "zor":
                effect = np.sin(frame / 10) * 12 + rng.normal(0, 2.0, image.shape).astype(np.float32)
                image = np.clip(image.astype(np.float32) + effect, 0, 255).astype(np.uint8)
            writer.write(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
            annotations.append(objects)
    finally:
        writer.release()
    events = [{"kare": time, "tur": kind} for time, _, kind in sorted(tracks)]
    write_json(folder / f"konveyor_{name}_dogru_cevap.json", {"gecisler": events})
    write_json(folder / f"konveyor_{name}_kare_kutulari.json", {"kareler": annotations})


def create_demo(folder):
    rng = np.random.default_rng(1206)
    cv2.imwrite(str(folder / "sablon_parca.png"), fixture_patch())
    cv2.imwrite(str(folder / "sablon_konveyor.png"), part_patch(66, 62))
    for key in FIXTURES:
        demo_fixture(folder, key, rng)
    for name in VIDEOS:
        demo_video(folder, name, rng)
