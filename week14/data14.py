"""Caltech-101 girdisini hazırla ve sınıf oranlarını koruyarak ayır."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import NamedTemporaryFile, TemporaryDirectory
import tarfile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np


CLASSES = ("airplanes", "Motorbikes", "watch", "bonsai", "butterfly")
DATA_URL = "https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip?download=1"
ARCHIVE_MD5 = "3138e1922a9193bfa496528edbbc45d0"
IMAGE_SUFFIXES = {".jpg", ".jpeg"}
MAX_IMAGES = 100
TRAIN_FRACTION = 0.7


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int

    @property
    def name(self):
        return f"{CLASSES[self.label]}/{self.path.name}"


def checksum(path, algorithm):
    with path.open("rb") as stream:
        return file_digest(stream, algorithm).hexdigest()


def download_archive(path):
    if path.is_file() and checksum(path, "md5") == ARCHIVE_MD5:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".caltech-", delete=False) as temp:
        pending = Path(temp.name)
    try:
        with urlopen(DATA_URL, timeout=45) as response, pending.open("wb") as output:
            copyfileobj(response, output, length=1024 * 1024)
        if checksum(pending, "md5") != ARCHIVE_MD5:
            raise ValueError("İndirilen arşivin CaltechDATA kontrol toplamı eşleşmedi.")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return path


def is_image(member):
    name = PurePosixPath(member)
    return (
        name.parent.name in CLASSES
        and name.suffix.lower() in IMAGE_SUFFIXES
        and not name.name.startswith(".")
    )


def write_image(root, member, stream):
    name = PurePosixPath(member)
    with (root / name.parent.name / name.name).open("xb") as output:
        copyfileobj(stream, output)


def unpack_images(path, root):
    for name in CLASSES:
        (root / name).mkdir()
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            nested = next(
                (p for p in archive.namelist() if PurePosixPath(p).name == "101_ObjectCategories.tar.gz"),
                None,
            )
            if nested:
                with archive.open(nested) as source:
                    unpack_tar(source, root)
            else:
                for entry in archive.infolist():
                    if not entry.is_dir() and is_image(entry.filename):
                        with archive.open(entry) as source:
                            write_image(root, entry.filename, source)
    else:
        with path.open("rb") as source:
            unpack_tar(source, root)


def unpack_tar(source, root):
    with tarfile.open(fileobj=source, mode="r|*") as archive:
        for entry in archive:
            if entry.isfile() and is_image(entry.name):
                with archive.extractfile(entry) as stream:
                    write_image(root, entry.name, stream)


def category_root(directory):
    for candidate in (directory, directory / "101_ObjectCategories"):
        if all((candidate / name).is_dir() for name in CLASSES):
            return candidate
    raise ValueError("Beş Caltech-101 sınıf klasörü bulunamadı.")


@contextmanager
def open_dataset(source, cache):
    source = download_archive(cache) if source is None else Path(source)
    if source.is_dir():
        yield category_root(source), {"tur": "dizin"}
        return
    if not source.is_file():
        raise FileNotFoundError(f"Veri arşivi bulunamadı ({source}).")
    digest = checksum(source, "md5")
    provenance = {"tur": "arsiv", "md5": digest, "caltechdata_arsivi": digest == ARCHIVE_MD5}
    with TemporaryDirectory(prefix="caltech101-") as folder:
        root = Path(folder)
        unpack_images(source, root)
        yield category_root(root), provenance


def stratified_indices(labels, fraction, seed):
    labels = np.asarray(labels).ravel()
    rng = np.random.default_rng(seed)
    left, right = [], []
    for label in range(len(CLASSES)):
        indices = rng.permutation(np.flatnonzero(labels == label))
        if indices.size < 2:
            raise ValueError(f"{CLASSES[label]} sınıfında ayırmak için yeterli resim yok.")
        cut = min(max(round(indices.size * fraction), 1), indices.size - 1)
        left.extend(indices[:cut])
        right.extend(indices[cut:])
    return rng.permutation(left), rng.permutation(right)


def sample_dataset(root, seed):
    rng = np.random.default_rng(seed)
    samples = []
    for label, name in enumerate(CLASSES):
        filenames = sorted(
            p for p in (root / name).iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES and not p.name.startswith(".")
        )
        indices = rng.permutation(len(filenames))[:MAX_IMAGES]
        samples.extend(Sample(filenames[i], label) for i in indices)
    train_idx, test_idx = stratified_indices([sample.label for sample in samples], TRAIN_FRACTION, seed + 1)
    train = [samples[i] for i in train_idx]
    test = [samples[i] for i in test_idx]
    if {sample.name for sample in train} & {sample.name for sample in test}:
        raise ValueError("Eğitim ve test dosyaları kesişiyor.")
    return train, test
