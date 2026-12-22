"""Week 13 benzerliğiyle k-NN ve OpenCV model eğitimleri."""

from pathlib import Path
import sys

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from week13.features_week13 import bhattacharyya, cosine, intersection


K_VALUES = (1, 3, 5)
KNN_OWN = tuple(f"KNN_OZEL_{k}" for k in K_VALUES)
KNN_OPENCV = tuple(f"KNN_OPENCV_{k}" for k in K_VALUES)
SAVED_MODELS = ("SVM_LINEAR", "SVM_RBF", "RTREES")
MODELS = KNN_OWN + KNN_OPENCV + SAVED_MODELS
FEATURE_NAMES = ("renk", "lbp", "hog")


def histogram_similarity(a, b):
    return 1.0 - bhattacharyya(a, b)


def feature_blocks(matrix, layout):
    blocks = []
    start = 0
    for name, width in layout:
        values = np.asarray(matrix[:, start:start + width], dtype=np.float64)
        start += width
        if name != "hog":
            mass = values.sum(axis=1, keepdims=True)
            values = np.divide(values, mass, out=np.zeros_like(values), where=mass > 0)
        blocks.append(values)
    if start != matrix.shape[1]:
        raise ValueError("Öznitelik grupları matrise uymuyor.")
    return blocks


def closest_order(train, query, layout):
    training = feature_blocks(train, layout)
    queries = feature_blocks(query, layout)
    measures = {"renk": intersection, "lbp": histogram_similarity, "hog": cosine}
    closest = np.empty((len(query), min(max(K_VALUES), len(train))), dtype=np.intp)
    for index, row in enumerate(zip(*queries)):
        total = np.zeros(len(train))
        for (name, _), vector, candidates in zip(layout, row, training):
            score = measures[name]
            total += np.fromiter((score(vector, item) for item in candidates), dtype=float, count=len(train))
        distance = 1 - np.clip(total / len(layout), 0.0, 1.0)
        closest[index] = np.argsort(distance, kind="stable")[:closest.shape[1]]
    return closest


def vote(labels, neighbors, k):
    if k < 1 or k > neighbors.shape[1]:
        raise ValueError("k, kullanılabilir komşu sayısıyla uyumlu olmalı.")
    choices = np.asarray(labels).ravel()[neighbors[:, :k]]
    output = np.empty(len(choices), dtype=np.int32)
    for i, row in enumerate(choices):
        counts = np.bincount(row)
        # Oylar eşitse, eşitliği oluşturan sınıflardan en yakın olanı al.
        output[i] = row[np.argmax(counts[row])]
    return output


def make_knn(x, y):
    model = cv2.ml.KNearest_create()
    if not model.train(x, cv2.ml.ROW_SAMPLE, y):
        raise RuntimeError("OpenCV KNearest eğitilemedi.")
    return model


def predict_knn(model, query, k):
    return model.findNearest(query, k)[1].ravel().astype(np.int32)


def fit_model(name, x, y, seed):
    cv2.setRNGSeed(seed)
    if name.startswith("SVM_"):
        model = cv2.ml.SVM_create()
        model.setType(cv2.ml.SVM_C_SVC)
        model.setKernel(cv2.ml.SVM_LINEAR if name == "SVM_LINEAR" else cv2.ml.SVM_RBF)
        c_grid = cv2.ml.ParamGrid_create(0.25, 64, 4)
        gamma_grid = cv2.ml.ParamGrid_create(0.0125, 3.2, 4)
        trained = model.trainAuto(x, cv2.ml.ROW_SAMPLE, y, kFold=5, Cgrid=c_grid, gammaGrid=gamma_grid)
        loader = cv2.ml.SVM_load
    elif name == "RTREES":
        model = cv2.ml.RTrees_create()
        model.setMaxDepth(18)
        model.setMinSampleCount(2)
        model.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 160, 0))
        trained = model.train(x, cv2.ml.ROW_SAMPLE, y)
        loader = cv2.ml.RTrees_load
    else:
        raise ValueError(f"Bilinmeyen model ({name}).")
    if not trained:
        raise RuntimeError(f"{name} eğitimi başarısız.")
    return model, loader


def saved_prediction(name, x, y, query, seed, directory=None):
    model, loader = fit_model(name, x, y, seed)
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{name}.xml.gz"
        model.save(str(path))
        model = loader(str(path))
        if not model.isTrained():
            raise RuntimeError(f"{path.name} dosyasından eğitilmiş model yüklenemedi.")
    return model.predict(query)[1].ravel().astype(np.int32)


def predict_all(x, y, query, layout, seed, directory=None):
    order = closest_order(x, query, layout)
    predictions = {name: vote(y, order, k) for name, k in zip(KNN_OWN, K_VALUES)}
    knn = make_knn(x, y)
    predictions.update({name: predict_knn(knn, query, k) for name, k in zip(KNN_OPENCV, K_VALUES)})
    for name in SAVED_MODELS:
        predictions[name] = saved_prediction(name, x, y, query, seed, directory)
    return predictions
