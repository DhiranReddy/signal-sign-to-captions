"""MLP gesture classifier trained on custom hand landmark datasets."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.custom_dataset import DatasetError, load_landmarks
from src.landmark_features import (
    augment_landmarks,
    landmarks_to_features,
    landmarks_to_features_batch,
    transition_poses,
)
from src.model_io import MLPEnsemble, ModelError, dataset_fingerprint, load_model, save_model

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "gesture_mlp.json"

# Trained "between signs" class. Predicting it means: caption nothing.
REJECT_LABEL = "NO_SIGN"


def _build_classifier(random_state: int = 42, backend: str = "sklearn"):
    """
    Standardise, then train to convergence.

    Measured corrections over the original configuration: a StandardScaler (the
    coordinates and distances have different variances), no early stopping (it
    carved a second split out of a small training set and halted early), and a
    wider net with more iterations.

    backend="torch" trains a BatchNorm + dropout MLP in PyTorch instead and
    exports the same JSON. On this dataset it scores 92.7% vs 92.3% under
    5-fold contiguous CV, which is inside the fold-to-fold noise, so sklearn
    stays the default and torch stays optional.
    """
    if backend == "torch":
        from src.torch_mlp import TorchMLP

        return TorchMLP(random_state=random_state)
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(320, 160),
            activation="relu",
            alpha=1e-2,
            max_iter=1200,
            random_state=random_state,
            learning_rate_init=1e-3,
        ),
    )


def contiguous_split(y: np.ndarray, test_size: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Hold out the last `test_size` of each label's rows, in file order.

    Rows are recorded in sessions (a photo shoot, a capture run), so neighbours
    are near-duplicates. A random split puts those twins on both sides and
    scored 96.7%; keeping each label's tail out together scores 91-93%, which
    is what a new session actually gets.
    """
    test: list[int] = []
    for label in np.unique(y):
        rows = np.flatnonzero(y == label)
        k = max(1, int(round(len(rows) * test_size))) if len(rows) > 1 else 0
        test.extend(rows[len(rows) - k :])
    test_idx = np.array(sorted(test), dtype=int)
    return np.setdiff1d(np.arange(len(y)), test_idx), test_idx


def _training_rows(
    L: np.ndarray,
    H: np.ndarray,
    y: np.ndarray,
    *,
    augment_copies: int,
    reject_ratio: float,
    reject_id: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Originals + geometric augmentations + synthetic NO_SIGN transitions, as features."""
    Ls, Hs, ys = [L], [H], [y]
    for _ in range(augment_copies):
        Ls.append(augment_landmarks(L, rng))
        Hs.append(H)
        ys.append(y)
    n_reject = int(len(y) * reject_ratio)
    if n_reject:
        T = transition_poses(L, H, y, n_reject, rng)
        T = np.concatenate([T, augment_landmarks(T, rng)])
        Ls.append(T)
        Hs.append(np.full(len(T), "Right"))
        ys.append(np.full(len(T), reject_id))
    return landmarks_to_features_batch(np.concatenate(Ls), np.concatenate(Hs)), np.concatenate(ys)


def gate(probs: np.ndarray, reject_id: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(accepted mask, argmax) under the live app's confidence/margin gate."""
    ordered = np.sort(probs, axis=1)
    pred = probs.argmax(axis=1)
    margin = ordered[:, -1] - (ordered[:, -2] if probs.shape[1] > 1 else 0.0)
    ok = (ordered[:, -1] >= MLGestureClassifier.MIN_CONFIDENCE) & (
        margin >= MLGestureClassifier.MIN_MARGIN
    )
    if reject_id is not None:
        ok &= pred != reject_id
    return ok, pred


def summarize_weak_classes(
    class_report: dict[str, Any] | None,
    *,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Return per-class metrics sorted ascending by held-out F1 score."""
    if not class_report:
        return []
    rows: list[dict[str, Any]] = []
    for label, entry in class_report.items():
        if label in {"accuracy", "micro avg", "macro avg", "weighted avg"} or not isinstance(entry, dict):
            continue
        if "f1-score" not in entry:
            continue
        rows.append(
            {
                "label": str(label),
                "f1": round(float(entry["f1-score"]), 4),
                "precision": round(float(entry.get("precision", 0.0)), 4),
                "recall": round(float(entry.get("recall", 0.0)), 4),
                "support": int(round(float(entry.get("support", 0)))),
            }
        )
    rows.sort(key=lambda item: (item["f1"], item["recall"], item["label"]))
    return rows[:limit] if limit > 0 else rows


def extract_top_confusions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
    *,
    limit: int = 6,
) -> list[dict[str, Any]]:
    """Return the most frequent off-diagonal mistakes on a prediction split."""
    if len(y_true) == 0 or not labels:
        return []
    indices = np.arange(len(labels))
    cm = confusion_matrix(y_true, y_pred, labels=indices)
    mistakes: list[dict[str, Any]] = []
    for i, true_label in enumerate(labels):
        for j, pred_label in enumerate(labels):
            if i == j:
                continue
            count = int(cm[i, j])
            if count > 0:
                mistakes.append(
                    {"true": str(true_label), "predicted": str(pred_label), "count": count}
                )
    mistakes.sort(key=lambda item: (-item["count"], item["true"], item["predicted"]))
    return mistakes[:limit] if limit > 0 else mistakes


# Reference models the trained network has to beat to justify its existence.
def _baselines(random_state: int = 42) -> dict:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC

    return {
        "knn_k1": KNeighborsClassifier(1),
        "svc_rbf": make_pipeline(StandardScaler(), SVC(C=10)),
        "random_forest": RandomForestClassifier(
            n_estimators=300, n_jobs=-1, random_state=random_state
        ),
    }


def train_and_save(
    model_path: Path | None = None,
    *,
    dataset_path: Path | None = None,
    extra_datasets: list[Path] | None = None,
    min_samples_per_label: int = 20,
    test_size: float = 0.2,
    random_state: int = 42,
    augment_copies: int = 3,
    reject_ratio: float = 0.25,
    backend: str = "sklearn",
    compare_baselines: bool = True,
    cv_folds: int = 5,
    ensemble_size: int = 3,
) -> tuple[Path, dict[str, Any]]:
    """
    Train, evaluate against baselines, and persist the split that was used.

    Every number here comes from rows held out as contiguous blocks (see
    contiguous_split), and augmentation / NO_SIGN rows are only ever built from
    the training side of a split.
    """
    path = (model_path or MODEL_PATH).with_suffix(".json")
    path.parent.mkdir(parents=True, exist_ok=True)

    L, H, y, counts, dataset_path = load_landmarks(
        dataset_path,
        min_samples_per_label=min_samples_per_label,
        extra_datasets=extra_datasets,
    )
    encoder = LabelEncoder()
    y_enc = encoder.fit_transform(y)
    real_labels = [str(c) for c in encoder.classes_]
    reject_id = len(real_labels)
    labels_list = real_labels + ([REJECT_LABEL] if reject_ratio > 0 else [])
    X_real = landmarks_to_features_batch(L, H)

    def fit_one(train_idx: np.ndarray, seed: int):
        rng = np.random.default_rng(seed)
        X_fit, y_fit = _training_rows(
            L[train_idx], H[train_idx], y_enc[train_idx],
            augment_copies=augment_copies, reject_ratio=reject_ratio,
            reject_id=reject_id, rng=rng,
        )
        return _build_classifier(seed, backend).fit(X_fit, y_fit), X_fit, y_fit

    def fit(train_idx: np.ndarray, seed: int):
        """ensemble_size members, each with its own seed and augmentation draw."""
        fitted = Parallel(n_jobs=-1)(
            delayed(fit_one)(train_idx, seed + 1000 * k) for k in range(ensemble_size)
        )
        members = [m for m, _, _ in fitted]
        _, X_fit, y_fit = fitted[0]
        return (members[0] if ensemble_size == 1 else MLPEnsemble(members)), X_fit, y_fit

    train_idx, test_idx = contiguous_split(y_enc, test_size)
    y_test = y_enc[test_idx]
    clf, X_fit, y_fit = fit(train_idx, random_state)

    def full_probs(model, X: np.ndarray) -> np.ndarray:
        """predict_proba over every label id, even if a fold lacked one."""
        out = np.zeros((len(X), len(labels_list)))
        out[:, np.asarray(model.classes_, dtype=int)] = model.predict_proba(X)
        return out

    probs = full_probs(clf, X_real[test_idx])
    accepted, y_pred = gate(probs, reject_id)
    accuracy = float(np.mean(y_pred == y_test))

    # How often a hand caught between two signs is captioned as a letter.
    transitions = transition_poses(
        L[test_idx], H[test_idx], y_test, max(200, len(test_idx)),
        np.random.default_rng(random_state + 1),
    )
    t_accepted, _ = gate(
        full_probs(clf, landmarks_to_features_batch(transitions, np.full(len(transitions), "Right"))),
        reject_id,
    )

    class_report = classification_report(
        y_test,
        y_pred,
        labels=np.arange(len(real_labels)),
        target_names=real_labels,
        zero_division=0,
        output_dict=True,
    )
    weakest_classes = summarize_weak_classes(class_report, limit=5)
    top_confusions = extract_top_confusions(y_test, y_pred, labels_list, limit=6)

    # A single split flatters whichever model happens to suit it, so also
    # report cross-validated accuracy. Folds are contiguous (no shuffle) for the
    # same reason as the split, and each fold augments only its own train side.
    # Per-label F1 is pooled over every fold's predictions: one held-out block
    # has ~60 rows per letter, too few to judge a letter on.
    cv_mean = cv_std = None
    cv_report = None
    if cv_folds > 1 and len(y_enc) >= cv_folds * len(real_labels):
        folds = list(StratifiedKFold(cv_folds).split(X_real, y_enc))
        # Every (fold, member) fit in one parallel batch.
        fitted = Parallel(n_jobs=-1)(
            delayed(fit_one)(tr, random_state + i + 1000 * k)
            for i, (tr, _) in enumerate(folds)
            for k in range(ensemble_size)
        )
        results = []
        for i, (_, te) in enumerate(folds):
            members = [m for m, _, _ in fitted[i * ensemble_size : (i + 1) * ensemble_size]]
            probs_te = np.mean([full_probs(m, X_real[te]) for m in members], axis=0)
            results.append((te, probs_te.argmax(1)))
        scores = np.array([np.mean(pred == y_enc[te]) for te, pred in results])
        cv_mean, cv_std = float(scores.mean()), float(scores.std())
        oof = np.empty_like(y_enc)
        for te, pred in results:
            oof[te] = pred
        cv_report = classification_report(
            y_enc, oof, labels=np.arange(len(real_labels)), target_names=real_labels,
            zero_division=0, output_dict=True,
        )

    # A trained network only earns its place if it beats the obvious
    # alternatives trained on the same rows.
    baseline_scores: dict[str, float] = {}
    if compare_baselines:
        for name, model in _baselines(random_state).items():
            try:
                model.fit(X_fit, y_fit)
                baseline_scores[name] = float(np.mean(model.predict(X_real[test_idx]) == y_test))
            except Exception:  # a baseline failing must not fail the run
                continue

    best_baseline = max(baseline_scores.items(), key=lambda kv: kv[1], default=None)

    metadata: dict[str, Any] = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(dataset_path),
        "backend": backend,
        "feature_length": int(X_real.shape[1]),
        "min_samples_per_label": int(min_samples_per_label),
        "sample_count": int(len(y)),
        "label_counts": counts,
        "test_size": float(test_size),
        "split_method": "contiguous tail per label",
        "random_state": int(random_state),
        "augment_copies": int(augment_copies),
        "ensemble_size": int(ensemble_size),
        "reject_label": REJECT_LABEL if reject_ratio > 0 else None,
        "reject_ratio": float(reject_ratio),
        "train_samples": int(len(train_idx)),
        "train_rows_after_augmentation": int(len(y_fit)),
        "test_accuracy": accuracy,
        "accepted_correct_rate": float(np.mean(accepted & (y_pred == y_test))),
        "accepted_wrong_rate": float(np.mean(accepted & (y_pred != y_test))),
        "transition_false_accept_rate": float(np.mean(t_accepted)),
        "cv_folds": int(cv_folds),
        "cv_accuracy_mean": cv_mean,
        "cv_accuracy_std": cv_std,
        "baseline_accuracy": baseline_scores,
        "beats_best_baseline": (
            None if not best_baseline else bool(accuracy >= best_baseline[1])
        ),
        # Persist the exact evaluation rows. Reproducing the split from a seed
        # breaks silently as soon as the dataset grows, which would score a
        # model against data it trained on.
        "split": {
            "dataset_fingerprint": dataset_fingerprint(y),
            "n_samples": int(len(y)),
            "test_indices": [int(i) for i in test_idx],
        },
        "weakest_classes": weakest_classes,
        "top_confusions": top_confusions,
        "classification_report": class_report,
        "cv_weakest_classes": summarize_weak_classes(cv_report, limit=5),
        "cv_classification_report": cv_report,
    }

    save_model(path, clf, labels_list, metadata)
    return path, metadata


class MLGestureClassifier:
    """Loads trained MLP and predicts gesture from landmarks."""

    MIN_CONFIDENCE = 0.56
    MIN_MARGIN = 0.10

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        dataset_path: Path | None = None,
        auto_train_if_missing: bool = True,
    ):
        self._model = None
        self._metadata: dict[str, Any] = {}
        self._path = model_path or MODEL_PATH
        self._dataset_path = dataset_path
        self._auto_train_if_missing = auto_train_if_missing
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            if not self._auto_train_if_missing:
                return
            try:
                self._path = train_and_save(self._path, dataset_path=self._dataset_path)[0]
            except DatasetError as exc:
                print(f"Custom gesture model not found and no dataset available: {exc}")
                return
        try:
            self._model, self._metadata = load_model(self._path)
        except ModelError as exc:
            print(f"Could not load gesture model: {exc}")
            return

    def predict(self, landmarks: list[tuple], handedness: str) -> tuple[str | None, float]:
        if self._model is None:
            return None, 0.0

        features = landmarks_to_features(landmarks, handedness)
        probs = self._model.predict_proba(features.reshape(1, -1))[0]
        idx = int(np.argmax(probs))
        confidence = float(probs[idx])
        sorted_probs = np.sort(probs)
        margin = float(sorted_probs[-1] - sorted_probs[-2]) if len(sorted_probs) > 1 else confidence

        label = str(self._model.classes_[idx])
        if label == REJECT_LABEL or confidence < self.MIN_CONFIDENCE or margin < self.MIN_MARGIN:
            return None, confidence

        return label, confidence

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)
