"""Train a model on every gesture recorded in data/.

Each file data/<name>.csv becomes one gesture class called <name>. The trained
model is saved to models/custom_gestures.joblib and main.py picks it up
automatically the next time it starts.
"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

from features import NUM_FEATURES

DATA_DIR = Path(__file__).parent / "data"
MODEL_PATH = Path(__file__).parent / "models" / "custom_gestures.joblib"
MIN_SAMPLES = 50


def load_data():
    X, y = [], []
    for csv_path in sorted(DATA_DIR.glob("*.csv")):
        rows = np.loadtxt(csv_path, delimiter=",", ndmin=2, dtype=np.float32)
        if rows.size == 0:
            continue
        if rows.shape[1] != NUM_FEATURES:
            raise SystemExit(f"{csv_path.name} has the wrong format. Delete it and record again.")
        X.append(rows)
        y += [csv_path.stem] * len(rows)
    if not X:
        raise SystemExit("No recordings found. Run: python record.py <gesture_name>")
    return np.vstack(X), np.array(y)


def main():
    X, y = load_data()
    names, counts = np.unique(y, return_counts=True)

    print("Recorded gestures:")
    for n, c in zip(names, counts):
        warn = "  <- record more (aim for 150+)" if c < MIN_SAMPLES else ""
        print(f"  {n:20s} {c:5d} samples{warn}")

    if "_none" not in names:
        print("\nTip: record a '_none' class (python record.py _none) so random hand")
        print("positions don't get mistaken for your gestures.")
    if len(names) < 2:
        raise SystemExit("\nNeed at least 2 classes to train. Record another gesture or '_none'.")

    model = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1)

    if counts.min() >= 5:
        folds = min(5, counts.min())
        scores = cross_val_score(model, X, y, cv=folds)
        print(f"\nEstimated accuracy: {scores.mean():.0%}")
        if scores.mean() < 0.9:
            print("Gestures may be too similar, or need more samples. Consider re-recording.")

    model.fit(X, y)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")
    print("\nNow add your gestures to config.yaml under 'gestures:' and run python main.py")


if __name__ == "__main__":
    main()
