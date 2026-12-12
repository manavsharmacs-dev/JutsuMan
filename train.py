"""Train a model on every gesture recorded in data/.

Each file data/<name>.csv becomes one gesture class called <name>. The trained
model is saved to models/custom_gestures.joblib and main.py picks it up
automatically the next time it starts.
"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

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
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
        pred = cross_val_predict(model, X, y, cv=cv)
        print(f"\nOverall accuracy: {(pred == y).mean():.0%}")
        print("\nHow often each gesture was recognized correctly:")
        for n in names:
            mask = y == n
            right = (pred[mask] == n).mean()
            wrong = {m: int((pred[mask] == m).sum()) for m in names if m != n and (pred[mask] == m).any()}
            mistakes = ", ".join(f"{c} as {m}" for m, c in wrong.items())
            print(f"  {n:20s} {right:5.0%}" + (f"   (mistaken: {mistakes})" if mistakes else ""))
        print("\nLow % on a gesture  -> it gets MISSED: record more of it, from more angles.")
        print("Low % on _none      -> random hands FIRE it: record more _none near-misses.")

    model.fit(X, y)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")
    print("\nNow add your gestures to config.yaml under 'gestures:' and run python main.py")


if __name__ == "__main__":
    main()
