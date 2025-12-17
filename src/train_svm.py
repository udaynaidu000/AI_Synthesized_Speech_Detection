# train_svm.py
# Train an SVM classifier on the tabular features described in the FYP.
# Follows the methodology in the uploaded thesis. :contentReference[oaicite:0]{index=0}

import os
import glob
import argparse
import json
from tqdm import tqdm

import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

from src.features import extract_all_features


def build_feature_matrix(data_dir, classes=("human", "ai")):
    X = []
    y = []
    paths = []
    for label_idx, cls in enumerate(classes):
        cls_dir = os.path.join(data_dir, cls)
        files = sorted(glob.glob(os.path.join(cls_dir, "*.wav")))
        print(f"Found {len(files)} files for class '{cls}' in {cls_dir}")
        for f in tqdm(files, desc=f"Extracting {cls}"):
            feat = extract_all_features(f)
            X.append(feat)
            y.append(label_idx)
            paths.append(f)
    X = np.array(X)
    y = np.array(y)
    return X, y, paths


def save_confusion_and_report(y_true, y_pred, out_dir, run_name="run"):
    os.makedirs(out_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    labels = ["human", "ai"]

    # save confusion matrix plot
    plt.figure(figsize=(4, 4))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion matrix")
    plt.colorbar()
    ticks = np.arange(len(labels))
    plt.xticks(ticks, labels, rotation=45)
    plt.yticks(ticks, labels)
    thresh = cm.max() / 2.0
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], "d"),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"svm_confusion_{run_name}.png"))
    plt.close()

    # save classification report JSON
    report = classification_report(y_true, y_pred, target_names=labels, output_dict=True)
    report["accuracy"] = accuracy_score(y_true, y_pred)
    with open(os.path.join(out_dir, f"svm_report_{run_name}.json"), "w") as fh:
        json.dump(report, fh, indent=2)


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)

    # 1) Build dataset features
    X, y, paths = build_feature_matrix(args.data_dir)
    if X.size == 0:
        print("No features found. Make sure your data directory has WAV files in 'human' and 'ai' subfolders.")
        return

    # 2) Train/test split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # 3) Scale features
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    # 4) Grid search SVM (small grid to save time)
    param_grid = {
        "C": [0.1, 1, 10],
        "kernel": ["rbf", "linear"],
        "gamma": ["scale", "auto"]
    }
    svc = SVC(probability=True)
    gs = GridSearchCV(svc, param_grid, cv=3, scoring="accuracy", n_jobs=-1, verbose=1)
    print("Starting GridSearchCV for SVM...")
    gs.fit(X_train_s, y_train)
    best = gs.best_estimator_
    print("Best params:", gs.best_params_)

    # 5) Evaluate
    y_pred = best.predict(X_val_s)
    acc = accuracy_score(y_val, y_pred)
    print(f"Validation accuracy: {acc:.4f}")
    print(classification_report(y_val, y_pred, target_names=["human", "ai"]))

    # 6) Save model + scaler
    model_path = os.path.join(args.out_dir, f"svm_{args.run_name}.pkl")
    joblib.dump({"model": best, "scaler": scaler}, model_path)
    print("Saved model to:", model_path)

    # 7) Save confusion matrix & report
    save_confusion_and_report(y_val, y_pred, args.out_dir, run_name=args.run_name)
    print("Saved confusion matrix and report in:", args.out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SVM on speech features")
    parser.add_argument("--data_dir", type=str, default="./data", help="Path to data folder with 'human' and 'ai' subfolders")
    parser.add_argument("--out_dir", type=str, default="./models", help="Output folder for model and reports")
    parser.add_argument("--run_name", type=str, default="run1", help="Name for this run (used in filenames)")
    args = parser.parse_args()
    main(args)
