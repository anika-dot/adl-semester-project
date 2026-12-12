"""
ADL Semester Project - ANPHY-Sleep
Joint comparison of CNN baseline, Bayesian CNN and Transformer on the test subjects.

Needs (all on the same test split):
    data/model_data/test.npz                       true labels y
    data/predictions/cnn_baseline.npy              (N, 5)    softmax
    data/predictions/cnn_bayesian_samples.npy      (T, N, 5) MC samples
    data/predictions/transformer.npy               (N, 5)    softmax
    data/predictions/transformer_mc_samples.npy    (T, N, 5) MC dropout samples
Models whose file is missing are skipped.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, cohen_kappa_score, confusion_matrix

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
PRED_DIR = os.path.join(DATA_DIR, "predictions")
RESULT_DIR = os.path.join(DATA_DIR, "results")
os.makedirs(RESULT_DIR, exist_ok=True)

STAGES = ["W", "N1", "N2", "N3", "R"]
STAGE_COLORS = {
    "W": "#257de0", "N1": "#f47230", "N2": "#00b894",
    "N3": "#f2a600", "R": "#ee7fac",
}
MODEL_COLORS = {
    "CNN baseline": "#257de0", "Bayesian CNN": "#f47230",
    "Transformer": "#00b894", "Transformer (MC dropout)": "#ee7fac",
}
N_CLASSES = len(STAGES)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})


# %% 1. Load the true labels and the predictions
y_test = np.load(os.path.join(DATA_DIR, "model_data", "test.npz"))["y"]
N = len(y_test)


def load_pred(name):
    path = os.path.join(PRED_DIR, name)
    if not os.path.exists(path):
        print(f"Missing: {name} -> skipped")
        return None
    return np.load(path)


# name -> (file with the softmax or the MC samples, is it a sample array (T, N, K)?)
SOURCES = {
    "CNN baseline": ("cnn_baseline.npy", False),
    "Bayesian CNN": ("cnn_bayesian_samples.npy", True),
    "Transformer": ("transformer.npy", False),
    "Transformer (MC dropout)": ("transformer_mc_samples.npy", True),
}

probs, samples = {}, {}
for name, (file, is_samples) in SOURCES.items():
    arr = load_pred(file)
    if arr is None:
        continue
    p = arr.mean(axis=0) if is_samples else arr        # predictive mean of the samples
    # all models must refer to the same test epochs in the same order
    assert p.shape == (N, N_CLASSES), f"{name}: shape {p.shape}, expected {(N, N_CLASSES)}"
    probs[name] = p
    if is_samples:
        samples[name] = arr
print("Models:", list(probs))


# %% 2. Metrics
def entropy(p):
    return -np.sum(p * np.log2(p + 1e-14), axis=-1)


# total uncertainty = entropy of the (mean) prediction
unc = {name: entropy(p) for name, p in probs.items()}
# epistemic part (mutual information) only exists for models with several samples
epistemic = {name: entropy(probs[name]) - entropy(s).mean(axis=0)
             for name, s in samples.items()}

rows = {}
for name, p in probs.items():
    pred = p.argmax(axis=1)
    correct = pred == y_test
    rows[name] = {
        "accuracy": np.mean(correct),
        "macro F1": f1_score(y_test, pred, average="macro"),
        "Cohen kappa": cohen_kappa_score(y_test, pred),
        "NLL": np.mean(-np.log(np.clip(p[np.arange(N), y_test], 1e-14, 1))),
        "ECE": None,                                   # filled below
        "entropy correct": unc[name][correct].mean(),
        "entropy wrong": unc[name][~correct].mean(),
    }


def expected_calibration_error(p, y, n_bins=10):
    # confidence = max probability; compare it with the accuracy in each bin
    conf, correct = p.max(axis=1), p.argmax(axis=1) == y
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return ece


for name, p in probs.items():
    rows[name]["ECE"] = expected_calibration_error(p, y_test)

results = pd.DataFrame(rows).round(3)
print(results)
results.to_csv(os.path.join(RESULT_DIR, "results_test.csv"))

# F1 per sleep stage (N1 is the hardest class)
f1_stage = pd.DataFrame({name: f1_score(y_test, p.argmax(axis=1), average=None,
                                        labels=range(N_CLASSES))
                         for name, p in probs.items()}, index=STAGES).round(3)
print("\nF1 per stage:")
print(f1_stage)
f1_stage.to_csv(os.path.join(RESULT_DIR, "f1_per_stage.csv"))


# %% 3. Confusion matrices (rows: true stage, normalised per row)
plt.figure(figsize=(4.5 * len(probs), 4.5))
for i, (name, p) in enumerate(probs.items()):
    cm = confusion_matrix(y_test, p.argmax(axis=1), labels=range(N_CLASSES), normalize="true")
    plt.subplot(1, len(probs), i + 1)
    plt.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for a in range(N_CLASSES):
        for b in range(N_CLASSES):
            plt.text(b, a, f"{cm[a, b]:.2f}", ha="center", va="center",
                     color="white" if cm[a, b] > 0.5 else "black")
    plt.xticks(range(N_CLASSES), STAGES)
    plt.yticks(range(N_CLASSES), STAGES)
    plt.xlabel("predicted")
    plt.ylabel("true")
    plt.title(name)
    plt.grid(False)
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "confusion_matrices.png"), dpi=150)
plt.show()


# %% 4. Metrics side by side
metrics = ["accuracy", "macro F1", "Cohen kappa"]
x = np.arange(len(metrics))
width = 0.8 / len(probs)
plt.figure(figsize=(8, 4.5))
for i, name in enumerate(probs):
    plt.bar(x + i * width, results.loc[metrics, name], width,
            color=MODEL_COLORS[name], label=name)
plt.xticks(x + width * (len(probs) - 1) / 2, metrics)
plt.ylim(0, 1)
plt.title("Test performance")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "metrics.png"), dpi=150)
plt.show()


# %% 5. Uncertainty
# a) Total uncertainty (entropy) for correct vs. wrong predictions
plt.figure(figsize=(14, 4.5))
plt.subplot(1, 3, 1)
for i, name in enumerate(probs):
    correct = probs[name].argmax(axis=1) == y_test
    plt.bar(i - 0.2, unc[name][correct].mean(), 0.4, color=MODEL_COLORS[name])
    plt.bar(i + 0.2, unc[name][~correct].mean(), 0.4, color=MODEL_COLORS[name], alpha=0.5)
plt.xticks(range(len(probs)), [n.replace(" (", "\n(") for n in probs], fontsize=8)
plt.ylabel("mean entropy [bit]")
plt.title("Entropy: correct (dark) vs. wrong (light)")

# b) Epistemic uncertainty per true stage (only models with MC samples)
plt.subplot(1, 3, 2)
width = 0.8 / max(len(epistemic), 1)
for i, (name, u) in enumerate(epistemic.items()):
    plt.bar(np.arange(N_CLASSES) + i * width, [u[y_test == k].mean() for k in range(N_CLASSES)],
            width, color=MODEL_COLORS[name], label=name)
plt.xticks(np.arange(N_CLASSES) + width * (len(epistemic) - 1) / 2, STAGES)
plt.ylabel("mean mutual information [bit]")
plt.title("Epistemic uncertainty per true stage")
plt.legend(fontsize=8)

# c) Accuracy when the most uncertain epochs are rejected
fractions = np.linspace(0, 0.5, 11)


def accuracy_rejection(p, u, y):
    correct = (p.argmax(axis=1) == y)[np.argsort(u)]      # most certain first
    return [correct[:int(round((1 - f) * len(y)))].mean() for f in fractions]


plt.subplot(1, 3, 3)
for name, u in unc.items():
    plt.plot(100 * fractions, 100 * np.array(accuracy_rejection(probs[name], u, y_test)),
             marker="o", color=MODEL_COLORS[name], label=name)
for name, u in epistemic.items():
    plt.plot(100 * fractions, 100 * np.array(accuracy_rejection(probs[name], u, y_test)),
             marker="o", linestyle="--", color=MODEL_COLORS[name], label=f"{name} (epistemic)")
plt.xlabel("rejected most uncertain epochs [%]")
plt.ylabel("accuracy on remaining epochs [%]")
plt.title("Accuracy vs. rejection")
plt.legend(fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "uncertainty.png"), dpi=150)
plt.show()


# %% 6. Calibration (reliability diagram): does a confidence of 80 % mean 80 % correct?
plt.figure(figsize=(5.5, 5))
plt.plot([0, 1], [0, 1], color="#999999", linestyle="--", label="perfect")
edges = np.linspace(0, 1, 11)
for name, p in probs.items():
    conf, correct = p.max(axis=1), p.argmax(axis=1) == y_test
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 20:                                 # skip nearly empty bins
            xs.append(conf[m].mean())
            ys.append(correct[m].mean())
    plt.plot(xs, ys, marker="o", color=MODEL_COLORS[name], label=name)
plt.xlabel("confidence")
plt.ylabel("accuracy")
plt.title("Reliability diagram")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "calibration.png"), dpi=150)
plt.show()

print("Results saved to", RESULT_DIR)