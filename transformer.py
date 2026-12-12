"""
ADL Semester Project - ANPHY-Sleep
Transformer (encoder only) for sleep staging, standalone script.

Reads the shared subject split saved by the main script (Part 4):
    data/model_data/{train,val,test}.npz
and saves its test predictions to data/predictions/ for the comparison.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import tf_keras
from tf_keras import layers
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, cohen_kappa_score, confusion_matrix

tf_keras.utils.set_random_seed(22)            # same seed as the CNNs

# Paths and settings
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DATA_DIR = os.path.join(DATA_DIR, "model_data")
MODEL_DIR = os.path.join(DATA_DIR, "models")
PRED_DIR = os.path.join(DATA_DIR, "predictions")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)

STAGES = ["W", "N1", "N2", "N3", "R"]
STAGE_COLORS = {
    "W": "#257de0", "N1": "#f47230", "N2": "#00b894",
    "N3": "#f2a600", "R": "#ee7fac",
}
N_CLASSES = len(STAGES)
MAX_EPOCHS, PATIENCE = 100, 10
T_MC = 50                                     # forward passes for MC dropout (same as the Bayesian CNN)


# %% 1. Load the shared split
def load_part(part):
    d = np.load(os.path.join(MODEL_DATA_DIR, f"{part}.npz"))
    return d["X"], d["y"]                     # X: (N, 60, 29, 8), y: (N,) with 0=W ... 4=R


X_train, y_train = load_part("train")
X_val, y_val = load_part("val")
X_test, y_test = load_part("test")


def to_tokens(X):
    # (N, freqs, times, channels) -> (N, times, freqs * channels)
    # every time step (1 s) of the spectrogram becomes one "word" (token)
    N, F, T, C = X.shape
    return X.transpose(0, 2, 1, 3).reshape(N, T, F * C)


X_train, X_val, X_test = to_tokens(X_train), to_tokens(X_val), to_tokens(X_test)
N_TOKENS, TOKEN_DIM = X_train.shape[1:]       # (29, 480)
print("Token shape:", X_train.shape, X_val.shape, X_test.shape)

Y_train = tf_keras.utils.to_categorical(y_train, N_CLASSES)
Y_val = tf_keras.utils.to_categorical(y_val, N_CLASSES)

# N1 is rare -> weight the classes inversely to their frequency (as for the CNNs)
class_weight = dict(enumerate(compute_class_weight(
    "balanced", classes=np.arange(N_CLASSES), y=y_train)))
print("Class weights:", {STAGES[k]: round(v, 2) for k, v in class_weight.items()})


# %% 2. Model
TR_HPARAMS = {
    "d_model": 64,        # size of every token vector inside the Transformer
    "num_heads": 4,       # attention heads (d_model must be divisible by num_heads)
    "num_layers": 2,      # number of stacked encoder blocks
    "d_ff": 128,          # hidden size of the feed-forward network
    "dropout": 0.1,
    "lr": 1e-3,
    "batch_size": 128,
}


class PositionalEmbedding(layers.Layer):
    # adds a learnable position signal to every token (1st, 2nd, ... second of the epoch)
    def __init__(self, n_tokens, d_model, **kwargs):
        super().__init__(**kwargs)
        self.n_tokens = n_tokens
        self.pos = layers.Embedding(n_tokens, d_model)

    def call(self, x):
        return x + self.pos(tf.range(self.n_tokens))


def encoder_block(x, d_model, num_heads, d_ff, dropout):
    # same structure as EncoderLayer: attention -> add & norm -> feed-forward -> add & norm
    attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads)(x, x)
    x = layers.LayerNormalization()(x + layers.Dropout(dropout)(attn))
    ff = layers.Dense(d_ff, activation="relu")(x)    # every token is processed alone
    ff = layers.Dense(d_model)(ff)
    return layers.LayerNormalization()(x + layers.Dropout(dropout)(ff))


def build_transformer(hp=TR_HPARAMS):
    inp = layers.Input(shape=(N_TOKENS, TOKEN_DIM))
    x = layers.Dense(hp["d_model"])(inp)             # replaces the word embedding
    x = PositionalEmbedding(N_TOKENS, hp["d_model"])(x)
    x = layers.Dropout(hp["dropout"])(x)
    for _ in range(hp["num_layers"]):
        x = encoder_block(x, hp["d_model"], hp["num_heads"], hp["d_ff"], hp["dropout"])
    x = layers.GlobalAveragePooling1D()(x)           # one vector per 30 s epoch
    out = layers.Dense(N_CLASSES, activation="softmax")(x)
    model = tf_keras.Model(inp, out)
    model.compile(loss="categorical_crossentropy",
                  optimizer=tf_keras.optimizers.Adam(learning_rate=hp["lr"]),
                  metrics=["accuracy"])
    return model


build_transformer().summary()


def tr_tag(hp):
    return (f"transformer_d{hp['d_model']}_h{hp['num_heads']}_L{hp['num_layers']}"
            f"_ff{hp['d_ff']}_do{hp['dropout']:g}_lr{hp['lr']:g}_bs{hp['batch_size']}")


def train_or_load_tr(hp):
    # Early stopping on the validation loss; weights and history are cached per
    # configuration -> rerunning the script does not train the same model twice.
    name = tr_tag(hp)
    w_path = os.path.join(MODEL_DIR, f"{name}.weights.h5")
    h_path = os.path.join(MODEL_DIR, f"{name}.history.json")
    tf_keras.utils.set_random_seed(22)
    model = build_transformer(hp)
    if os.path.exists(w_path):
        model.load_weights(w_path)
        with open(h_path) as fh:
            return model, json.load(fh)
    print(f"Training {name} ...")
    h = model.fit(
        X_train, Y_train, validation_data=(X_val, Y_val),
        epochs=MAX_EPOCHS, batch_size=hp["batch_size"], class_weight=class_weight,
        verbose=2,
        callbacks=[tf_keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PATIENCE, restore_best_weights=True)],
    )
    history = {key: [float(v) for v in vals] for key, vals in h.history.items()}
    model.save_weights(w_path)
    with open(h_path, "w") as fh:
        json.dump(history, fh)
    return model, history


# %% 3. Hyperparameter search (selection on the VALIDATION subjects only)
# One factor at a time, same idea as for the CNNs. Criterion: macro F1 on validation.
# The test set is NOT used here.
RUN_TR_SEARCH = True                      # False -> use TR_HPARAMS directly
TR_SEARCH_SPACE = {
    "lr": [1e-3, 3e-4],
    "d_model": [64, 128],
    "num_layers": [2, 4],
    "dropout": [0.1, 0.3],
}
best_tr_hp = dict(TR_HPARAMS)
if RUN_TR_SEARCH:
    configs = [dict(TR_HPARAMS)]
    for key, values in TR_SEARCH_SPACE.items():
        for value in values:
            if value != TR_HPARAMS[key]:
                configs.append({**TR_HPARAMS, key: value})
    rows = []
    for hp in configs:
        m, hist = train_or_load_tr(hp)
        pred = m.predict(X_val, batch_size=512, verbose=0).argmax(axis=1)
        rows.append({"tag": tr_tag(hp), "epochs": len(hist["loss"]),
                     "val_acc": np.mean(pred == y_val),
                     "val_macro_f1": f1_score(y_val, pred, average="macro"),
                     "val_kappa": cohen_kappa_score(y_val, pred)})
    search = pd.DataFrame(rows)
    search.to_csv(os.path.join(MODEL_DIR, "hparam_search_transformer.csv"), index=False)
    print(search.round(3).to_string(index=False))
    best_tr_hp = configs[int(search["val_macro_f1"].idxmax())]
print("Selected transformer:", tr_tag(best_tr_hp))

model_tr, hist_tr = train_or_load_tr(best_tr_hp)

plt.figure(figsize=(6, 4))
plt.plot(hist_tr["loss"], label="train")
plt.plot(hist_tr["val_loss"], label="validation")
plt.title("Transformer: loss")
plt.xlabel("epoch")
plt.legend()
plt.tight_layout()
plt.show()


# %% 4. Evaluation on the test subjects (only once, with the selected model)
def entropy(p):
    return -np.sum(p * np.log2(p + 1e-14), axis=-1)


def mc_predict(model, X, n_samples, batch_size=512):
    # MC dropout: dropout stays ON at prediction time (training=True), every pass
    # drops different units -> n_samples different predictions (T, N, K).
    # The Transformer has no BatchNorm, so training=True only affects dropout.
    return np.stack([
        np.concatenate([model(X[i:i + batch_size], training=True).numpy()
                        for i in range(0, len(X), batch_size)])
        for _ in range(n_samples)
    ])


p_tr = model_tr.predict(X_test, batch_size=512, verbose=0)         # plain softmax
p_tr_samples = mc_predict(model_tr, X_test, T_MC)                  # (T, N, K)
p_tr_mc = p_tr_samples.mean(axis=0)
# Epistemic part: mutual information = H[mean p] - mean H[p]
epistemic_tr = entropy(p_tr_mc) - entropy(p_tr_samples).mean(axis=0)

probs = {"Transformer": p_tr, "Transformer (MC dropout)": p_tr_mc}
rows = {}
for name, p in probs.items():
    pred = p.argmax(axis=1)
    correct = pred == y_test
    rows[name] = {
        "accuracy": np.mean(correct),
        "macro F1": f1_score(y_test, pred, average="macro"),
        "Cohen kappa": cohen_kappa_score(y_test, pred),
        "NLL": np.mean(-np.log(np.clip(p[np.arange(len(y_test)), y_test], 1e-14, 1))),
        "entropy correct": entropy(p)[correct].mean(),
        "entropy wrong": entropy(p)[~correct].mean(),
    }
print(pd.DataFrame(rows).round(3))

# Confusion matrices (rows: true stage, normalised per row)
plt.figure(figsize=(11, 4.5))
for i, (name, p) in enumerate(probs.items()):
    cm = confusion_matrix(y_test, p.argmax(axis=1), labels=range(N_CLASSES), normalize="true")
    plt.subplot(1, 2, i + 1)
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
plt.show()

# Epistemic uncertainty per true sleep stage
plt.figure(figsize=(5, 4.5))
bp = plt.boxplot([epistemic_tr[y_test == k] for k in range(N_CLASSES)], tick_labels=STAGES,
                 showfliers=False, patch_artist=True)
for patch, s in zip(bp["boxes"], STAGES):
    patch.set_facecolor(STAGE_COLORS[s])
    patch.set_alpha(0.7)
plt.title("Transformer MC dropout (epistemic)")
plt.ylabel("mutual information [bit]")
plt.tight_layout()
plt.show()

# Save the test predictions for the joint comparison (compare.py)
np.save(os.path.join(PRED_DIR, "transformer.npy"), p_tr)                  # (N, 5)
np.save(os.path.join(PRED_DIR, "transformer_mc_samples.npy"), p_tr_samples)  # (T, N, 5)
print("Predictions saved to", PRED_DIR)