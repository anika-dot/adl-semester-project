
"""
ADL Semester Project - ANPHY-Sleep

Dataset: ANPHY-Sleep, Open Sleep Database from Healthy Adults using
High-Density Scalp EEG (Wei et al.). 29 healthy subjects, overnight
PSG + 83-channel HD-EEG at 1000 Hz, sleep stages scored in 30 s epochs.

@author: Schmid, Heim
"""

import io
import json
import os
import glob
import zipfile
import h5py
import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch, spectrogram
from tqdm import tqdm
import tensorflow as tf 
import tf_keras 
import tensorflow_probability as tfp 
from sklearn.utils.class_weight import compute_class_weight 
from sklearn.metrics import f1_score, cohen_kappa_score, confusion_matrix 

mne.set_log_level("error")

# Paths and settings
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARCHIVE_DIR = os.path.join(BASE_DIR, "r26fh-osfstorage-archive")
DATA_DIR = os.path.join(BASE_DIR, "data")          # extracted EDF files
FEATURE_DIR = os.path.join(DATA_DIR, "features")   # cached PSD features

# Subjects whose raw signals are extracted and analysed in Part 2
# (each EDF is ~5.5 GB, so only a subset is used here). Chosen subjects have
# an artifact matrix that is aligned with their hypnogram (see 1.7).
SUBJECTS_SIGNAL = ["EPCTL05", "EPCTL20", "EPCTL22"]

EPOCH_LEN = 30                       # seconds per scored epoch
STAGES = ["W", "N1", "N2", "N3", "R"]
STAGE_COLORS = {
    "W": "#257de0", "N1": "#f47230", "N2": "#00b894",
    "N3": "#f2a600", "R": "#ee7fac",
}
HYPNO_LEVEL = {"W": 4, "R": 3, "N1": 2, "N2": 1, "N3": 0}
SEX_COLORS = {"F": "#257de0", "M": "#f47230"}

BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 12),
    "sigma": (12, 15),
    "beta": (15, 30),
}
FMIN, FMAX = 0.5, 45.0
EXAMPLE_CHANNELS = ["C3", "O1", "EOG1", "ChEMG1"]

np.random.seed(22)
plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


# Helper functions
def subject_id(path):
    # 'EPCTL01-2025.zip' -> 'EPCTL01', 'EPCTl03_artndxn.mat' -> 'EPCTL03'
    return os.path.basename(path).upper()[:7]


def read_hypnogram(raw_bytes):
    # Annotation file: one line per epoch "stage<TAB>onset<TAB>duration".
    # Line endings differ between subjects (\r\n or only \r).
    text = raw_bytes.decode("latin-1").replace("\r\n", "\n").replace("\r", "\n")
    rows = [line.split("\t") for line in text.strip().split("\n") if line.strip()]
    hyp = pd.DataFrame(rows, columns=["stage", "onset", "duration"])
    hyp["stage"] = hyp["stage"].str.strip()
    hyp["onset"] = hyp["onset"].astype(float)
    hyp["duration"] = hyp["duration"].astype(float)
    hyp["epoch"] = np.arange(len(hyp))
    return hyp


def read_edf_header_from_zip(zip_path):
    # Read only the EDF header bytes (no extraction of the 5 GB file)
    with zipfile.ZipFile(zip_path) as z:
        edf_name = [n for n in z.namelist() if n.lower().endswith(".edf")][0]
        with z.open(edf_name) as f:
            header = f.read(256).decode("latin-1")
            n_signals = int(header[252:256])
            sig_header = f.read(n_signals * 256).decode("latin-1")
    n_records = int(header[236:244])
    record_dur = float(header[244:252])

    def field(offset, width, i):
        start = n_signals * offset + i * width
        return sig_header[start:start + width].strip()

    labels = [field(0, 16, i) for i in range(n_signals)]
    units = [field(96, 8, i) for i in range(n_signals)]
    n_samples = [int(field(216, 8, i)) for i in range(n_signals)]
    return {
        "edf_file": edf_name,
        "start_date": header[168:176],
        "n_signals": n_signals - 1,  # without 'EDF Annotations'
        "duration_h": n_records * record_dur / 3600,
        "fs": n_samples[0] / record_dur,
        "labels": [l for l in labels if l != "EDF Annotations"],
        "channel_units": [u for l, u in zip(labels, units) if l != "EDF Annotations"],
        "units": sorted(set(u for l, u in zip(labels, units) if l != "EDF Annotations")),
    }


def normalize_channel(name, pos_case):
    # 'Fp1-Ref' -> 'Fp1', 'F4-' -> 'F4', 'FZ' -> 'Fz' (spelling of the position file)
    # ('RLEG-' / 'LLEG-' stay unchanged, they are not EEG electrodes)
    name = name.replace("-Ref", "").strip()
    if name.endswith("-") and name[:-1].upper() in pos_case:
        name = name[:-1]
    return pos_case.get(name.upper(), name)


def plot_hypnogram(ax, hyp, title):
    sleep = hyp[hyp["stage"].isin(STAGES)]
    t = sleep["onset"].to_numpy() / 3600
    y = sleep["stage"].map(HYPNO_LEVEL).to_numpy()
    ax.step(t, y, where="post", color="#666666", linewidth=1)
    rem = np.where(sleep["stage"].to_numpy() == "R", y, np.nan)
    ax.step(t, rem, where="post", color=STAGE_COLORS["R"], linewidth=3)
    ax.set_yticks(list(HYPNO_LEVEL.values()), list(HYPNO_LEVEL.keys()))
    ax.set_ylim(-0.5, 4.5)
    ax.set_title(title)
    ax.grid(False)


# =============================================================================
# PART 1: DATA EXPLORATION
# =============================================================================

# %% 1.1 Files in the archive
files = sorted(glob.glob(os.path.join(ARCHIVE_DIR, "*")))
file_overview = pd.DataFrame({
    "file": [os.path.basename(f) for f in files],
    "size_GB": [os.path.getsize(f) / 1e9 for f in files],
})
print(file_overview.to_string(index=False))
print(f"Total size: {file_overview['size_GB'].sum():.1f} GB")

subject_zips = {
    subject_id(f): f
    for f in sorted(glob.glob(os.path.join(ARCHIVE_DIR, "EPCTL*.zip")))
}
subjects = sorted(subject_zips.keys())
print(f"Number of subjects: {len(subjects)}")

# %% 1.2 Subject information (demographics + sleep parameters)
info = pd.read_csv(os.path.join(ARCHIVE_DIR, "Details information for healthy subjects.csv"))
info.columns = [c.strip() for c in info.columns]
info = info.rename(columns={
    "Subjects ID": "subject", "Sex": "sex", "Age": "age", "TRT": "TRT",
    "TST (min)": "TST", "SE (% TRT)": "SE", "SOL (min)": "SOL",
    "REML (min)": "REML", "WASO(min)": "WASO", "N1 (min)": "N1",
    "N2 (min)": "N2", "N3(min)": "N3", "R(min)": "R",
})
print(info.head())
print(info.dtypes)
print(info.describe().T)
print("Missing values per column:")
print(info.isnull().sum())

# TRT: total recording time, TST: total sleep time, SE: sleep efficiency,
# SOL: sleep onset latency, REML: REM latency, WASO: wake after sleep onset
param_cols = ["TRT", "TST", "SOL", "REML", "WASO", "N1", "N2", "N3", "R"]

# %% 1.3 Demographics
sex_counts = info["sex"].value_counts().sort_index()
print(sex_counts)
print(info.groupby("sex")["age"].describe())

plt.figure(figsize=(14, 4))
plt.subplot(1, 3, 1)
plt.bar(sex_counts.index, sex_counts.values, width=0.5,
        color=[SEX_COLORS[s] for s in sex_counts.index])
plt.title("Number of subjects by sex")
plt.ylabel("count")

plt.subplot(1, 3, 2)
bins = np.arange(18, 48, 3)
for s in ["F", "M"]:
    plt.hist(info.loc[info["sex"] == s, "age"], bins=bins, alpha=0.6,
             color=SEX_COLORS[s], label=s, edgecolor="white")
plt.title("Age distribution by sex")
plt.xlabel("age [years]")
plt.legend()

plt.subplot(1, 3, 3)
plt.boxplot([info.loc[info["sex"] == s, "age"] for s in ["F", "M"]],
            tick_labels=["F", "M"])
plt.title("Age by sex")
plt.ylabel("age [years]")
plt.tight_layout()
plt.show()

# %% 1.4 Sleep macrostructure (group level)
# Correlation between demographic and sleep parameters
num_cols = ["age", "SE"] + param_cols
corr = info[num_cols].corr()
plt.figure(figsize=(9, 8))
plt.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
plt.colorbar(label="Pearson r")
plt.xticks(range(len(num_cols)), num_cols, rotation=45)
plt.yticks(range(len(num_cols)), num_cols)
for i in range(len(num_cols)):
    for j in range(len(num_cols)):
        plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
plt.title("Correlation of subject parameters")
plt.grid(False)
plt.tight_layout()
plt.show()

# %% 1.5 Hypnograms (sleep stage annotations, read directly from the zips)
hypnos = {}
for subj in tqdm(subjects, desc="Reading hypnograms"):
    with zipfile.ZipFile(subject_zips[subj]) as z:
        txt_name = [n for n in z.namelist() if n.lower().endswith(".txt")][0]
        hypnos[subj] = read_hypnogram(z.read(txt_name))

hyp_all = pd.concat([h.assign(subject=s) for s, h in hypnos.items()], ignore_index=True)
print(hyp_all.head())
print("All labels:", hyp_all["stage"].unique())
print("Epoch durations:", hyp_all["duration"].unique())

# 'L' = lights on (before/after the night), 'N/A' = not scored -> no sleep stage
stage_counts = pd.crosstab(hyp_all["subject"], hyp_all["stage"])
stage_counts = stage_counts[[c for c in ["L", "N/A"] + STAGES if c in stage_counts.columns]]
print(stage_counts)

hyp_sleep = hyp_all[hyp_all["stage"].isin(STAGES)]
class_counts = hyp_sleep["stage"].value_counts().reindex(STAGES)
print("Scored epochs per stage (all subjects):")
print(pd.DataFrame({"epochs": class_counts,
                    "share_%": 100 * class_counts / class_counts.sum()}).round(1))

# Consistency check: stage durations from the hypnogram vs. the subject table
hyp_minutes = (stage_counts[STAGES] * EPOCH_LEN / 60).reset_index()
check = info[["subject", "TST", "N1", "N2", "N3", "R"]].merge(
    hyp_minutes, on="subject", suffixes=("_table", "_hypno"))
check["TST_hypno"] = check[["N1_hypno", "N2_hypno", "N3_hypno", "R_hypno"]].sum(axis=1)
check["TST_diff"] = check["TST_hypno"] - check["TST"]
print(check[["subject", "TST", "TST_hypno", "TST_diff"]].to_string(index=False))

plt.figure(figsize=(7, 5))
plt.bar(STAGES, class_counts.values, width=0.6,
        color=[STAGE_COLORS[s] for s in STAGES])
for i, v in enumerate(class_counts.values):
    plt.text(i, v, f"{100 * v / class_counts.sum():.1f} %", ha="center", va="bottom")
plt.title("Class distribution: 30 s epochs per stage (all subjects)")
plt.ylabel("number of epochs")
plt.tight_layout()
plt.show()

# Stage proportions per subject
stage_share = stage_counts[STAGES].div(stage_counts[STAGES].sum(axis=1), axis=0)
plt.figure(figsize=(14, 5))
bottom = np.zeros(len(stage_share))
for s in STAGES:
    plt.bar(stage_share.index, stage_share[s], bottom=bottom, color=STAGE_COLORS[s],
            label=s, edgecolor="white", linewidth=1)
    bottom += stage_share[s].to_numpy()
plt.xticks(rotation=90)
plt.ylabel("share of scored epochs")
plt.title("Sleep stage composition per subject")
plt.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
plt.grid(False)
plt.tight_layout()
plt.show()

# Example hypnograms
example_subjects = ["EPCTL04", "EPCTL16", "EPCTL18", "EPCTL25"]
plt.figure(figsize=(14, 8))
for i, subj in enumerate(example_subjects):
    ax = plt.subplot(len(example_subjects), 1, i + 1)
    se = info.loc[info["subject"] == subj, "SE"].iloc[0]
    plot_hypnogram(ax, hypnos[subj], f"{subj} (SE = {se} %)")
plt.xlabel("time since recording start [h]")
plt.tight_layout()
plt.show()

# Distribution of the stages over the course of the night
# (time relative to lights off = first non-'L' epoch)
rows = []
for subj, h in hypnos.items():
    lights_off = h.loc[h["stage"] != "L", "onset"].min()
    s = h[h["stage"].isin(STAGES)].assign(subject=subj)
    s["hour"] = ((s["onset"] - lights_off) // 3600).astype(int)
    rows.append(s)
night = pd.concat(rows)
night_share = pd.crosstab(night["hour"], night["stage"], normalize="index")[STAGES]
night_n = night.groupby("hour")["subject"].nunique()
night_share = night_share.loc[night_n[night_n >= 5].index]   # hours with >= 5 subjects

plt.figure(figsize=(10, 5))
plt.stackplot(night_share.index + 0.5, night_share.T.to_numpy(),
              colors=[STAGE_COLORS[s] for s in STAGES], labels=STAGES,
              edgecolor="white", linewidth=1)
plt.xlabel("hour after lights off")
plt.ylabel("share of epochs")
plt.title("Sleep stage distribution across the night (all subjects)")
plt.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
plt.xlim(night_share.index.min() + 0.5, night_share.index.max() + 0.5)
plt.grid(False)
plt.tight_layout()
plt.show()

# %% 1.6 EDF headers of all recordings (read from the zips without extraction)

headers = {}
for subj in tqdm(subjects, desc="Reading EDF headers"):
    headers[subj] = read_edf_header_from_zip(subject_zips[subj])

edf_overview = pd.DataFrame({
    subj: {
        "edf_file": h["edf_file"],
        "n_channels": h["n_signals"],
        "fs_Hz": h["fs"],
        "duration_h": round(h["duration_h"], 2),
        "hypno_h": round(len(hypnos[subj]) * EPOCH_LEN / 3600, 2),
        "units": h["units"],
    }
    for subj, h in headers.items()
}).T
print(edf_overview.to_string())

# Electrode positions (co-registered average over all subjects)
pos = pd.read_csv(os.path.join(ARCHIVE_DIR, "Co-registered average positions.pos"),
                  sep=r"\s+", skiprows=1, header=None,
                  names=["idx", "channel", "x", "y", "z"])
pos_names = pos["channel"].tolist()
pos_case = {c.upper(): c for c in pos_names}
print(f"Electrodes in position file: {len(pos)}")

# Channel naming differs between recordings (e.g. 'Fp1-Ref', 'FZ' vs 'Fz')
channel_sets = {s: [normalize_channel(c, pos_case) for c in h["labels"]] for s, h in headers.items()}
all_channels = sorted(set().union(*channel_sets.values()))
common_channels = sorted(set.intersection(*[set(c) for c in channel_sets.values()]))
print(f"Channels in all recordings: {len(common_channels)} / {len(all_channels)}")
for c in sorted(set(all_channels) - set(common_channels)):
    print(f"  '{c}' only in:", [s for s, chs in channel_sets.items() if c in chs])
print("Raw label variants:", sorted({h['labels'][0] for h in headers.values()}))
non_eeg = [c for c in channel_sets[subjects[0]] if c not in pos_names]
print("Non-EEG (PSG) channels:", non_eeg)


# %% 1.7 Artifact matrices (1 = clean epoch, 0 = artifact; per epoch x EEG channel)
# visnum codes the sleep stage: 1=W, 0=R, -1=N1, -2=N2, -3=N3, -4=L
VISNUM_STAGE = {1: "W", 0: "R", -1: "N1", -2: "N2", -3: "N3", -4: "L"}
artifacts = {}
with zipfile.ZipFile(os.path.join(ARCHIVE_DIR, "Artifact matrix.zip")) as z:
    for name in [n for n in z.namelist() if n.endswith(".mat")]:
        with h5py.File(io.BytesIO(z.read(name)), "r") as f:
            artifacts[subject_id(name)] = {
                "clean": f["artndxn"][()].astype(bool),          # (epochs, 83)
                "visnum": f["visnum"][()].ravel().astype(int),   # (epochs,)
            }

# Assumption: the 83 columns follow the channel order of the position file.
# Align artifact rows with hypnogram epochs (some matrices have one row less)
art_rows = []
for subj in subjects:
    clean = artifacts[subj]["clean"]
    hyp = hypnos[subj]
    visnum = artifacts[subj]["visnum"]
    n = min(len(clean), len(hyp), len(visnum))
    visnum_stage = pd.Series(visnum[:n]).map(VISNUM_STAGE)
    agreement = np.mean(visnum_stage.to_numpy() == hyp["stage"].to_numpy()[:n])
    art_rows.append({
        "subject": subj,
        "epochs_art": len(clean),
        "epochs_visnum": len(visnum),
        "epochs_hypno": len(hyp),
        "stage_agreement": round(agreement, 3),
        "clean_%": round(100 * clean.mean(), 1),
    })
art_overview = pd.DataFrame(art_rows)
print(art_overview.to_string(index=False))
# A low agreement means the artifact matrix is based on a different scoring /
# epoch alignment -> use its artifact information with care for these subjects
art_misaligned = art_overview.loc[art_overview["stage_agreement"] < 0.95, "subject"].tolist()
print("Subjects with stage agreement < 95 %:", art_misaligned)

# Clean share per stage (EEG channels averaged)
clean_stage = []
for subj in subjects:
    clean = artifacts[subj]["clean"]
    n = min(len(clean), len(hypnos[subj]))
    stage = hypnos[subj]["stage"].to_numpy()[:n]
    for s in STAGES:
        if np.any(stage == s):
            clean_stage.append({"subject": subj, "stage": s,
                                "clean": clean[:n][stage == s].mean()})
clean_stage = pd.DataFrame(clean_stage)

# Clean share per channel (over all subjects and epochs)
clean_channel = np.mean(np.vstack([artifacts[s]["clean"] for s in subjects]), axis=0)

plt.figure(figsize=(16, 5))
plt.subplot(1, 3, 1)
plt.bar(art_overview["subject"], art_overview["clean_%"], color="#257de0")
plt.xticks(rotation=90)
plt.ylim(80, 100)
plt.title("Clean epochs per subject")
plt.ylabel("clean channel-epochs [%]")
plt.tight_layout()
plt.show()


# =============================================================================
# PART 2: DATA ANALYSIS (signal level, subset of subjects)
# =============================================================================

# %% 2.1 Extract the EDF files of the selected subjects
os.makedirs(FEATURE_DIR, exist_ok=True)
edf_paths = {}
for subj in SUBJECTS_SIGNAL:
    with zipfile.ZipFile(subject_zips[subj]) as z:
        edf_name = [n for n in z.namelist() if n.lower().endswith(".edf")][0]
        target = os.path.join(DATA_DIR, edf_name)
        if not os.path.exists(target):
            print(f"Extracting {edf_name} (~{z.getinfo(edf_name).file_size / 1e9:.1f} GB) ...")
            z.extract(edf_name, DATA_DIR)
        edf_paths[subj] = target
print(edf_paths)

# %% 2.2 Load the recordings (lazy, without loading all data into memory)
channel_types = {}
for c in non_eeg:
    if "EOG" in c:
        channel_types[c] = "eog"
    elif "ECG" in c:
        channel_types[c] = "ecg"
    else:
        channel_types[c] = "emg"   # chin EMG and leg EMG

# EEG/ECG channels are stored in 'uV' -> MNE converts them to V. EOG/EMG
# channels have the unit '?' (but the same uV range) -> MNE keeps the raw values.
# 'to_uv' holds the per-channel factor to get all channels in uV.
raws, to_uv = {}, {}
for subj, path in edf_paths.items():
    raw = mne.io.read_raw_edf(path, preload=False)
    raw.rename_channels(lambda c: normalize_channel(c, pos_case))
    raw.set_channel_types({c: t for c, t in channel_types.items() if c in raw.ch_names})
    raws[subj] = raw
    to_uv[subj] = np.array([1e6 if u == "uV" else 1.0 for u in headers[subj]["channel_units"]])
    print(subj, raw)
print(pd.Series(dict(zip(raws[SUBJECTS_SIGNAL[0]].ch_names,
                         headers[SUBJECTS_SIGNAL[0]]["channel_units"]))).value_counts())

raw = raws[SUBJECTS_SIGNAL[0]]
print(raw.info)
print(pd.Series(raw.get_channel_types()).value_counts())
fs = raw.info["sfreq"]
n_epoch_samples = int(EPOCH_LEN * fs)

# %% 2.3 Example epoch of every sleep stage
subj = SUBJECTS_SIGNAL[0]
hyp = hypnos[subj]
c3_idx = pos_names.index("C3")
clean_c3 = artifacts[subj]["clean"][:, c3_idx]

plt.figure(figsize=(16, 12))
for i, s in enumerate(STAGES):
    candidates = hyp.index[(hyp["stage"] == s) & (hyp["epoch"] < len(clean_c3))]
    candidates = [e for e in candidates if clean_c3[e]]
    ep = np.random.choice(candidates)
    start = int(hyp.loc[ep, "onset"] * fs)
    scale = to_uv[subj][[raw.ch_names.index(c) for c in EXAMPLE_CHANNELS]]
    data = raw.get_data(picks=EXAMPLE_CHANNELS, start=start,
                        stop=start + n_epoch_samples) * scale[:, None]
    t = np.arange(data.shape[1]) / fs
    for j, ch in enumerate(EXAMPLE_CHANNELS):
        plt.subplot(len(STAGES), len(EXAMPLE_CHANNELS), i * len(EXAMPLE_CHANNELS) + j + 1)
        plt.plot(t, data[j], color=STAGE_COLORS[s], linewidth=0.5)
        if i == 0:
            plt.title(ch)
        if j == 0:
            plt.ylabel(f"{s}\n[uV]")
        if i == len(STAGES) - 1:
            plt.xlabel("time [s]")
plt.suptitle(f"{subj}: random clean 30 s epoch per sleep stage")
plt.tight_layout()
plt.show()


# %% 2.4 Epoch-wise features: power spectral density (Welch) and amplitude
def compute_epoch_features(raw, hyp, scale, chunk_epochs=10):
    # Reads the night in chunks (all channels at once, ~10 epochs) and
    # computes per epoch and channel the Welch PSD and the standard deviation.
    scale = scale.astype(np.float32)[:, None]
    sel = hyp[hyp["stage"].isin(STAGES)]
    sel = sel[(sel["onset"] * fs + n_epoch_samples) <= raw.n_times].reset_index(drop=True)
    starts = (sel["onset"].to_numpy() * fs).astype(int)
    psd_list, std_list = [], []
    for k in tqdm(range(0, len(sel), chunk_epochs), desc="Computing features"):
        st = starts[k:k + chunk_epochs]
        block = raw.get_data(start=st[0], stop=st[-1] + n_epoch_samples).astype(np.float32) * scale
        epochs = np.stack([block[:, s - st[0]:s - st[0] + n_epoch_samples] for s in st])
        freqs, psd = welch(epochs, fs=fs, nperseg=int(4 * fs), noverlap=int(2 * fs), axis=-1)
        keep = (freqs >= FMIN) & (freqs <= FMAX)
        psd_list.append(psd[..., keep].astype(np.float32))
        std_list.append(epochs.std(axis=-1))
    return {
        "psd": np.concatenate(psd_list),        # (epochs, channels, freqs) in uV^2/Hz
        "std": np.concatenate(std_list),        # (epochs, channels) in uV
        "freqs": freqs[keep],
        "stage": sel["stage"].to_numpy(dtype="U3"),
        "epoch": sel["epoch"].to_numpy(),
        "ch_names": np.array(raw.ch_names, dtype="U16"),
    }


features = {}
for subj in SUBJECTS_SIGNAL:
    cache = os.path.join(FEATURE_DIR, f"{subj}_features.npz")
    if not os.path.exists(cache):
        print(f"Features for {subj}")
        np.savez_compressed(cache, **compute_epoch_features(raws[subj], hypnos[subj], to_uv[subj]))
    features[subj] = dict(np.load(cache, allow_pickle=False))
    print(subj, {k: v.shape for k, v in features[subj].items()})

freqs = features[SUBJECTS_SIGNAL[0]]["freqs"]


def clean_mask(subj, channel):
    # Clean epochs of one channel (non-EEG channels have no artifact info)
    # Subjects whose artifact matrix does not match the hypnogram are not masked.
    epoch = features[subj]["epoch"]
    if channel not in pos_names or subj in art_misaligned:
        return np.ones(len(epoch), dtype=bool)
    clean = artifacts[subj]["clean"][:, pos_names.index(channel)]
    return np.array([clean[e] if e < len(clean) else False for e in epoch])


def channel_values(key, channel):
    # Pool one feature of one channel over all subjects (clean epochs only)
    values, stages = [], []
    for subj in SUBJECTS_SIGNAL:
        f = features[subj]
        ch = list(f["ch_names"]).index(channel)
        m = clean_mask(subj, channel)
        values.append(f[key][m, ch])
        stages.append(f["stage"][m])
    return np.concatenate(values), np.concatenate(stages)


# Epochs available for the analysis
for subj in SUBJECTS_SIGNAL:
    m = clean_mask(subj, "C3")
    print(subj, "epochs:", len(m), "| clean on C3:", m.sum(),
          "|", pd.Series(features[subj]["stage"][m]).value_counts().reindex(STAGES).to_dict())

# %% 2.5 Average PSD per sleep stage
plt.figure(figsize=(16, 4))
for j, ch in enumerate(EXAMPLE_CHANNELS):
    psd, stage = channel_values("psd", ch)
    plt.subplot(1, len(EXAMPLE_CHANNELS), j + 1)
    for name, (lo, hi) in BANDS.items():
        plt.axvspan(lo, hi, color="#efefef" if list(BANDS).index(name) % 2 else "white", zorder=0)
    for s in STAGES:
        plt.plot(freqs, 10 * np.log10(psd[stage == s].mean(axis=0)),
                 color=STAGE_COLORS[s], linewidth=2, label=s)
    plt.title(ch)
    plt.xlabel("frequency [Hz]")
    if j == 0:
        plt.ylabel("power [dB uV^2/Hz]")
    plt.xlim(FMIN, 35)
plt.legend()
plt.suptitle(f"Mean PSD per sleep stage ({', '.join(SUBJECTS_SIGNAL)})")
plt.tight_layout()
plt.show()

# %% 2.6 Whole-night spectrogram with hypnogram
subj = SUBJECTS_SIGNAL[0]
f = features[subj]
ch = list(f["ch_names"]).index("C3")
spec = 10 * np.log10(f["psd"][:, ch, :]).T
t_h = hypnos[subj].set_index("epoch").loc[f["epoch"], "onset"].to_numpy() / 3600

plt.figure(figsize=(14, 7))
ax1 = plt.subplot(2, 1, 1)
plt.imshow(spec, aspect="auto", origin="lower", cmap="viridis",
           extent=[t_h[0], t_h[-1] + EPOCH_LEN / 3600, freqs[0], freqs[-1]],
           vmin=np.percentile(spec, 5), vmax=np.percentile(spec, 95))
plt.colorbar(label="power [dB uV^2/Hz]", pad=0.01)
plt.ylim(FMIN, 30)
plt.ylabel("frequency [Hz]")
plt.title(f"{subj}: whole-night spectrogram (C3)")
plt.grid(False)
ax2 = plt.subplot(2, 1, 2, sharex=ax1)
plot_hypnogram(ax2, hypnos[subj], f"{subj}: hypnogram")
plt.xlabel("time since recording start [h]")
plt.tight_layout()
plt.show()


# %% Summary
print("=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"Subjects: {len(subjects)} ({sex_counts.to_dict()}), age {info['age'].min()}-{info['age'].max()} years")
print(f"Channels: {len(pos_names)} EEG + {len(non_eeg)} PSG ({', '.join(non_eeg)}), fs = {fs:.0f} Hz")
print(f"Scored 30 s epochs (W/N1/N2/N3/R): {class_counts.sum()}")
print("Class shares [%]:", (100 * class_counts / class_counts.sum()).round(1).to_dict())
print(f"Clean channel-epochs (artifact matrix): {art_overview['clean_%'].mean():.1f} % on average")
print(f"Signal analysis based on: {', '.join(SUBJECTS_SIGNAL)}")
print("Features cached in:", FEATURE_DIR)



# =============================================================================
# PART 3: Preprocessing for deep learning
# =============================================================================

# %% 3.1 Spectrogram preprocessing
# Part 2 computed one Welch PSD per epoch (no time axis). The CNN needs an
# "image" per 30 s epoch: a log-power spectrogram (frequency x time) per
# channel, with the channels stacked like the RGB channels of an image.
#   2 s Hann windows, 1 s overlap -> 29 time steps, 0.5 Hz resolution
#   0.5-30 Hz                     -> 60 frequency bins
#   -> one sample: (60, 29, n_channels), channels last (Keras convention)

SUBJECTS_MODEL = subjects            # all 29 subjects
MODEL_CHANNELS = ["F3", "F4", "C3", "C4", "O1", "O2", "EOG1", "ChEMG1"]
SPEC_WIN, SPEC_STEP = 2.0, 1.0        # window length / step in seconds
SPEC_FMIN, SPEC_FMAX = 0.5, 30.0      # frequency range in Hz
SPEC_DIR = os.path.join(DATA_DIR, "spectrograms")
os.makedirs(SPEC_DIR, exist_ok=True)
# Each EDF is ~5.5 GB (all subjects: ~160 GB). The EDF is only an extracted copy
# of the zip, so it is deleted once its spectrograms are cached (except the
# subjects of Part 2, which are still needed there).
DELETE_EDF_AFTER_CACHE = True


def edf_target(subj):
    # Path of the extracted EDF file (same location as in 2.1)
    return os.path.join(DATA_DIR, headers[subj]["edf_file"])


def load_raw(subj):
    # Extract (if needed) and open one recording lazily, same steps as 2.1 / 2.2
    if subj in raws:
        return raws[subj], to_uv[subj]
    target = edf_target(subj)
    if not os.path.exists(target):
        edf_name = headers[subj]["edf_file"]
        with zipfile.ZipFile(subject_zips[subj]) as z:
            print(f"Extracting {edf_name} (~{z.getinfo(edf_name).file_size / 1e9:.1f} GB) ...")
            z.extract(edf_name, DATA_DIR)
    raw = mne.io.read_raw_edf(target, preload=False)
    raw.rename_channels(lambda c: normalize_channel(c, pos_case))
    raw.set_channel_types({c: t for c, t in channel_types.items() if c in raw.ch_names})
    scale = np.array([1e6 if u == "uV" else 1.0 for u in headers[subj]["channel_units"]])
    return raw, scale


def compute_epoch_spectrograms(subj, chunk_epochs=20):
    # Log-power spectrogram of every scored epoch (W/N1/N2/N3/R) of one subject
    raw, scale = load_raw(subj)
    sfreq = raw.info["sfreq"]
    n_samples = int(EPOCH_LEN * sfreq)
    ch_scale = scale[[raw.ch_names.index(c) for c in MODEL_CHANNELS]].astype(np.float32)[:, None]

    hyp = hypnos[subj]
    sel = hyp[hyp["stage"].isin(STAGES)]
    sel = sel[(sel["onset"] * sfreq + n_samples) <= raw.n_times].reset_index(drop=True)
    starts = (sel["onset"].to_numpy() * sfreq).astype(int)

    spec_list = []
    for k in tqdm(range(0, len(sel), chunk_epochs), desc=f"Spectrograms {subj}"):
        st = starts[k:k + chunk_epochs]
        block = raw.get_data(picks=MODEL_CHANNELS, start=st[0],
                             stop=st[-1] + n_samples).astype(np.float32) * ch_scale
        epochs = np.stack([block[:, s - st[0]:s - st[0] + n_samples] for s in st])
        freqs, times, sxx = spectrogram(
            epochs, fs=sfreq, window="hann",
            nperseg=int(SPEC_WIN * sfreq),
            noverlap=int((SPEC_WIN - SPEC_STEP) * sfreq),
            detrend="constant", scaling="density", axis=-1,
        )                                              # (epochs, channels, freqs, times)
        keep = (freqs >= SPEC_FMIN) & (freqs <= SPEC_FMAX)
        log_sxx = 10 * np.log10(sxx[:, :, keep, :] + 1e-6)   # dB uV^2/Hz
        spec_list.append(log_sxx.transpose(0, 2, 3, 1).astype(np.float32))  # channels last

    # Epoch is clean if all selected EEG channels are clean (artifact matrix 1.7);
    # EOG/EMG have no artifact info, misaligned subjects are not masked
    eeg_idx = [pos_names.index(c) for c in MODEL_CHANNELS if c in pos_names]
    epoch = sel["epoch"].to_numpy()
    if subj in art_misaligned or subj not in artifacts:
        clean = np.ones(len(epoch), dtype=bool)
    else:
        clean_mat = artifacts[subj]["clean"]
        clean = np.array([clean_mat[e, eeg_idx].all() if e < len(clean_mat) else False
                          for e in epoch])

    return {
        "spec": np.concatenate(spec_list),          # (epochs, freqs, times, channels) in dB
        "freqs": freqs[keep],
        "times": times,
        "label": sel["stage"].map({s: i for i, s in enumerate(STAGES)}).to_numpy(),
        "stage": sel["stage"].to_numpy(dtype="U3"),
        "epoch": epoch,
        "clean": clean,
        "ch_names": np.array(MODEL_CHANNELS, dtype="U16"),
    }


specs = {}
for subj in SUBJECTS_MODEL:
    missing = [c for c in MODEL_CHANNELS if c not in channel_sets[subj]]
    if missing:
        print(f"{subj}: skipped, channels {missing} not recorded")
        continue
    cache = os.path.join(SPEC_DIR, f"{subj}_spectrograms.npz")
    if not os.path.exists(cache):
        np.savez_compressed(cache, **compute_epoch_spectrograms(subj))
        if DELETE_EDF_AFTER_CACHE and subj not in SUBJECTS_SIGNAL:
            os.remove(edf_target(subj))
    specs[subj] = dict(np.load(cache, allow_pickle=False))
    print(subj, specs[subj]["spec"].shape, "| clean:", specs[subj]["clean"].sum(),
          "|", pd.Series(specs[subj]["stage"]).value_counts().reindex(STAGES).to_dict())

subjects_available = sorted(specs)
print(f"Subjects with spectrograms: {len(subjects_available)} / {len(SUBJECTS_MODEL)}")
spec_freqs = specs[subjects_available[0]]["freqs"]
spec_times = specs[subjects_available[0]]["times"]
print("Input shape per epoch (freqs, times, channels):", specs[subjects_available[0]]["spec"].shape[1:])


# %% 3.2 Normalisation per subject and dataset assembly
def normalize_subject(spec):
    # z-score per frequency bin and channel over all epochs of one subject
    # -> removes individual differences in amplitude (skull, electrode impedance)
    mean = spec.mean(axis=(0, 2), keepdims=True)
    std = spec.std(axis=(0, 2), keepdims=True) + 1e-6
    return ((spec - mean) / std).astype(np.float32)


def build_dataset(subject_list, clean_only=False):
    # Stack the epochs of several subjects (in recording order) into
    # X (N, F, T, C), y (N,), the subject id and the epoch number of each sample
    X, y, groups, epochs = [], [], [], []
    for subj in subject_list:
        s = specs[subj]
        m = s["clean"] if clean_only else np.ones(len(s["label"]), dtype=bool)
        X.append(normalize_subject(s["spec"])[m])
        y.append(s["label"][m])
        groups.append(np.full(m.sum(), subj))
        epochs.append(s["epoch"][m])
    return (np.concatenate(X), np.concatenate(y),
            np.concatenate(groups), np.concatenate(epochs))


# ===================================================================
# PART 4: SHARED DATA SPLIT: used by BOTH models (Bayesian CNN, Transformer)
# ==========================================================================

# %% 4.1 Split by subject
# Split by SUBJECT (not by epoch): all epochs of one person are in exactly
# one set, so the test score measures generalisation to new people.
# The split and the datasets are saved to data/model_data/:
#   split_subjects.json          subject lists of train / val / test
#   {train,val,test}.npz         X (N, 60, 29, 8)  normalised log-spectrograms
#                                y (N,)            0=W, 1=N1, 2=N2, 3=N3, 4=R
#                                subject (N,)      subject id per epoch
#                                epoch (N,)        epoch number in the night
#                                                  (consecutive epochs -> sequences)
#                                stages, channels, freqs, times (metadata)
# Load in another script:
#   d = np.load("data/model_data/train.npz"); X_train, y_train = d["X"], d["y"]

SPLIT_SEED = 22
N_TEST, N_VAL = 5, 4                    # subjects; the rest (~20) is training
MODEL_DATA_DIR = os.path.join(DATA_DIR, "model_data")
os.makedirs(MODEL_DATA_DIR, exist_ok=True)

split_file = os.path.join(MODEL_DATA_DIR, "split_subjects.json")
if os.path.exists(split_file):
    with open(split_file) as fh:
        split = json.load(fh)          # keep an existing split fixed
else:
    perm = list(np.random.default_rng(SPLIT_SEED).permutation(subjects_available))
    split = {
        "test": sorted(perm[:N_TEST]),
        "val": sorted(perm[N_TEST:N_TEST + N_VAL]),
        "train": sorted(perm[N_TEST + N_VAL:]),
    }
    with open(split_file, "w") as fh:
        json.dump(split, fh, indent=2)
print(json.dumps(split, indent=2))

data = {}
for part in ["train", "val", "test"]:
    X, y, subj_ids, ep = build_dataset(split[part])
    data[part] = (X, y)
    np.savez(os.path.join(MODEL_DATA_DIR, f"{part}.npz"), X=X, y=y, subject=subj_ids, epoch=ep,
             stages=np.array(STAGES), channels=np.array(MODEL_CHANNELS),
             freqs=spec_freqs, times=spec_times)
    print(f"{part:5s}: X {X.shape} | ",
          dict(zip(STAGES, np.bincount(y, minlength=len(STAGES)))))

X_train, y_train = data["train"]
X_val, y_val = data["val"]
X_test, y_test = data["test"]

# ======================= END OF SHARED DATA SPLIT ========================

# %% 4.2 Sanity check: mean normalised spectrogram per sleep stage (C3, training set)
c3 = MODEL_CHANNELS.index("C3")
plt.figure(figsize=(16, 3.5))
for i, s in enumerate(STAGES):
    plt.subplot(1, len(STAGES), i + 1)
    plt.imshow(X_train[y_train == i, :, :, c3].mean(axis=0), aspect="auto", origin="lower",
               cmap="viridis", vmin=-1, vmax=1,
               extent=[spec_times[0], spec_times[-1], spec_freqs[0], spec_freqs[-1]])
    plt.title(f"{s} (n = {np.sum(y_train == i)})")
    plt.xlabel("time [s]")
    if i == 0:
        plt.ylabel("frequency [Hz]")
    plt.grid(False)
plt.colorbar(label="z-score")
plt.suptitle("Mean normalised spectrogram per sleep stage (C3, CNN input)")
plt.tight_layout()
plt.show()

# =============================================================================
# PART 5: CNN baseline and Bayesian CNN
# =============================================================================

# %% 5.1 Models: CNN baseline and Bayesian CNN
# Baseline: ordinary CNN, point estimates for all weights, dropout as regulariser.
# Bayesian: every Conv/Dense layer is replaced by its Flipout version
# (variational inference): each weight is a Normal distribution, the loss is
# cross-entropy + KL(posterior || prior), the KL is divided by the number of
# training samples (one epoch of data = one ELBO estimate).

tf_keras.utils.set_random_seed(22)
MODEL_DIR = os.path.join(DATA_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

INPUT_SHAPE = X_train.shape[1:]        # (60, 29, 8)
N_CLASSES = len(STAGES)
N_TRAIN = X_train.shape[0]
Y_train = tf_keras.utils.to_categorical(y_train, N_CLASSES)
Y_val = tf_keras.utils.to_categorical(y_val, N_CLASSES)

# N1 is rare -> weight the classes inversely to their frequency
class_weight = dict(enumerate(compute_class_weight("balanced", classes=np.arange(N_CLASSES),
                                                   y=y_train)))
print("Class weights:", {STAGES[k]: round(v, 2) for k, v in class_weight.items()})


# Hyperparameters: the defaults are the values of the course example (prob_CNN.py).
# Both models read the SAME dictionary -> identical architecture unless a value
# is changed on purpose. 'dropout' is only used by the baseline, 'kl_scale' only
# by the Bayesian CNN.
HPARAMS = {
    "filters": (8, 16),     # filters of conv block 1 / conv block 2 (doubled after pooling)
    "kernel": 3,            # 3x3 convolutions
    "pool": 2,              # 2x2 max pooling (halves frequency and time)
    "dense": 100,           # units of the two hidden dense layers
    "lr": 1e-3,             # Adam learning rate
    "batch_size": 128,
    "dropout": 0.5,         # baseline only
    "kl_scale": 1.0,        # Bayesian only: KL term = kl_scale * KL / N_TRAIN
}
MAX_EPOCHS = {"baseline": 50, "bayesian": 100}
# The Bayesian loss is noisy (sampled weights) and contains the KL term -> more patience
PATIENCE = {"baseline": 5, "bayesian": 10}


def build_baseline(hp=HPARAMS):
    f1, f2 = hp["filters"]
    k, p = (hp["kernel"], hp["kernel"]), (hp["pool"], hp["pool"])
    model = tf_keras.Sequential([
        tf_keras.layers.Convolution2D(f1, k, padding="same", activation="relu",
                                      input_shape=INPUT_SHAPE),
        tf_keras.layers.Convolution2D(f1, k, padding="same", activation="relu"),
        tf_keras.layers.MaxPooling2D(p),
        tf_keras.layers.Convolution2D(f2, k, padding="same", activation="relu"),
        tf_keras.layers.Convolution2D(f2, k, padding="same", activation="relu"),
        tf_keras.layers.MaxPooling2D(p),
        tf_keras.layers.Flatten(),
        tf_keras.layers.Dense(hp["dense"], activation="relu"),
        tf_keras.layers.Dropout(hp["dropout"]),
        tf_keras.layers.Dense(hp["dense"], activation="relu"),
        tf_keras.layers.Dropout(hp["dropout"]),
        tf_keras.layers.Dense(N_CLASSES, activation="softmax"),
    ])
    model.compile(loss="categorical_crossentropy",
                  optimizer=tf_keras.optimizers.Adam(learning_rate=hp["lr"]),
                  metrics=["accuracy"])
    return model


def build_bayesian(hp=HPARAMS):
    def kernel_divergence_fn(q, p, _):
        return hp["kl_scale"] * tfp.distributions.kl_divergence(q, p) / tf.cast(N_TRAIN, q.dtype)

    f1, f2 = hp["filters"]
    k, p = (hp["kernel"], hp["kernel"]), (hp["pool"], hp["pool"])
    kw = {"padding": "same", "activation": "relu", "kernel_divergence_fn": kernel_divergence_fn}
    model = tf_keras.Sequential([
        tfp.layers.Convolution2DFlipout(f1, k, input_shape=INPUT_SHAPE, **kw),
        tfp.layers.Convolution2DFlipout(f1, k, **kw),
        tf_keras.layers.MaxPooling2D(p),
        tfp.layers.Convolution2DFlipout(f2, k, **kw),
        tfp.layers.Convolution2DFlipout(f2, k, **kw),
        tf_keras.layers.MaxPooling2D(p),
        tf_keras.layers.Flatten(),
        tfp.layers.DenseFlipout(hp["dense"], activation="relu",
                                kernel_divergence_fn=kernel_divergence_fn),
        tfp.layers.DenseFlipout(hp["dense"], activation="relu",
                                kernel_divergence_fn=kernel_divergence_fn),
        tfp.layers.DenseFlipout(N_CLASSES, activation="softmax",
                                kernel_divergence_fn=kernel_divergence_fn),
    ])
    model.compile(loss="categorical_crossentropy",
                  optimizer=tf_keras.optimizers.Adam(learning_rate=hp["lr"]),
                  metrics=["accuracy"])
    return model


BUILDERS = {"baseline": build_baseline, "bayesian": build_bayesian}
build_baseline().summary()
build_bayesian().summary()


def hp_tag(kind, hp):
    # Short unique name of a configuration, used for the cached files
    tag = f"f{hp['filters'][0]}-{hp['filters'][1]}_k{hp['kernel']}_d{hp['dense']}" \
          f"_lr{hp['lr']:g}_bs{hp['batch_size']}"
    tag += f"_do{hp['dropout']:g}" if kind == "baseline" else f"_kl{hp['kl_scale']:g}"
    return f"cnn_{kind}_{tag}"


def train_or_load(kind, hp):
    # Train one configuration with early stopping on the validation loss.
    # Weights and loss history are cached per configuration -> rerunning the
    # script (or the search) does not train the same configuration twice.
    name = hp_tag(kind, hp)
    w_path = os.path.join(MODEL_DIR, f"{name}.weights.h5")
    h_path = os.path.join(MODEL_DIR, f"{name}.history.json")
    tf_keras.utils.set_random_seed(22)            # same initialisation for every run
    model = BUILDERS[kind](hp)
    if os.path.exists(w_path):
        model.load_weights(w_path)
        with open(h_path) as fh:
            history = json.load(fh)
        return model, history
    print(f"Training {name} ...")
    h = model.fit(
        X_train, Y_train, validation_data=(X_val, Y_val),
        epochs=MAX_EPOCHS[kind], batch_size=hp["batch_size"], class_weight=class_weight,
        verbose=2,
        callbacks=[tf_keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE[kind],
                                                    restore_best_weights=True)],
    )
    history = {key: [float(v) for v in vals] for key, vals in h.history.items()}
    model.save_weights(w_path)
    with open(h_path, "w") as fh:
        json.dump(history, fh)
    return model, history


def predict_proba(model, X, n_samples=1):
    # Bayesian CNN: average over n_samples forward passes (new weights each pass)
    return np.mean([model.predict(X, batch_size=512, verbose=0) for _ in range(n_samples)], axis=0)


# %% 5.2 Hyperparameter search (selection on the VALIDATION subjects only)
# One-factor-at-a-time: start from the defaults, change one value at a
# time, then combine the best value of every factor. 
# Both models get the same search for the shared (architecture) parameters,
# so neither model is tuned more than the other.
# Selection criterion: macro F1 on the validation set (robust to the rare N1).
# The test set is NOT used here.
RUN_HPARAM_SEARCH = True               # False -> use the defaults directly
N_MC_VAL = 10                          # forward passes for the Bayesian CNN on validation
SEARCH_SPACE = {
    "lr": [1e-3, 3e-4],
    "filters": [(8, 16), (16, 32)],
    "dense": [100, 200],
    "dropout": [0.5, 0.3],             # baseline only
    "kl_scale": [1.0, 0.1],            # Bayesian only
}
SEARCH_KEYS = {
    "baseline": ["lr", "filters", "dense", "dropout"],
    "bayesian": ["lr", "filters", "dense", "kl_scale"],
}


def evaluate_val(kind, hp):
    model, history = train_or_load(kind, hp)
    p = predict_proba(model, X_val, N_MC_VAL if kind == "bayesian" else 1)
    pred = p.argmax(axis=1)
    return {
        "model": kind, "tag": hp_tag(kind, hp),
        **{key: str(hp[key]) for key in SEARCH_KEYS[kind]},
        "epochs": len(history["loss"]),
        "val_acc": np.mean(pred == y_val),
        "val_macro_f1": f1_score(y_val, pred, average="macro"),
        "val_kappa": cohen_kappa_score(y_val, pred),
    }


best_hp = {"baseline": dict(HPARAMS), "bayesian": dict(HPARAMS)}
if RUN_HPARAM_SEARCH:
    search_rows = []
    for kind in ["baseline", "bayesian"]:
        # 1) defaults + one changed value per factor
        configs = [dict(HPARAMS)]
        for key in SEARCH_KEYS[kind]:
            for value in SEARCH_SPACE[key]:
                if value != HPARAMS[key]:
                    configs.append({**HPARAMS, key: value})
        rows = [evaluate_val(kind, hp) for hp in configs]

        # 2) combine the best value of every factor (if not tested yet)
        res = pd.DataFrame(rows)
        combined = dict(HPARAMS)
        for key in SEARCH_KEYS[kind]:
            # configs that differ from the defaults only in 'key' (plus the default run)
            cand = [(r["val_macro_f1"], hp[key]) for r, hp in zip(rows, configs)
                    if all(hp[o] == HPARAMS[o] for o in SEARCH_KEYS[kind] if o != key)]
            combined[key] = max(cand, key=lambda c: c[0])[1]
        if hp_tag(kind, combined) not in res["tag"].values:
            configs.append(combined)
            rows.append(evaluate_val(kind, combined))

        # 3) best configuration of this model
        res = pd.DataFrame(rows)
        best_idx = int(res["val_macro_f1"].idxmax())
        best_hp[kind] = configs[best_idx]
        search_rows += rows

    search_results = pd.DataFrame(search_rows)
    search_results.to_csv(os.path.join(MODEL_DIR, "hparam_search.csv"), index=False)
    print(search_results.drop(columns="tag").round(3).to_string(index=False))

    plt.figure(figsize=(14, 4))
    for i, kind in enumerate(["baseline", "bayesian"]):
        r = search_results[search_results["model"] == kind].reset_index(drop=True)
        labels = ["default"] + [
            ", ".join(f"{key}={r.loc[j, key]}" for key in SEARCH_KEYS[kind]
                      if r.loc[j, key] != str(HPARAMS[key])) or "default"
            for j in range(1, len(r))
        ]
        plt.subplot(1, 2, i + 1)
        colors = ["#f47230" if t == hp_tag(kind, best_hp[kind]) else "#257de0" for t in r["tag"]]
        plt.barh(labels, r["val_macro_f1"], color=colors)
        plt.xlim(max(0, r["val_macro_f1"].min() - 0.05), min(1, r["val_macro_f1"].max() + 0.02))
        plt.xlabel("validation macro F1")
        plt.title(f"{'CNN baseline' if kind == 'baseline' else 'Bayesian CNN'} (orange = best)")
        plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()

for kind in ["baseline", "bayesian"]:
    print(f"Selected {kind}: {hp_tag(kind, best_hp[kind])}")


# %% 5.3 Final models (best configuration, loaded from the cache of the search)
model_base, hist_base = train_or_load("baseline", best_hp["baseline"])
model_vi, hist_vi = train_or_load("bayesian", best_hp["bayesian"])

plt.figure(figsize=(12, 4))
for i, (name, h) in enumerate([("CNN baseline", hist_base), ("Bayesian CNN", hist_vi)]):
    plt.subplot(1, 2, i + 1)
    plt.plot(h["loss"], label="train")
    plt.plot(h["val_loss"], label="validation")
    plt.title(f"{name}: loss")
    plt.xlabel("epoch")
    plt.legend()
plt.tight_layout()
plt.show()


# %% 5.4 Evaluation on the test subjects (only once, with the selected models)
T_MC = 50                               # forward passes of the Bayesian CNN


def entropy(p):
    return -np.sum(p * np.log2(p + 1e-14), axis=-1)


p_base = model_base.predict(X_test, batch_size=512, verbose=0)
# Each forward pass of the Bayesian CNN samples new weights -> T_MC predictions
p_vi_samples = np.stack([model_vi.predict(X_test, batch_size=512, verbose=0)
                         for _ in tqdm(range(T_MC), desc="MC sampling")])   # (T, N, K)
p_vi = p_vi_samples.mean(axis=0)

unc = {
    "CNN baseline": entropy(p_base),                 # total uncertainty (softmax only)
    "Bayesian CNN": entropy(p_vi),                   # total uncertainty (predictive)
}
# Epistemic part: mutual information = H[mean p] - mean H[p] (disagreement of the samples)
epistemic_vi = entropy(p_vi) - entropy(p_vi_samples).mean(axis=0)
probs = {"CNN baseline": p_base, "Bayesian CNN": p_vi}

rows = {}
for name, p in probs.items():
    pred = p.argmax(axis=1)
    correct = pred == y_test
    rows[name] = {
        "accuracy": np.mean(correct),
        "macro F1": f1_score(y_test, pred, average="macro"),
        "Cohen kappa": cohen_kappa_score(y_test, pred),
        "NLL": np.mean(-np.log(np.clip(p[np.arange(len(y_test)), y_test], 1e-14, 1))),
        "entropy correct": unc[name][correct].mean(),
        "entropy wrong": unc[name][~correct].mean(),
    }
results = pd.DataFrame(rows).round(3)
print(results)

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

# Uncertainty per true sleep stage and accuracy when the most uncertain epochs are rejected
fractions = np.linspace(0, 0.5, 11)


def accuracy_rejection(p, u, y):
    correct = (p.argmax(axis=1) == y)[np.argsort(u)]       # most certain first
    return [correct[:int(round((1 - f) * len(y)))].mean() for f in fractions]


plt.figure(figsize=(16, 4.5))
for i, (name, u) in enumerate(list(unc.items()) + [("Bayesian CNN (epistemic)", epistemic_vi)]):
    plt.subplot(1, 4, i + 1)
    bp = plt.boxplot([u[y_test == k] for k in range(N_CLASSES)], tick_labels=STAGES,
                     showfliers=False, patch_artist=True)
    for patch, s in zip(bp["boxes"], STAGES):
        patch.set_facecolor(STAGE_COLORS[s])
        patch.set_alpha(0.7)
    plt.title(name)
    plt.ylabel("mutual information [bit]" if "epistemic" in name else "entropy [bit]")
plt.subplot(1, 4, 4)
for name, u in unc.items():
    plt.plot(100 * fractions, 100 * np.array(accuracy_rejection(probs[name], u, y_test)),
             marker="o", label=name)
plt.plot(100 * fractions, 100 * np.array(accuracy_rejection(p_vi, epistemic_vi, y_test)),
         marker="o", linestyle="--", label="Bayesian CNN (epistemic)")
plt.xlabel("rejected most uncertain epochs [%]")
plt.ylabel("accuracy on remaining epochs [%]")
plt.title("Accuracy vs. rejection")
plt.legend()
plt.tight_layout()
plt.show()

# =============================================================================
# PART 6: Transformer
# =============================================================================

# %% 6.1 Model: encoder-only Transformer
# Encoder-only Transformer, trained and evaluated on the same subject split as the CNNs.
# Results are added to probs / unc / results from 5.4, so all models are compared together.
#
# Idea: one 30 s epoch is a "sentence". Every time step of the spectrogram
# (1 s) is a "word" (token) with 60 freqs x 8 channels = 480 numbers.
#   (N, 60, 29, 8) -> (N, 29, 480) -> Dense -> d_model -> encoder blocks -> 5 classes
from tf_keras import layers


def to_tokens(X):
    # (N, freqs, times, channels) -> (N, times, freqs * channels)
    N, F, T, C = X.shape
    return X.transpose(0, 2, 1, 3).reshape(N, T, F * C)


# new variable names: X_train etc. stay in the CNN shape (N, 60, 29, 8)
X_train_tok, X_val_tok, X_test_tok = to_tokens(X_train), to_tokens(X_val), to_tokens(X_test)
N_TOKENS, TOKEN_DIM = X_train_tok.shape[1:]          # (29, 480)

TR_HPARAMS = {
    "d_model": 64,        # size of every token vector inside the Transformer
    "num_heads": 4,       # attention heads (d_model must be divisible by num_heads)
    "num_layers": 2,      # number of stacked encoder blocks
    "d_ff": 128,          # hidden size of the feed-forward network
    "dropout": 0.1,
    "attn_dropout": 0.1,
    "lr": 1e-3,
    "batch_size": 128,
    "weight_decay": 1e-2, 
}
MAX_EPOCHS["transformer"] = 100
PATIENCE["transformer"] = 10


class PositionalEmbedding(layers.Layer):
    # adds a learnable position signal to every token (1st, 2nd, ... second of the epoch)
    def __init__(self, n_tokens, d_model, **kwargs):
        super().__init__(**kwargs)
        self.n_tokens = n_tokens
        self.pos = layers.Embedding(n_tokens, d_model)

    def call(self, x):
        return x + self.pos(tf.range(self.n_tokens))


def encoder_block(x, d_model, num_heads, d_ff, dropout, attn_dropout=0.1):
    # same structure as EncoderLayer: attention -> add & norm -> feed-forward -> add & norm
    attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads,
                                     dropout=attn_dropout)(x, x)
    x = layers.LayerNormalization()(x + layers.Dropout(dropout)(attn))
    ff = layers.Dense(d_ff, activation="relu")(x)   # every token is processed alone
    ff = layers.Dense(d_model)(ff)
    return layers.LayerNormalization()(x + layers.Dropout(dropout)(ff))


def build_transformer(hp=TR_HPARAMS):
    inp = layers.Input(shape=(N_TOKENS, TOKEN_DIM))
    x = layers.Dense(hp["d_model"])(inp)                      # replaces the word embedding
    x = PositionalEmbedding(N_TOKENS, hp["d_model"])(x)
    x = layers.Dropout(hp["dropout"])(x)
    for _ in range(hp["num_layers"]):
        x = encoder_block(x, hp["d_model"], hp["num_heads"], hp["d_ff"],
                          hp["dropout"], hp["attn_dropout"])
    x = layers.GlobalAveragePooling1D()(x)                    # one vector per 30 s epoch
    out = layers.Dense(N_CLASSES, activation="softmax")(x)
    model = tf_keras.Model(inp, out)
    model.compile(loss="categorical_crossentropy",
                  optimizer=tf_keras.optimizers.AdamW(learning_rate=hp["lr"],
                                                      weight_decay=hp["weight_decay"]),
                  metrics=["accuracy"])
    return model


build_transformer().summary()


def tr_tag(hp):
    return (f"transformer_d{hp['d_model']}_h{hp['num_heads']}_L{hp['num_layers']}"
            f"_ff{hp['d_ff']}_do{hp['dropout']:g}_ad{hp['attn_dropout']:g}"
            f"_wd{hp['weight_decay']:g}_lr{hp['lr']:g}_bs{hp['batch_size']}")


def train_or_load_tr(hp):
    # Same recipe as train_or_load: early stopping on val loss, weights + history cached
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
        X_train_tok, Y_train, validation_data=(X_val_tok, Y_val),
        epochs=MAX_EPOCHS["transformer"], batch_size=hp["batch_size"],
        class_weight=class_weight, verbose=2,
        callbacks=[tf_keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PATIENCE["transformer"], restore_best_weights=True)],
    )
    history = {key: [float(v) for v in vals] for key, vals in h.history.items()}
    model.save_weights(w_path)
    with open(h_path, "w") as fh:
        json.dump(history, fh)
    return model, history


def mc_predict(model, X, n_samples, batch_size=512):
    # MC dropout: dropout stays ON at prediction time (training=True), every pass
    # drops different units -> n_samples different predictions (T, N, K).
    # The Transformer has no BatchNorm, so training=True only affects dropout.
    return np.stack([
        np.concatenate([model(X[i:i + batch_size], training=True).numpy()
                        for i in range(0, len(X), batch_size)])
        for _ in range(n_samples)
    ])


# %% 6.2 Small hyperparameter search for the Transformer (validation subjects only)
# One factor at a time, same idea as 5.2. Selection: macro F1 on the validation set.
RUN_TR_SEARCH = True                      # False -> use TR_HPARAMS directly
TR_SEARCH_SPACE = {
    "lr": [1e-3, 3e-4],
    "d_model": [32, 64], # older values were [64, 128]
    "num_layers": [1, 2], # older values were [2, 4]
    "dropout": [0.1, 0.3, 0.5], # older values were [0.1, 0.3]
}
best_tr_hp = dict(TR_HPARAMS)
if RUN_TR_SEARCH:
    tr_configs = [dict(TR_HPARAMS)]
    for key, values in TR_SEARCH_SPACE.items():
        for value in values:
            if value != TR_HPARAMS[key]:
                tr_configs.append({**TR_HPARAMS, key: value})
    tr_rows = []
    for hp in tr_configs:
        m, hist = train_or_load_tr(hp)
        pred = m.predict(X_val_tok, batch_size=512, verbose=0).argmax(axis=1)
        tr_rows.append({"tag": tr_tag(hp), "epochs": len(hist["loss"]),
                        "val_acc": np.mean(pred == y_val),
                        "val_macro_f1": f1_score(y_val, pred, average="macro"),
                        "val_kappa": cohen_kappa_score(y_val, pred)})
    tr_search = pd.DataFrame(tr_rows)
    tr_search.to_csv(os.path.join(MODEL_DIR, "hparam_search_transformer.csv"), index=False)
    print(tr_search.round(3).to_string(index=False))
    best_tr_hp = tr_configs[int(tr_search["val_macro_f1"].idxmax())]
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


# %% 6.3 Evaluation on the test subjects (same metrics as 5.4)
p_tr = model_tr.predict(X_test_tok, batch_size=512, verbose=0)           # plain softmax
p_tr_samples = mc_predict(model_tr, X_test_tok, T_MC)                    # (T, N, K)
p_tr_mc = p_tr_samples.mean(axis=0)
epistemic_tr = entropy(p_tr_mc) - entropy(p_tr_samples).mean(axis=0)     # mutual information

probs["Transformer"] = p_tr
probs["Transformer (MC dropout)"] = p_tr_mc
unc["Transformer"] = entropy(p_tr)
unc["Transformer (MC dropout)"] = entropy(p_tr_mc)

for name in ["Transformer", "Transformer (MC dropout)"]:
    p = probs[name]
    pred = p.argmax(axis=1)
    correct = pred == y_test
    results[name] = pd.Series({
        "accuracy": np.mean(correct),
        "macro F1": f1_score(y_test, pred, average="macro"),
        "Cohen kappa": cohen_kappa_score(y_test, pred),
        "NLL": np.mean(-np.log(np.clip(p[np.arange(len(y_test)), y_test], 1e-14, 1))),
        "entropy correct": unc[name][correct].mean(),
        "entropy wrong": unc[name][~correct].mean(),
    })
print(results.round(3))

# Confusion matrices of all models (rows: true stage, normalised per row)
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
plt.show()

# Accuracy when the most uncertain epochs are rejected: all models in one plot
plt.figure(figsize=(7, 4.5))
for name, u in unc.items():
    plt.plot(100 * fractions, 100 * np.array(accuracy_rejection(probs[name], u, y_test)),
             marker="o", label=name)
plt.plot(100 * fractions, 100 * np.array(accuracy_rejection(p_vi, epistemic_vi, y_test)),
         marker="o", linestyle="--", label="Bayesian CNN (epistemic)")
plt.plot(100 * fractions, 100 * np.array(accuracy_rejection(p_tr_mc, epistemic_tr, y_test)),
         marker="o", linestyle="--", label="Transformer MC dropout (epistemic)")
plt.xlabel("rejected most uncertain epochs [%]")
plt.ylabel("accuracy on remaining epochs [%]")
plt.title("Accuracy vs. rejection")
plt.legend()
plt.tight_layout()
plt.show()