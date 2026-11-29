#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ADL Semester Project - ANPHY-Sleep
Part 1: Data Exploration
Part 2: Data Analysis

Dataset: ANPHY-Sleep, Open Sleep Database from Healthy Adults using
High-Density Scalp EEG (Wei et al.). 29 healthy subjects, overnight
PSG + 83-channel HD-EEG at 1000 Hz, sleep stages scored in 30 s epochs.

@author: Schmid, Heim
"""

import io
import os
import glob
import zipfile
import h5py
import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch
from tqdm import tqdm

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
plt.figure(figsize=(14, 5))
plt.subplot(1, 2, 1)
plt.boxplot([info[c] for c in param_cols], tick_labels=param_cols, showfliers=False)
for i, c in enumerate(param_cols):
    jitter = np.random.uniform(-0.15, 0.15, len(info))
    plt.scatter(np.full(len(info), i + 1) + jitter, info[c], s=12,
                color="#257de0", alpha=0.6)
plt.title("Sleep parameters of all subjects")
plt.ylabel("duration [min]")

plt.subplot(1, 2, 2)
plt.hist(info["SE"], bins=10, color="#257de0", edgecolor="white")
plt.axvline(85, color="#666666", linestyle="--", label="SE = 85 %")
plt.title("Sleep efficiency")
plt.xlabel("SE [% of TRT]")
plt.ylabel("count")
plt.legend()
plt.tight_layout()
plt.show()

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

plt.figure(figsize=(14, 5))
plt.subplot(1, 2, 1)
plt.bar(STAGES, class_counts.values, width=0.6,
        color=[STAGE_COLORS[s] for s in STAGES])
for i, v in enumerate(class_counts.values):
    plt.text(i, v, f"{100 * v / class_counts.sum():.1f} %", ha="center", va="bottom")
plt.title("Class distribution: 30 s epochs per stage (all subjects)")
plt.ylabel("number of epochs")

plt.subplot(1, 2, 2)
plt.scatter(check["TST"], check["TST_hypno"], color="#257de0")
lims = [check[["TST", "TST_hypno"]].min().min() - 10, check[["TST", "TST_hypno"]].max().max() + 10]
plt.plot(lims, lims, color="#666666", linestyle="--", linewidth=1)
plt.title("TST: subject table vs. hypnogram")
plt.xlabel("TST table [min]")
plt.ylabel("TST from hypnogram [min]")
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

# Plot electrode positions
plt.figure(figsize=(14, 6))
plt.subplot(1, 2, 1)
plt.scatter(-pos["y"], pos["x"], color="#257de0", s=30)
for _, r in pos.iterrows():
    plt.text(-r["y"], r["x"] + 0.3, r["channel"], fontsize=7, ha="center")
plt.title("HD-EEG electrode positions (top view)")
plt.xlabel("left - right [cm]")
plt.ylabel("posterior - anterior [cm]")
plt.axis("equal")

ax = plt.subplot(1, 2, 2, projection="3d")
ax.scatter(pos["x"], pos["y"], pos["z"], color="#257de0", s=20)
ax.set_title("Electrode positions (3D)")
ax.set_xlabel("x [cm]")
ax.set_ylabel("y [cm]")
ax.set_zlabel("z [cm]")
plt.tight_layout()
plt.show()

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

plt.subplot(1, 3, 2)
plt.boxplot([100 * clean_stage.loc[clean_stage["stage"] == s, "clean"] for s in STAGES],
            tick_labels=STAGES)
plt.title("Clean epochs per sleep stage")
plt.ylabel("clean channel-epochs [%]")

plt.subplot(1, 3, 3)
sc = plt.scatter(-pos["y"], pos["x"], c=100 * clean_channel, cmap="Blues", s=80,
                 edgecolor="#666666")
plt.colorbar(sc, label="clean [%]")
plt.title("Clean epochs per electrode")
plt.axis("equal")
plt.axis("off")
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


# %% 2.6 Relative band power per sleep stage
def band_power(psd, rel=True):
    # psd: (..., freqs) -> dict band -> (...)
    df = freqs[1] - freqs[0]
    total = psd.sum(axis=-1) * df
    out = {}
    for name, (lo, hi) in BANDS.items():
        idx = (freqs >= lo) & (freqs < hi)
        out[name] = psd[..., idx].sum(axis=-1) * df
        if rel:
            out[name] = out[name] / total
    return out


psd_c3, stage_c3 = channel_values("psd", "C3")
bp_c3 = band_power(psd_c3)
band_table = pd.DataFrame(bp_c3).assign(stage=stage_c3)
print("Mean relative band power at C3:")
print(band_table.groupby("stage").mean().reindex(STAGES).round(3))

plt.figure(figsize=(16, 4))
for j, name in enumerate(BANDS):
    plt.subplot(1, len(BANDS), j + 1)
    bp = plt.boxplot([bp_c3[name][stage_c3 == s] for s in STAGES], tick_labels=STAGES,
                     showfliers=False, patch_artist=True)
    for patch, s in zip(bp["boxes"], STAGES):
        patch.set_facecolor(STAGE_COLORS[s])
        patch.set_alpha(0.7)
    lo, hi = BANDS[name]
    plt.title(f"{name} ({lo}-{hi} Hz)")
    if j == 0:
        plt.ylabel("relative power (C3)")
plt.tight_layout()
plt.show()

# %% 2.7 Whole-night spectrogram with hypnogram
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

# %% 2.8 Topography of relative band power per sleep stage
# Position file: x = anterior, y = left, z = up (cm) -> MNE head coordinates in m
ch_pos = {r["channel"]: np.array([-r["y"], r["x"], r["z"]]) / 100 for _, r in pos.iterrows()}
montage = mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame="head")
eeg_info = mne.create_info(pos_names, fs, "eeg")
eeg_info.set_montage(montage)
# Head sphere as in EEGLAB: Fpz, Oz, T3 (=T7) and T4 (=T8) lie on the head circle
ref = np.array([ch_pos[c] for c in ["Fpz", "Oz", "T3", "T4"]])
center = np.array([(ch_pos["T3"][0] + ch_pos["T4"][0]) / 2,
                   (ch_pos["Fpz"][1] + ch_pos["Oz"][1]) / 2,
                   ref[:, 2].mean()])
sphere = (*center, np.linalg.norm(ref[:, :2] - center[:2], axis=1).mean())

topo = {name: np.zeros((len(STAGES), len(pos_names))) for name in BANDS}
for c, ch in enumerate(pos_names):
    psd, stage = channel_values("psd", ch)
    bp = band_power(psd)
    for name in BANDS:
        for i, s in enumerate(STAGES):
            topo[name][i, c] = bp[name][stage == s].mean()

plt.figure(figsize=(14, 14))
for b, name in enumerate(BANDS):
    vmin, vmax = topo[name].min(), topo[name].max()
    for i, s in enumerate(STAGES):
        ax = plt.subplot(len(BANDS), len(STAGES), b * len(STAGES) + i + 1)
        im, _ = mne.viz.plot_topomap(topo[name][i], eeg_info, axes=ax, show=False,
                                     cmap="Blues", vlim=(vmin, vmax), sphere=sphere,
                                     contours=0, sensors=True)
        if b == 0:
            ax.set_title(s)
        if i == 0:
            ax.text(-0.15, 0.5, name, transform=ax.transAxes, rotation=90,
                    ha="center", va="center", fontsize=12)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.suptitle("Relative band power per sleep stage (rows: bands, columns: stages)")
plt.tight_layout()
plt.show()

# %% 2.9 Signal amplitude per stage (EEG, EOG, chin EMG)
plt.figure(figsize=(14, 4))
for j, ch in enumerate(["C3", "EOG1", "ChEMG1"]):
    std, stage = channel_values("std", ch)
    plt.subplot(1, 3, j + 1)
    bp = plt.boxplot([std[stage == s] for s in STAGES], tick_labels=STAGES,
                     showfliers=False, patch_artist=True)
    for patch, s in zip(bp["boxes"], STAGES):
        patch.set_facecolor(STAGE_COLORS[s])
        patch.set_alpha(0.7)
    plt.yscale("log")
    plt.title(f"{ch}: epoch standard deviation")
    if j == 0:
        plt.ylabel("std [uV]")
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
