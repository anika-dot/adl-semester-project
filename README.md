# Automatic Sleep-Stage Classification with Deep Learning

Semester project for the Advanced Deep Learning course (ZHAW, ACLS), by Michelle Schmid and Anika Heim.

We classify 30-second epochs of overnight sleep recordings into five sleep stages (**W, N1, N2, N3, R**) and compare three models on the same data split:

- **CNN baseline:** a standard convolutional network
- **Bayesian CNN:** a CNN with weight distributions, trained with variational inference (Flipout)
- **Transformer:** an encoder-only model, evaluated with and without Monte Carlo (MC) dropout

Besides accuracy, we look at how well each model's uncertainty identifies epochs that it classifies incorrectly.

## Results

Results on the 5 held-out test subjects (4,335 epochs):

| Model | Accuracy | Macro F1 | Cohen's κ | NLL (lower is better) |
|---|---|---|---|---|
| CNN baseline | 0.822 | 0.794 | 0.761 | 0.458 |
| Bayesian CNN | 0.821 | 0.797 | 0.762 | 0.473 |
| Transformer | 0.833 | 0.802 | 0.776 | 0.490 |
| Transformer (MC dropout) | **0.834** | **0.809** | **0.777** | **0.426** |

- The models perform similarly. With only 5 test subjects, small differences should be interpreted with care.
- N3 is the easiest stage to recognise. N1 is the hardest and is mostly confused with N2 and R.
- Rejecting the 20 % most uncertain epochs (by predictive entropy) raises accuracy to 89–91 % for all models.
- The Bayesian CNN's uncertainty did not identify errors better than the softmax entropy of the CNN baseline.

![Confusion matrices of all models on the test subjects](Plots/Figure_17.png)

![Accuracy after rejecting the most uncertain epochs](Plots/Figure_18.png)

## Related work

- **Agreement between human scorers:** In a meta-analysis of manual sleep scoring, [Lee et al. (2022)](https://doi.org/10.5664/jcsm.9538) report an overall Cohen's κ of 0.76, but only 0.24 for N1. Our models reach 0.76–0.78 and also find N1 the hardest stage. The values come from different datasets, so they give context rather than a direct comparison.
- **Deep learning for sleep scoring:** DeepSleepNet ([Supratak et al., 2017](https://doi.org/10.1109/TNSRE.2017.2721116)) combines a CNN with an LSTM that learns the transitions between sleep stages. It reaches 82.0–86.2 % accuracy on two other datasets. Our models classify each epoch on its own, so using neighbouring epochs as context is a promising next step.

## Potential applications

- **Sleep laboratories:** The model scores the night first, and experts review mainly the uncertain epochs.
- **Sleep research:** Large datasets can be scored quickly and consistently.
- **Drug trials:** Changes in deep or REM sleep can be measured across many recordings.

### Flagging uncertain epochs for expert review

The script already calculates an uncertainty value for every test epoch, but it only reports summaries such as averages and plots. This project focused on comparing the models, so it does not yet define which epochs count as "too uncertain" or export them.

This could be added as a new section at the end of the script, after section 6.3. The example uses the Transformer with MC dropout and flags about 20 % of the epochs:

```python
# %% 6.4 Export: flag uncertain epochs for expert review
REVIEW_SHARE = 0.20

# Threshold: entropy above which the 20 % most uncertain VALIDATION epochs lie
p_val = mc_predict(model_tr, X_val_tok, T_MC).mean(axis=0)
threshold = np.quantile(entropy(p_val), 1 - REVIEW_SHARE)

# One row per test epoch
test = np.load(os.path.join(MODEL_DATA_DIR, "test.npz"))
test_entropy = unc["Transformer (MC dropout)"]
review = pd.DataFrame({
    "subject": test["subject"],
    "epoch": test["epoch"],
    "predicted_stage": np.array(STAGES)[p_tr_mc.argmax(axis=1)],
    "entropy": test_entropy.round(3),
    "needs_review": test_entropy > threshold,
})
review.to_csv(os.path.join(DATA_DIR, "epochs_for_review.csv"), index=False)
```

An expert would then check the epochs with `needs_review = True` against the original recording and confirm or correct the predicted stage.

The threshold is set on the validation subjects, so the flagged share of the test epochs can differ from 20 %. It also sets the trade-off: flagging more epochs means more manual work, but higher accuracy on the epochs scored automatically.

### Limitations

The models are a research prototype and not intended for clinical use. They were trained and tested only on healthy adults from a single dataset, so they would first need validation on patients and on recordings from other laboratories.

## Data

We use **ANPHY-Sleep**, an open database with overnight recordings of 29 healthy adults: 83-channel high-density EEG plus polysomnography at 1000 Hz, with sleep stages scored in 30-second epochs.

- **Description:** [Wei et al. (2024), Scientific Data](https://www.nature.com/articles/s41597-024-03722-1#Sec10)
- **Download:** [OSF project r26fh](https://osf.io/r26fh/overview)

The data is not part of this repository because of its size (about 83 GB zipped).

## Getting started

**Requirements:** Python 3.12 and at least 110 GB of free disk space. The project was tested on Windows, on the CPU.

1. Clone the repository and open a terminal in its folder.

2. Create a virtual environment and install the packages (Windows):

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. Download the data from OSF and place all files in a folder named `r26fh-osfstorage-archive` in the repository root. Keep the subject files zipped; the script extracts what it needs.

   ```
   r26fh-osfstorage-archive/
   ├── EPCTL01-2025.zip
   ├── EPCTL02.zip
   ├── ...
   ├── EPCTL29.zip
   ├── Artifact matrix.zip
   ├── Co-registered average positions.pos
   └── Details information for healthy subjects.csv
   ```

4. Run the script:

   ```powershell
   .\.venv\Scripts\python.exe adl_Schmid_Heim_ANPHY-Sleep-Analysis.py
   ```

**Good to know**

- The first run takes several hours, because it processes all recordings and trains every model configuration. Results are cached in `data/`, so later runs are much faster.
- The script pauses at each plot until you close the window. To run it without plot windows, first set `$env:MPLBACKEND = "Agg"`. Plots are not saved automatically.
- To retrain a model, delete its files in `data/models/`.
- To skip the hyperparameter searches, set `RUN_HPARAM_SEARCH` and `RUN_TR_SEARCH` to `False`. The script then uses the default values, not the tuned ones behind the results above.

## Method

1. **Preprocessing:** Each epoch becomes a log-power spectrogram (0.5–30 Hz) for 8 channels: F3, F4, C3, C4, O1, O2, EOG1 and ChEMG1. The result has the shape 60 frequencies × 29 time steps × 8 channels and is z-scored per subject.
2. **Split by subject:** 20 subjects for training, 4 for validation and 5 for testing. No person appears in more than one set.
3. **Training:** Class weights compensate for the rare N1 stage, and early stopping monitors the validation loss.
4. **Model selection:** Hyperparameters are varied one at a time and selected by macro F1 on the validation subjects.
5. **Evaluation:** The Bayesian CNN and the MC-dropout Transformer average 50 predictions per epoch. Uncertainty is measured with predictive entropy and mutual information.

Selected configurations:

| Model | Configuration | Parameters |
|---|---|---|
| CNN baseline | 8/16 filters, 100 dense units, dropout 0.5, learning rate 1e-3 | 183,361 |
| Bayesian CNN | 16/32 filters, 100 dense units, KL scale 1.0, learning rate 3e-4 | 727,861 |
| Transformer | 2 encoder blocks, 4 heads, model size 64, dropout 0.5, learning rate 1e-3 | 99,909 |

## Repository structure

| Path | Content |
|---|---|
| `adl_Schmid_Heim_ANPHY-Sleep-Analysis.py` | Complete pipeline: data exploration, preprocessing, training and evaluation |
| `requirements.txt` | Python packages with tested versions |
| `Plots/` | Figures created by the script |
| `adl_Schmid_Heim_ANPHY-Sleep-Analysis_Presentation.pdf` | Project presentation |
| `data/` | Created by the script, not in Git: spectrograms, data split and trained models |

## References

Wei, X., Avigdor, T., Ho, A., et al. (2024). ANPHY-Sleep: an Open Sleep Database from Healthy Adults Using High-Density Scalp Electroencephalogram. *Scientific Data*, 11, 896. https://www.nature.com/articles/s41597-024-03722-1

Lee, Y. J., Lee, J. Y., Cho, J. H., & Choi, J. H. (2022). Interrater reliability of sleep stage scoring: a meta-analysis. *Journal of Clinical Sleep Medicine*, 18(1), 193–202. https://link.springer.com/article/10.5664/jcsm.9538

Supratak, A., Dong, H., Wu, C., & Guo, Y. (2017). DeepSleepNet: A Model for Automatic Sleep Stage Scoring Based on Raw Single-Channel EEG. *IEEE Transactions on Neural Systems and Rehabilitation Engineering*, 25(11), 1998–2008. https://ieeexplore.ieee.org/document/7961240