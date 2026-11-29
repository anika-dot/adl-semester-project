# ADL Semesterprojekt – ANPHY-Sleep (Schmid, Heim)

Notizen zum Projektstand (Stand: 29.11.2026). Abgabe und Präsentation: **14.12.2026** (10 min Präsentation + 5 min Diskussion).

---

## 1. Datensatz

**ANPHY-Sleep** (Wei et al.): Open Sleep Database from Healthy Adults using High-Density Scalp EEG.

| Inhalt | Details |
|---|---|
| Probanden | 29 gesunde Erwachsene (13 F, 16 M), 20–44 Jahre |
| Signale | 93 Kanäle pro Aufnahme: 83 HD-EEG + 10 PSG (EOG1/2, ChEMG1/2, RLEG±, LLEG±, ECG1/2), 1000 Hz, ca. 6–9 h |
| Dateien | `EPCTLxx.zip` (je ~3 GB) mit EDF (~4–6 GB) + Hypnogramm (TXT); total ~90 GB gezippt, ~160 GB entpackt |
| Labels | 30-s-Epochen: W, N1, N2, N3, R (+ `L` = Licht an, `N/A` = nicht gescort) |
| Zusatzdaten | Subjekt-Tabelle (CSV: Alter, Geschlecht, TRT, TST, SE, SOL, REML, WASO, Phasendauern), Elektrodenpositionen (`.pos`), Artefakt-Matrizen (`.mat`, MATLAB v7.3) |

---

## 2. Projekt-Setup

- **Eigenes venv:** `.venv/` im Projektordner, Python 3.12 (kompatibel mit torch/tensorflow)
- **Pakete** (`requirements.txt`): numpy, pandas, scipy, matplotlib, scikit-learn, mne, h5py, tqdm
- **Git-Repository:** angelegt (Branch `main`), noch ohne Commit. `.gitignore` schliesst `.venv/`, `r26fh-osfstorage-archive/` und `data/` aus.
- **VS Code:** `.venv` als Python-Interpreter auswählen.

---

## 3. Skript `adl_Schmid_Heim_ANPHY-Sleep-Analysis.py`

Stil wie in den Kursskripten: läuft linear von oben nach unten, englische Kommentare, matplotlib mit `plt.show()`. Abschnitte sind mit `# %%` markiert und einzeln ausführbar. Der erste Lauf entpackt 3 EDFs (~15 GB) und berechnet Features. Danach kommen die Features aus dem Cache.

### Teil 1 – Data Exploration (alle 29 Probanden, direkt aus den Zips)
1. Dateiübersicht
2. Subjekt-Tabelle (Datentypen, Statistik, fehlende Werte)
3. Demografie (Geschlecht, Alter)
4. Schlafparameter (Boxplots, Sleep Efficiency, Korrelationsmatrix)
5. Hypnogramme: Klassenverteilung, Zusammensetzung pro Proband, Beispiel-Hypnogramme, Phasenverteilung über die Nacht, Konsistenzcheck mit der Tabelle
6. EDF-Header aller Aufnahmen (nur Header-Bytes lesen, nichts entpacken)
7. Elektrodenpositionen (2D/3D)
8. Artefakt-Matrizen (Anteil sauberer Epochen pro Proband, Phase und Elektrode)

### Teil 2 – Data Analysis (Subset EPCTL05, EPCTL20, EPCTL22)
1. Entpacken nach `data/`
2. Laden mit MNE (Kanaltypen, Namen vereinheitlicht)
3. Zufällige saubere Beispiel-Epoche pro Phase (C3, O1, EOG1, ChEMG1)
4. Features pro Epoche: Welch-PSD 0.5–45 Hz und Standardabweichung für alle 93 Kanäle, als Cache in `data/features/*.npz`
5. Mittleres Spektrum (PSD) pro Phase
6. Relative Bandpower (delta, theta, alpha, sigma, beta) pro Phase
7. Spektrogramm der ganzen Nacht mit Hypnogramm
8. Topomaps (Bänder × Phasen)
9. Amplitude pro Phase (EEG, EOG, EMG)

---

## 4. Wichtigste Erkenntnisse

- **Klassen ungleich verteilt** (24'193 gescorte Epochen):

  | W | N1 | N2 | N3 | R |
  |---|---|---|---|---|
  | 18.3 % | 9.9 % | 40.8 % | 18.4 % | 12.5 % |

- **Hypnogramme konsistent:** Die aus dem Hypnogramm berechnete TST stimmt bei 28 von 29 Probanden exakt mit der Subjekt-Tabelle überein (EPCTL28: −0.5 min).
- **Artefakte:** Im Mittel sind 91.4 % der Kanal-Epochen sauber. EPCTL08 und EPCTL18 haben nur ~65 %.
- **Physiologisch plausibel** (relative Bandpower an C3):
  - Delta steigt von W (0.48) bis N3 (0.88)
  - Alpha ist in W okzipital am stärksten
  - Sigma (Schlafspindeln) ist in N2 zentral erhöht
  - Die EOG-Amplitude ist in R am höchsten (schnelle Augenbewegungen), die EMG-Amplitude in R am tiefsten (Muskelatonie)
- **Schlafarchitektur:** N3 dominiert in den ersten Stunden, der REM-Anteil steigt gegen Morgen.

## 5. Probleme im Datensatz (im Skript abgefangen)

- **Hypnogramm-TXT:** Zeilenumbrüche uneinheitlich (`\r\n` oder nur `\r`). Dateinamen uneinheitlich (`test1.txt`, `EPCTL08 - update.txt`). EPCTL08 enthält `N/A`-Epochen.
- **Kanalnamen** variieren: `Fp1-Ref` (EPCTL21, 25), `F4-` (EPCTL05), `C1-` (EPCTL06), `FZ` statt `Fz`. Das Skript vereinheitlicht sie auf die Schreibweise der `.pos`-Datei.
- **Einheiten:** EOG/EMG haben im EDF die Einheit `?`, liegen aber faktisch in µV vor (Bereich ±10000, wie EEG). Das Skript skaliert pro Kanal.
- **Artefakt-Matrizen:**
  - Dateinamen inkonsistent (`EPCTl03`, `artndex`, `artdnex`)
  - Teilweise eine Zeile weniger als das Hypnogramm
  - Bei **EPCTL06, 08, 10, 16** passen sie nicht zum Hypnogramm (Übereinstimmung 25–78 %). Für diese Probanden ignoriert das Skript die Artefaktinfo. Deshalb steht EPCTL22 statt EPCTL16 im Subset.
  - **Annahme:** Die 83 Spalten haben dieselbe Reihenfolge wie die Kanäle in der `.pos`-Datei. Im Datensatz ist das nicht belegt.

---

## 6. Vorschlag ML-Ziel

### Empfehlung: Schlafphasen-Klassifikation mit einem Bayesian CNN, das seine eigene Unsicherheit angibt

**Ziel:** Ein Modell ordnet jede 30-s-Epoche einer der Phasen W/N1/N2/N3/R zu. Zusätzlich gibt es an, wie sicher es sich ist. Damit kann es unsichere Epochen an einen menschlichen Scorer weitergeben.

**Bezug zum Kurs:** Probabilistic Deep Learning (Woche 38–39). Vorlage ist `W2_Code/prob_CNN.py`: normales CNN gegenüber CNN mit `Convolution2DFlipout`/`DenseFlipout` (Variational Inference, TensorFlow Probability), dazu Monte-Carlo-Sampling und Entropie/Standardabweichung als Unsicherheitsmass. Das Kursbeispiel mit den CIFAR-Pferden, die das Modell nie gesehen hat, übertragen wir auf EEG.

**Warum es zu den Daten passt:**
- N1 ist selten und schwer abgrenzbar, und Epochen an Phasenübergängen sind mehrdeutig. Dort sollte das Modell unsicher sein.
- Die Artefakt-Matrizen liefern Epochen, die das Modell als unsicher erkennen sollte (saubere vs. artefaktbehaftete Epochen).
- 29 Probanden erlauben eine saubere Trennung nach Personen: Train, Validation und Test enthalten jeweils andere Personen, also kein Datenleck.

**Forschungsfragen:**
1. Wie gut klassifiziert das Bayesian CNN im Vergleich zum gleichen CNN ohne Bayes? (Accuracy, Macro-F1, Cohen's κ)
2. Ist das Modell bei N1, bei Phasenübergängen und bei Artefakt-Epochen unsicherer?
3. Wie stark steigt die Accuracy, wenn die unsichersten X % der Epochen an einen Menschen gehen? (Kurve Accuracy vs. Abdeckung)

**Umsetzung in 2 Wochen:**
- **Input:** Spektren pro Epoche (Kanäle × Frequenzen) als 2D-Bild, analog zu CIFAR. Die Feature-Funktion aus Teil 2 existiert schon.
- **Daten:** Alle 29 Probanden nacheinander entpacken, Features berechnen, EDF wieder löschen. Das braucht ~6 GB Speicher gleichzeitig und läuft ein paar Stunden ohne Aufsicht.
- **Modelle:** Baseline-CNN, dann die Flipout-Variante, dann die Auswertung der Unsicherheit.
- **Optional:** MC-Dropout als dritte Methode zum Vergleich.

### Alternativen
- **Transformer über Epochen-Folgen (Woche 40–41):** Ein Encoder pro Epoche, darauf Self-Attention über z. B. 20 Epochen Kontext. Nutzt die Schlafarchitektur (N3 früh, REM spät). Näher am aktuellen Stand der Forschung, aber aufwändiger.
- **VAE auf HD-EEG-Bandpower-Topographien (Woche 46):** Latenter Raum ohne Labels; prüfen, ob sich die Schlafphasen darin trennen. Eher explorativ, Bewertung schwerer zu definieren.

**Begründung der Empfehlung:** in der Zeit machbar, direkte Vorlage aus dem Kurs, klar messbar und gut präsentierbar. Der Transformer kann als Ausblick dienen.

---

## 7. Nächste Schritte
- [ ] Erster Git-Commit
- [ ] ML-Ziel festlegen
- [ ] Skript: Features für alle 29 Probanden berechnen (entpacken, berechnen, löschen)
- [ ] Baseline-CNN mit Split nach Probanden
- [ ] Bayesian CNN (Flipout) und Auswertung der Unsicherheit
