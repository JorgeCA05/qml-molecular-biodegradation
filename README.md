# Quantum vs. Classical ML for Molecular Biodegradability Screening (QSAR)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6%20(CUDA)-EE4C2C?logo=pytorch&logoColor=white)
![PennyLane](https://img.shields.io/badge/PennyLane-0.45-19B37B)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?logo=scikit-learn&logoColor=white)

A reproducible, leak-free ML benchmarking study comparing three Quantum Machine Learning paradigms—**QSVM**, **Pure QNN**, and **Hybrid QNN (HQNN)**—against tuned classical baselines (**SVM-RBF** and **MLP**) on real chemical biodegradability data under a strict **environmental safety constraint (`FPR ≤ 1%`)**.

> **TL;DR — Main Engineering Findings (211 Held-Out Test Compounds)**
> - **Classical models win on standard accuracy & speed:** `SVM-RBF (PCA-10)` reaches **87.68% Accuracy** (`F1 = 0.8243`) in **0.04 s**, and `SVM-RBF (41D)` leads global ranking (**`ROC-AUC = 0.9401`**) in **0.06 s**—orders of magnitude faster than 10-qubit simulations.
> - **HQNN is the strongest default quantum model:** Using all 41 descriptors, `HQNN` achieves **84.83% Accuracy** (`ROC-AUC = 0.9154`, beating classical `MLP`) with the shallowest circuit (**depth 18, 50 gates**). A controlled ablation proves its 60-parameter quantum layer acts as an **implicit regularizer** (**+1.89 pp Accuracy** over an identical classical twin), at a **~71× simulation slowdown**.
> - **Strict safety screening (`FPR ≤ 1%`) exposes neural tail overconfidence:** Only **QSVM** and **Pure QNN** respect the 1% Test FPR ceiling (**1 FP / 140 persistent pollutants = 0.71% FPR**), with `QSVM` safely avoiding **9.95%** of 28-day lab assays at **95.24% Precision**. All neural models (`MLP`: 5.71%, `HQNN`: 2.86%) and classical RBF-SVMs (2.14%–4.29%) exceeded 1%.

---

## 1. Real-World Motivation (REACH / OECD 301)

Under chemical regulations like the EU's **REACH** framework (**OECD 301** protocols), manufacturers must prove that new compounds are **Ready Biodegradable (`RB`)** via **28-day wet-lab bacterial assays**. *In-silico* **QSAR** models predict biodegradability in milliseconds from molecular descriptors, but face strongly **asymmetric error costs**:

- **False Positive (`NRB` → `RB`, Critical Hazard):** Approving a persistent pollutant as biodegradable creates direct ecological and regulatory risk.
- **False Negative (`RB` → `NRB`, Acceptable Cost):** Sending a biodegradable molecule to standard 28-day lab verification only incurs routine testing cost.

This project benchmarks how quantum, hybrid, and classical models trade off **predictive accuracy**, **extreme-tail safety calibration (`FPR ≤ 1%`)**, and **computational/hardware cost**.

---

## 2. Pipeline & Engineering Rigor

- **Dataset:** [UCI QSAR Biodegradation (ID: 254)](https://archive.ics.uci.edu/ml/datasets/QSAR+biodegradation) (Mansouri et al., *JCIM* 2013).
- **Leak-Free Cleaning & Split (`SEED = 42`):** `3` exact duplicates were removed *before* stratified splitting, leaving **`1,052` clean compounds × `41` descriptors** (`66.35% NRB` / `33.65% RB`), split into **683 Train / 158 Validation / 211 Test**.
- **Empirical Qubit Selection:** Evaluating `k ∈ {4, 6, 8, 10, 12}` PCA components on Validation selected **`N_QUBITS = 10`** (`74.91%` retained variance, peak Validation F1 at `101 ms/step`), defining two clean input branches fitted strictly on Train:
  - **Full `41D` standardized branch:** consumed by `HQNN`, `SVM-RBF (41D)`, and `MLP (41D)`.
  - **`PCA-10` angular branch (`[0, π]`):** consumed by `QSVM`, `Pure QNN`, and `SVM-RBF (PCA-10)`.
- **GPU-Vectorized Quantum Kernels:** Instead of slow pairwise circuit loops, `QSVM` computes statevectors once (`O(N)`) and evaluates the exact fidelity Gram matrix `K = |ΨΨ†|²` via PyTorch/CUDA matrix multiplication.
- **Two-Stage Decision Protocol:**
  1. **Model selection:** Architectures and hyperparameters are chosen strictly on Validation (`Val F1-RB` + parsimony).
  2. **Frozen safety calibration:** For every model, the threshold `τ*` minimizing `FPR ≤ 1%` on Validation (at most 1 FP / 105 `NRB`) while maximizing Recall is frozen and evaluated **once** on Test.

---

## 3. Master Benchmark Results (Held-Out Test Set: 211 Compounds)

### 3.1. Default Performance (`τ = 0.50`) & Computational Cost

| Model | Input | Acc | F1 (`RB`) | ROC-AUC | Default FP | Train (s) | Infer (ms) | Params (C / Q) | Circuit Depth / Gates (`CNOT`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **QSVM** | PCA-10 | 0.8341 | 0.7826 | 0.9093 | 27 | 1.25 | 351.39 | 338 / 0 | 24 / 60 (20) |
| **QNN (`L=4`)** | PCA-10 | 0.7725 | 0.7037 | 0.8771 | 34 | 182.91 | 153.77 | 2 / 120 | 29 / 120 (40) |
| **HQNN** | 41D | **0.8483** | **0.7895** | **0.9154** | **21** | 55.00 | 141.73 | 1,769 / 60 | **18 / 50 (20)** |
| **SVM-RBF (PCA-10)** | PCA-10 | **0.8768** | **0.8243** | 0.9245 | **16** | **0.04** | 7.28 | 280 / 0 | — |
| **SVM-RBF (41D)** | 41D | 0.8626 | 0.8027 | **0.9401** | 17 | 0.06 | 13.94 | 440 / 0 | — |
| **MLP (41D)** | 41D | 0.8436 | 0.7925 | 0.9080 | 25 | 0.70 | **0.68** | 1,337 / 0 | — |

> *Real QPU Scaling Note:* Constructing the exact `QSVM` kernel matrix on real quantum hardware requires `O(N²)` (**232,903** training circuits and **144,113** test circuits), whereas `QNN` and `HQNN` scale as **`O(1)`** circuit per compound at inference (**211** test circuits).

### 3.2. Strict Environmental Safety Screening (`Val FPR ≤ 1%` → Test)

| Model | Input | Val `τ*` | Test FP | Test FPR | Meets `≤ 1%`? | Precision | Recall (`RB`) | Lab Tests Avoided |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **QSVM** | PCA-10 | 0.86 | **1** | **0.71%** | **YES** | **95.24%** | 28.17% (20/71) | **9.95%** |
| **QNN (`L=4`)** | PCA-10 | 0.85 | **1** | **0.71%** | **YES** | 93.75% | 21.13% (15/71) | 7.58% |
| **HQNN** | 41D | 0.94 | 4 | 2.86% | NO | 87.50% | 39.44% (28/71) | 15.17% |
| **SVM-RBF (PCA-10)** | PCA-10 | 0.73 | 6 | 4.29% | NO | 86.36% | 53.52% (38/71) | 20.85% |
| **SVM-RBF (41D)** | 41D | 0.87 | 3 | 2.14% | NO | 91.18% | 43.66% (31/71) | 16.11% |
| **MLP (41D)** | 41D | 0.91 | 8 | 5.71% | NO | 84.62% | 61.97% (44/71) | 24.64% |

### 3.3. Controlled Quantum-Layer Ablation (Does the 10-Qubit Layer Help?)

Because `96.7%` of `HQNN` weights live in the classical encoder (`1,769` classical vs. `60` quantum), we trained an **identical Classical Twin** (`41 → 32 → 10 → 1`, same `LayerNorm`, `SiLU`, `Dropout=0.30`, `AdamW`, and seed) with only the 10-qubit `TorchLayer` removed:

| Architecture | Params (C / Q) | Train (s) | Test Acc | Test F1 | ROC-AUC | Default FP | Safe FP (FPR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HQNN-Balanced (With 10Q)** | 1,769 / 60 | 50.88 | **0.8483** | **0.7895** | **0.9154** | **21** | **4 (2.86%)** |
| **Classical Twin (No Q-Layer)** | 1,769 / 0 | **0.71** | 0.8294 | 0.7722 | 0.9142 | 26 | 6 (4.29%) |

Without the quantum layer, the Classical Twin overfits rapidly by epoch 5. The norm-preserving unitary `TorchLayer` acts as an **implicit regularizer** (+1.89 pp Accuracy, −5 default FP, −2 safety FP), though at a **71× classical simulation slowdown**.

---

## 4. Visual Analysis

### Global Ranking — Test ROC & Precision-Recall Curves
`SVM-RBF (41D)` leads global ranking (`AUC = 0.940`, `AP = 0.898`), while **`QSVM`** achieves the **second-highest Precision-Recall area overall (`AP = 0.842`)** by keeping near-perfect precision in the high-confidence left tail—where `HQNN` suffers an early drop due to neural overconfidence.

![Joint ROC and Precision-Recall Curves](figures/10_master_roc_pr_curves.png)

### Safety Screening Generalization — Test Confusion Matrices (`Val FPR ≤ 1%`)
Green panels highlight the only two models that strictly satisfied `Test FPR ≤ 1%` (**QSVM** and **QNN**, `1 FP / 140 NRB = 0.71%`). All high-capacity 41D models and classical RBF-SVMs (orange) exceeded the 1% ceiling (`2.14%–5.71%`), showing the need for post-hoc probability calibration (e.g., conformal prediction) on small validation tails (`105 NRB`).

![Safety-Calibrated Test Confusion Matrices](figures/11_master_safety_confusion_matrices.png)

### Engineering Trade-Offs — Performance vs. Cost & Safety Frontier
Classical baselines sit in the top-left corner (highest F1 in milliseconds, 2–3 orders of magnitude faster to train than simulated VQCs), while only `QSVM` and `QNN` stay inside the green safe zone (`Test FPR ≤ 1%`) on the right.

![Performance vs Training Cost and Safety Frontier](figures/12_master_performance_vs_cost.png)

---

## 5. Key Engineering Takeaways & Limitations

1. **Immediate production recommendation:** For real-world REACH pre-screening, **`SVM-RBF (41D)` paired with post-hoc probability calibration** offers the best mix of ranking quality (`ROC-AUC = 0.9401`) and millisecond latency.
2. **Choosing within QML:** **`QSVM`** is the most reliable choice for conservative small-sample screening (`0.71%` Test FPR, `95.24%` Precision), whereas **`HQNN`** is the most scalable architecture for larger chemical libraries and near-term NISQ devices (`O(1)` inference, shallowest depth-18 circuit) once its tail overconfidence is calibrated.
3. **Methodological limitations:** All quantum circuits were evaluated on a noiseless statevector simulator (`default.qubit`) without shot noise or gate decoherence, and metrics reflect a single fixed stratified split (`SEED = 42`) rather than repeated $k$-fold cross-validation.

---

## 6. Repository Structure & Quick Start

```text
qml-molecular-biodegradation/
├── QML_QSAR_Biodegradation.ipynb  # Self-contained benchmark notebook (Restart & Run All verified)
├── scripts/
│   └── check_env.py               # Hardware, CUDA, dependency, and dataset verification
├── data/
│   └── qsar_biodegradation.csv    # Reproducible local copy of UCI dataset #254
├── figures/                       # High-resolution (300 dpi) benchmark figures
├── requirements.txt               # Pinned dependencies
└── README.md
```

```bash
git clone https://github.com/JorgeCA05/qml-molecular-biodegradation.git
cd qml-molecular-biodegradation

python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python scripts/check_env.py
```

Open `QML_QSAR_Biodegradation.ipynb` and run top-to-bottom (*Restart & Run All*). Verified on **Python 3.12.2**, **PyTorch 2.6.0+cu124** (NVIDIA RTX 4060 Laptop GPU), **PennyLane 0.45.1**, and **scikit-learn 1.10.0**.

---

## 7. References

- Mansouri, K., et al. (2013). *Quantitative Structure-Activity Relationship Models for Ready Biodegradability of Chemicals*. JCIM, 53(4), 867–878.
- Havlíček, V., et al. (2019). *Supervised learning with quantum-enhanced feature spaces*. Nature, 567, 209–212.
- Shaydulin, R., & Wild, S. M. (2022). *Importance of kernel bandwidth in quantum machine learning*. Phys. Rev. A, 106, 042407.
- Pérez-Salinas, A., et al. (2020). *Data re-uploading for a universal quantum classifier*. Quantum, 4, 226.
- Cerezo, M., et al. (2021). *Cost function dependent barren plateaus in shallow parametrized quantum circuits*. Nature Communications, 12, 1791.
- Grant, E., et al. (2019). *An initialization strategy for addressing barren plateaus in parametrized quantum circuits*. Quantum, 3, 214.
