# Quantum vs. Classical Machine Learning for Molecular Biodegradability Screening (QSAR)

A reproducible, end-to-end benchmarking study evaluating three Quantum Machine Learning paradigms—**Quantum Support Vector Machines (QSVM)**, **Pure Variational Quantum Neural Networks (QNN)**, and **Hybrid Quantum-Classical Neural Networks (HQNN)**—against tuned classical baselines (**SVM-RBF** and **MLP**) on real-world chemical biodegradability data under a strict **environmental safety screening policy (`FPR <= 1%`)**.

---

## 1. Motivation & Domain Problem (REACH / OECD 301)

Under chemical regulations such as the EU's **REACH** framework (based on **OECD 301** protocols), manufacturers must prove that new compounds are **Ready Biodegradable (`RB`)** before large-scale commercialization. Standard wet-lab bacterial degradation assays require **28 days** per compound and carry significant operational costs.

*In-silico* **QSAR (Quantitative Structure-Activity Relationship)** models predict biodegradability in milliseconds from molecular descriptors. However, misclassification costs are strongly **asymmetric**:
- **False Positive (`NRB` predicted as `RB` — Critical Hazard):** Approving a persistent pollutant as biodegradable poses severe ecological and regulatory risks.
- **False Negative (`RB` predicted as `NRB` — Acceptable Cost):** Routing a biodegradable candidate to standard 28-day laboratory verification only adds manageable testing effort.

### Research Questions
1. Can **QSVM**, **QNN**, and **HQNN** compete with tuned classical baselines on a 41-descriptor molecular dataset in both standard classification and strict safety screening (**Recall@1%FPR**)?
2. How does the qubit dimensionality bottleneck affect performance: **unsupervised linear compression (PCA-10)** in pure quantum models vs. **supervised nonlinear compression (41D classical encoder)** in a hybrid architecture?
3. Does an embedded 10-qubit layer (`qml.qnn.TorchLayer`) provide measurable generalization benefits over an identical classical twin, and at what computational cost?

---

## 2. Dataset & Leak-Free Engineering Protocol

- **Dataset:** [UCI QSAR Biodegradation (ID: 254)](https://archive.ics.uci.edu/ml/datasets/QSAR+biodegradation) (Mansouri et al., *JCIM* 2013).
- **Data Audit:** `1,055` raw compounds $\times$ `41` molecular descriptors (`0` missing values). **`3` exact duplicates** were removed *before* splitting to prevent leakage, leaving **`1,052` clean compounds**: `698` `NRB` (`66.35%`) and `354` `RB` (`33.65%`).
- **Reproducible Split (`SEED = 42`, stratified):** `683` Train (`64.92%`) / `158` Validation (`15.02%`) / `211` Test (`20.06%`).
- **Dual Input Branches (fitted strictly on Train):**
  - **Full Standardized Branch (`41D`):** Used by `HQNN`, `SVM-RBF (41D)`, and `MLP (41D)`.
  - **Quantum Branch (`PCA-10` scaled to $[0, \pi]$):** `N_QUBITS = 10` empirically selected across $k \in \{4, 6, 8, 10, 12\}$ as the best accuracy-vs-simulation trade-off, retaining **`74.91%`** of variance.
- **Two-Stage Decision Policy (Zero Test Leakage):**
  1. **Model Selection:** Architectures and hyperparameters are tuned strictly on Validation (`Val F1-RB` + parsimony).
  2. **Safety Threshold Calibration:** A global ceiling (`MAX_SAFE_FPR = 0.01`, at most `1` FP in Validation) is frozen for **all six models**, selecting $\tau^*$ to maximize Validation Recall within `Val FPR <= 1%` and applying it once to the held-out Test set.

---

## 3. Master Benchmark Results (Held-Out Test Set: 211 Compounds)

### 3.1. Default Operating Point ($\tau = 0.50$) & Computational Cost

| Model | Family | Input | Acc | Bal Acc | F1 (`RB`) | ROC-AUC | PR-AUC | Def FP | Train (s) | Infer (ms) | Params (C / Q) | Circuit (Depth / Gates / `CNOT`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **QSVM** | Quantum (Kernel) | PCA-10 | 0.8341 | 0.8472 | 0.7826 | 0.9093 | **0.8423** | 27 | 1.25 | 351.39 | 338 / 0 | 24 / 60 / 20 |
| **QNN (`L=4`)** | Quantum (Pure) | PCA-10 | 0.7725 | 0.7800 | 0.7037 | 0.8771 | 0.7988 | 34 | 182.91 | 153.77 | 2 / 120 | 29 / 120 / 40 |
| **HQNN** | Hybrid (Q+C) | 41D | **0.8483** | 0.8475 | **0.7895** | **0.9154** | 0.8176 | **21** | 55.00 | 141.73 | 1,769 / 60 | **18 / 50 / 20** |
| **SVM-RBF (PCA-10)** | Classical | PCA-10 | **0.8768** | **0.8724** | **0.8243** | 0.9245 | 0.8178 | **16** | **0.04** | 7.28 | 280 / 0 | N/A |
| **SVM-RBF (41D)** | Classical | 41D | 0.8626 | 0.8548 | 0.8027 | **0.9401** | **0.8976** | 17 | 0.06 | 13.94 | 440 / 0 | N/A |
| **MLP (41D)** | Classical | 41D | 0.8436 | 0.8544 | 0.7925 | 0.9080 | 0.8058 | 25 | 0.70 | **0.68** | 1,337 / 0 | N/A |

*Real QPU Scaling Note:* Executing `QSVM` on actual quantum hardware requires $O(N^2)$ (`232,903`) training circuit evaluations and $O(N_{\text{train}})$ (`144,113`) test evaluations, whereas `QNN` and `HQNN` scale as $O(1)$ circuit per test compound (`211` circuits).

### 3.2. Strict Environmental Safety Screening (`Val FPR <= 1%` Policy Applied to Test)

| Model | Input | Val $\tau^*$ | Test FP | Test FPR | Meets `<= 1%`? | Safe Prec | Safe Recall | Safe $F_{0.5}$ | Auto-Approved `RB` | Lab Tests Avoided |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **QSVM** | PCA-10 | 0.86 | **1** | **0.71%** | **YES** | **0.9524** | 0.2817 | 0.6452 | 20 / 71 | **9.95%** |
| **QNN (`L=4`)** | PCA-10 | 0.85 | **1** | **0.71%** | **YES** | 0.9375 | 0.2113 | 0.5556 | 15 / 71 | 7.58% |
| **HQNN** | 41D | 0.94 | 4 | 2.86% | NO | 0.8750 | 0.3944 | 0.7035 | 28 / 71 | 15.17% |
| **SVM-RBF (PCA-10)** | PCA-10 | 0.73 | 6 | 4.29% | NO | 0.8636 | 0.5352 | 0.7692 | 38 / 71 | 20.85% |
| **SVM-RBF (41D)** | 41D | 0.87 | 3 | 2.14% | NO | 0.9118 | 0.4366 | 0.7488 | 31 / 71 | 16.11% |
| **MLP (41D)** | 41D | 0.91 | 8 | 5.71% | NO | 0.8462 | 0.6197 | 0.7885 | 44 / 71 | 24.64% |

---

## 4. Key Visual Findings

### Joint ROC & Precision-Recall Curves
![ROC and Precision-Recall Curves](figures/10_master_roc_pr_curves.png)

### Safety-Calibrated Test Confusion Matrices (`Val FPR <= 1%`)
![Safety-Calibrated Confusion Matrices](figures/11_master_safety_confusion_matrices.png)

### Performance vs. Training Cost & Safety Generalization Frontier
![Performance vs Cost and Safety Frontier](figures/12_master_performance_vs_cost.png)

---

## 5. Key Takeaways

1. **Classical baselines dominate standard metrics and speed:** `SVM-RBF (PCA-10)` reaches the highest default Accuracy (`87.68%`, `F1 = 0.8243`) in `0.04 s`, while `SVM-RBF (41D)` leads global ranking (`ROC-AUC = 0.9401`, `PR-AUC = 0.8976`) in `0.06 s`—orders of magnitude faster than simulated quantum circuits.
2. **Among quantum paradigms, `HQNN` leads default accuracy while `QSVM` leads safety calibration:**
   - **HQNN (`41D`)** overcomes the PCA-10 bottleneck to achieve the best quantum default metrics (`84.83%` Acc, `0.9154` ROC-AUC, outperforming classical `MLP 41D` in Accuracy and ROC-AUC) with the shallowest NISQ-friendly circuit (`depth = 18`, `50` gates, `20 CNOTs`).
   - **Controlled Ablation (HQNN vs. Identical Classical Twin):** Removing only the 10-qubit `TorchLayer` (`60` quantum params) from the exact same `1,769`-parameter encoder (`H=32`) causes rapid overfitting by epoch `5`, dropping Test Accuracy (`84.83%` $\to$ `82.94%`), F1 (`0.7895` $\to$ `0.7722`), and PR-AUC (`0.8176` $\to$ `0.8005`), and increasing False Positives (`21` $\to$ `26` default; `4` $\to$ `6` safety). The quantum layer acts as an **implicit unitary regularizer**, though at a **~70x+ classical simulation slowdown**.
   - **QSVM (`PCA-10`)** achieves the **second-highest PR-AUC overall (`0.8423`)** and—alongside **Pure QNN (`L=4`)**—is one of only two models that strictly satisfies **`Test FPR <= 1%`** (`1 FP` out of `140` persistent compounds, **`0.71%` FPR**, **`95.24%` Precision**), safely avoiding `~10.0%` of total 28-day lab assays (`20/71` true `RB` auto-approved).
3. **Tail overconfidence in high-capacity encoders:** All 41D neural models (`MLP`: `5.71%` FPR; `HQNN`: `2.86%` FPR) and classical RBF-SVMs (`2.14%–4.29%` FPR) exceeded the `1%` Test FPR ceiling, underscoring the need for explicit post-hoc calibration (e.g., conformal prediction or temperature scaling) on small validation tails (`105` `NRB` compounds).

---

## 6. Repository Structure & Reproducibility

```text
qml-molecular-biodegradation/
├── QML_QSAR_Biodegradation.ipynb  # Self-contained, reproducible benchmark notebook
├── scripts/
│   └── check_env.py               # Environment, CUDA, and dataset verification script
├── data/
│   └── qsar_biodegradation.csv    # Local reproducible copy of UCI dataset #254
├── figures/                       # High-resolution (300 dpi) PNG benchmark figures
├── report/                        # LaTeX technical report source (.tex, .bib)
├── requirements.txt               # Pinned Python dependencies
└── README.md
```

### Quick Start

```bash
git clone https://github.com/JorgeCA05/qml-molecular-biodegradation.git
cd qml-molecular-biodegradation

python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Verify hardware, dependencies, and dataset integrity
python scripts/check_env.py
```

Then open and run `QML_QSAR_Biodegradation.ipynb` top-to-bottom (*Restart & Run All*). All experiments were verified on **Python 3.12.2**, **PyTorch 2.6.0+cu124** (NVIDIA RTX 4060 Laptop GPU), **PennyLane 0.45.1**, and **scikit-learn 1.10.0**.

---

## 7. References

- Mansouri, K., Ringsted, T., Ballabio, D., Todeschini, R., & Consonni, V. (2013). *Quantitative Structure-Activity Relationship Models for Ready Biodegradability of Chemicals*. Journal of Chemical Information and Modeling, 53(4), 867–878.
- Pérez-Salinas, A., Cervera-Lierta, A., Gil-Fuster, E., & Latorre, J. I. (2020). *Data re-uploading for a universal quantum classifier*. Quantum, 4, 226.
- Cerezo, M., Sone, A., Volkoff, T., Cincio, L., & Coles, P. J. (2021). *Cost function dependent barren plateaus in shallow parametrized quantum circuits*. Nature Communications, 12, 1791.
- Grant, E., Wossnig, L., Ostaszewski, M., & Benedetti, M. (2019). *An initialization strategy for addressing barren plateaus in parametrized quantum circuits*. Quantum, 3, 214.