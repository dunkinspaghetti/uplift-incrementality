# Uplift Modeling & Incrementality Engine

A modular, theoretically grounded causal inference and uplift modeling engine in Python. This repository demonstrates why standard predictive response modeling fails when applied to targeting decisions, implements core meta-learning architectures (**S-Learner**, **T-Learner**, and **X-Learner**), evaluates them using causal evaluation metrics (**Cumulative Uplift Curves** and **Qini Curves**), and translates continuous uplift scores into high-ROI commercial targeting strategies.

---

## 🎯 Key Empirical Findings

1. **The Response-versus-Incrementality Trap (Act 1)**:
   - Customers in the top naive response decile (Decile 1) have a high base organic visit rate (**20.44% under control**). These customers are disproportionately **Sure Things** who visit without intervention.
   - Targeting solely by predicted response score directs marketing budgets to organic converters while starving segments with the highest incremental lift (**$\Delta^{(k)}$ up to 7.70% in mid response deciles**, vs 6.00% in Decile 1).

2. **Meta-Learner Trade-offs & Arm Imbalance (Act 2)**:
   - **S-Learner**: Regularization penalizes the small causal treatment signal relative to large baseline covariates (e.g. historical spend), causing predicted uplift $\hat{\tau}_S(X)$ to shrink toward zero (prediction std 0.016 vs 0.035 for T-Learner).
   - **T-Learner**: On this balanced, moderately sized dataset the two independent models are stable, and the T-Learner posts the **highest Qini at every treated-arm ratio tested (50%, 70%, 85%, 90%)**.
   - **X-Learner**: Rankings correlate 0.96 with the T-Learner. The pre-registered hypothesis that the X-Learner's advantage would *grow* as the control arm shrinks **was not confirmed here**: the X-Learner tracked the T-Learner closely but never overtook it (the X-Learner trailed by 1.0 to 13.0 Qini points). Its crossover imputation is motivated for genuinely extreme imbalance with high-variance base learners and thin *absolute* control counts, none of which this benchmark reached.

3. **Causal Metric Integrity (Act 3)**:
   - Standard classification metrics (Accuracy, ROC-AUC, F1, LogLoss) are structurally inapplicable to uplift modeling because individual counterfactual outcomes $Y_i(1) - Y_i(0)$ are strictly unobservable.
   - Uplift and Qini curves with group-size ratio corrections ($Y_T - Y_C \cdot \frac{N_T}{N_C}$) provide unbiased, group-level causal evaluation. On the 17,078-customer holdout: T-Learner Qini **70.84**, X-Learner **65.80**, Naive Response **30.24**, S-Learner **10.97**, deliberately-inverted model **−65.67**.

4. **Commercial Payoff & Sleeping Dogs (Act 4)**:
   - In a budget-constrained campaign simulation ($0.15 contact cost, $12.50 value per incremental visit), **uplift-guided targeting nets ~3.1x the profit of naive response targeting at a tight 5% budget** ($1,990.52 vs $642.03), by eliminating wasted spend on Sure Things and suppressing **Sleeping Dogs** (negative-uplift customers where marketing contact triggers churn/cancellation). The dollar gap is widest in the mid-range (+$4,804 at 55% targeted) and closes as the campaign approaches a blanket send.

---

## 🏗️ Repository Architecture

```
uplift-incrementality/
├── README.md                  # Project overview, findings, and causal guide
├── requirements.txt           # Pinned production dependencies
├── LICENSE                    # MIT License
├── DATA.md                    # Detailed dataset provenance, licenses, and schemas
├── src/
│   ├── __init__.py
│   ├── data.py                # Automated streaming download, caching, and preprocessing
│   ├── learners.py            # S-Learner, T-Learner, and X-Learner implementations
│   └── evaluate.py            # Uplift curves, Qini curves, Qini score, decile metrics
├── docs/
│   ├── act1_response_vs_incrementality_explained.md # Plain-English Guide to Act 1
│   ├── act2_meta_learners_explained.md              # Plain-English Guide to Act 2
│   ├── act3_qini_evaluation_explained.md            # Plain-English Guide to Act 3
│   └── act4_commercial_targeting_explained.md       # Plain-English Guide to Act 4
├── notebooks/
│   ├── act1_response_vs_incrementality.ipynb
│   ├── act2_meta_learners.ipynb
│   ├── act3_qini_evaluation.ipynb
│   └── act4_commercial_targeting.ipynb
├── tests/
│   ├── __init__.py
│   ├── test_data.py           # Unit tests for data loading and balance invariants
│   ├── test_learners.py       # Unit tests for S/T/X meta-learners
│   └── test_evaluate.py       # Unit tests for Qini calculation and decile breakdowns
└── outputs/
    ├── act1_response_vs_incrementality.png
    ├── act2_learners_distributions.png
    ├── act2_imbalance_comparison.png
    ├── act3_qini_evaluation.png
    ├── act4_quadrant_map.png
    └── act4_commercial_profit.png
```

---

## 📖 Marketer-Friendly Explainer Guides

For non-technical stakeholders, campaign managers, and marketing leaders, we provide detailed, plain-English guides with minimal jargon and concrete marketing analogies:

1. 📘 [**Act 1 Explainer: The Response vs. Incrementality Trap**](docs/act1_response_vs_incrementality_explained.md)
   *Why predicting who buys can lose you money, and how Sure Things fool traditional conversion models.*
2. 📘 [**Act 2 Explainer: The Three Ways to Model Uplift**](docs/act2_meta_learners_explained.md)
   *How S-Learner, T-Learner, and X-Learner work, why regularization shrinks simple models, and what the arm-imbalance stress test actually showed.*
3. 📘 [**Act 3 Explainer: How to Score and Evaluate Causal Models**](docs/act3_qini_evaluation_explained.md)
   *Why Accuracy and ROC-AUC are useless for causal lift, and how Qini Curves evaluate unseen incrementality.*
4. 📘 [**Act 4 Explainer: Commercial Targeting & Profit Optimization**](docs/act4_commercial_targeting_explained.md)
   *The 4 Customer Archetypes (Persuadables, Sure Things, Lost Causes, Sleeping Dogs), financial profit curves, and multi-campaign merchandise affinity.*

---

## 📊 The 4-Act Progression

### Act 1: The Response-versus-Incrementality Trap
- **Objective**: Prove that the obvious response-modeling approach fails before building the honest causal solution.
- **Workflow**:
  1. Covariate balance verification across treated (`Womens E-Mail`) and control (`No E-Mail`) arms (max $\text{SMD} = 0.014 < 0.05$).
  2. Unconditioned benchmark Average Treatment Effect ($\text{ATE} = 4.52\%$, 95% CI [3.89%, 5.16%], $p < 10^{-15}$).
  3. Fit naive response classifier on treated arm ($W=1$) only.
  4. Decile breakdown demonstrating that top response decile does not maximize incremental lift.

![Act 1 Response vs Incrementality](outputs/act1_response_vs_incrementality.png)

---

### Act 2: Meta-Learners Architecture
- **Objective**: Implement S-Learner, T-Learner, and X-Learner; analyze regularization shrinkage, variance compounding, and arm imbalance.
- **Workflow**:
  1. 5-fold cross-validation out-of-fold ITE predictions.
  2. Pairwise Pearson and Spearman correlation matrices.
  3. Pre-stated hypothesis testing on arm imbalance (50%, 70%, 85%, 90% treated): the hypothesis that the X-Learner's edge grows with imbalance was **not confirmed** on this dataset; the T-Learner led at every ratio.

![Act 2 Distributions](outputs/act2_learners_distributions.png)
![Act 2 Imbalance Comparison](outputs/act2_imbalance_comparison.png)

---

### Act 3: Causal Evaluation & Qini Curves
- **Objective**: Score uplift models without ground-truth row labels using group-size corrected cumulative gain curves.
- **Workflow**:
  1. 60/40 train/test holdout evaluation.
  2. Construction of Qini curves for T-Learner, X-Learner, S-Learner, Naive Response Model, Inverted Model, and Random Baseline.
  3. Top-10% decile incremental visit capture benchmark (note: the model that wins the full Qini curve is *not* the one that captures the most lift in the top decile here).

![Act 3 Qini Curves](outputs/act3_qini_evaluation.png)

---

### Act 4: Commercial Payoff & Quadrant Segmentation
- **Objective**: Operationalize continuous uplift scores into high-ROI business targeting policies.
- **Workflow**:
  1. 4-Quadrant Customer Segmentation (*Persuadables*, *Sure Things*, *Lost Causes*, *Sleeping Dogs*).
  2. Financial campaign simulation ($c = \$0.15$ cost per contact, $v = \$12.50$ value per incremental visit).
  3. 3-Arm Hillstrom multi-campaign merchandise affinity analysis (`Mens E-Mail` vs `Womens E-Mail` vs `No E-Mail`).

![Act 4 Quadrant Map](outputs/act4_quadrant_map.png)
![Act 4 Commercial Profit](outputs/act4_commercial_profit.png)

---

## ⚡ Quickstart & Reproducibility

### 1. Clone & Setup Virtual Environment
```bash
git clone https://github.com/dunkinspaghetti/uplift-incrementality.git
cd uplift-incrementality

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Automated Test Suite
```bash
pytest tests/ -v
# or
python3 -m unittest discover -s tests -p "test_*.py"
```

### 3. Execute Interactive Notebooks
```bash
python3 scripts/run_notebook.py notebooks/act1_response_vs_incrementality.ipynb
python3 scripts/run_notebook.py notebooks/act2_meta_learners.ipynb
python3 scripts/run_notebook.py notebooks/act3_qini_evaluation.ipynb
python3 scripts/run_notebook.py notebooks/act4_commercial_targeting.ipynb
```

---

## 📚 Datasets

| Dataset | Population | Arms | Role | Source / License |
|---|---|---|---|---|
| **Hillstrom MineThatData** | 64,000 customers | 3 arms (`Mens`, `Womens`, `No E-Mail`) | Primary benchmark across Acts 1–4 | Kevin Hillstrom (2008) / Public Domain |
| **Criteo Uplift v2.1** | ~13.9M rows | Binary treatment (~85% treated) | Scale & arm imbalance benchmark | Criteo AI Lab / CC BY-NC-SA 4.0 |

See [`DATA.md`](DATA.md) for full provenance, citations, and data dictionary.

---

## 📜 License

MIT License. See [`LICENSE`](LICENSE) for details.
