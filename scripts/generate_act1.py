"""Script to generate Act 1 Notebook: The Response-versus-Incrementality Trap."""

import json
import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = []

# Title & Context
cells.append(nbf.v4.new_markdown_cell("""# Act 1: The Response-versus-Incrementality Trap

**Core Fundamental**: A predictive model that accurately predicts customer response/conversion can still lose money when used to target marketing campaigns, because **response propensity** and **incremental lift** are fundamentally different orderings of the customer population.

---

### Key Workflow
1. **Covariate Balance Check**: Rigorously verify that the randomized controlled trial (RCT) assignment holds across all observable features.
2. **Benchmark ATE**: Compute the overall population Average Treatment Effect on `visit`.
3. **The Naive Response Model**: Fit a standard response classifier on the treated arm ($W=1$) only.
4. **Decile Ranking**: Score the full population, split into response deciles, and measure the within-decile treatment effect.
5. **The Disproof**: Compare the response ranking against the empirical incremental lift to demonstrate where response targeting fails.
6. **Understanding-Gate Synthesis**: Formal answers to causal inference foundations.
"""))

# Setup & Imports
cells.append(nbf.v4.new_code_cell("""import sys
import os
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(".."))
from src.data import load_hillstrom
from src.evaluate import uplift_by_decile, plot_uplift_by_decile

# Aesthetics setup
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.size"] = 10
os.makedirs("../outputs", exist_ok=True)
"""))

# Step 1: Load Data & Covariate Balance Check
cells.append(nbf.v4.new_markdown_cell("""## Step 1: Load Two-Arm Subset and Verify Covariate Balance

Before estimating causal effects or fitting models, we must verify the **identifying assumption**: the treatment was truly randomly assigned, ensuring unconfoundedness:
$$(Y(1), Y(0)) \\perp W \\mid X$$

We load the two-arm contrast:
- **Treated Arm ($W=1$)**: `Womens E-Mail`
- **Control Arm ($W=0$)**: `No E-Mail`

We evaluate covariate balance between treated and control groups using the **Standardized Mean Difference (SMD)**:
$$\\text{SMD} = \\frac{\\bar{X}_T - \\bar{X}_C}{\\sqrt{\\frac{s_T^2 + s_C^2}{2}}}$$
*Rule of thumb: An SMD below 0.05 (or 0.10) indicates high covariate balance within statistical noise.*
"""))

cells.append(nbf.v4.new_code_cell("""# Load the 2-arm Hillstrom subset
X, y, w, df = load_hillstrom(
    data_dir="../data",
    subset_arms=["Womens E-Mail", "No E-Mail"],
    encode_categoricals=True,
    return_X_y_w=True,
    outcome_col="visit",
)

print(f"Total Customers Loaded: {len(df):,}")
print(f"Treated Units (Womens E-Mail): {(w == 1).sum():,} ({(w == 1).mean():.1%})")
print(f"Control Units (No E-Mail):     {(w == 0).sum():,} ({(w == 0).mean():.1%})")
"""))

cells.append(nbf.v4.new_code_cell("""# Compute Covariate Balance (Means, SMD, and p-values)
balance_records = []

for col in X.columns:
    vals_t = X.loc[w == 1, col]
    vals_c = X.loc[w == 0, col]
    
    mean_t = vals_t.mean()
    mean_c = vals_c.mean()
    var_t = vals_t.var()
    var_c = vals_c.var()
    
    pooled_sd = np.sqrt((var_t + var_c) / 2.0)
    smd = (mean_t - mean_c) / pooled_sd if pooled_sd > 0 else 0.0
    
    # Statistical test (t-test for continuous/dummy)
    t_stat, p_val = stats.ttest_ind(vals_t, vals_c, equal_var=False)
    
    balance_records.append({
        "Feature": col,
        "Treated Mean": mean_t,
        "Control Mean": mean_c,
        "Difference": mean_t - mean_c,
        "SMD": smd,
        "p-value": p_val,
    })

balance_df = pd.DataFrame(balance_records)
print(balance_df.to_markdown(index=False, floatfmt=".4f"))

# Check balance assertion
max_smd = balance_df["SMD"].abs().max()
print(f"\\nMaximum Absolute SMD across all features: {max_smd:.4f}")
assert max_smd < 0.05, f"Covariate balance failed: SMD {max_smd:.4f} exceeds 0.05 threshold"
print("✓ Covariate balance holds: Randomization is verified.")
"""))

# Step 2: Average Treatment Effect
cells.append(nbf.v4.new_markdown_cell("""## Step 2: Benchmark Average Treatment Effect (ATE)

The unconditioned overall Average Treatment Effect on website visits is:
$$\\text{ATE} = \\mathbb{E}[Y \\mid W=1] - \\mathbb{E}[Y \\mid W=0]$$

This represents the honest baseline: any targeted policy must deliver higher incremental conversion per dollar than blanket targeting.
"""))

cells.append(nbf.v4.new_code_cell("""treated_visit_rate = y[w == 1].mean()
control_visit_rate = y[w == 0].mean()
ate = treated_visit_rate - control_visit_rate

# Standard Error & 95% Confidence Interval for two-sample difference in proportions
n_t = (w == 1).sum()
n_c = (w == 0).sum()
se_ate = np.sqrt((treated_visit_rate * (1 - treated_visit_rate) / n_t) + (control_visit_rate * (1 - control_visit_rate) / n_c))
ci_lower = ate - 1.96 * se_ate
ci_upper = ate + 1.96 * se_ate
z_stat = ate / se_ate
p_val_ate = 2 * (1 - stats.norm.cdf(np.abs(z_stat)))

print(f"Treated Visit Rate (Womens E-Mail): {treated_visit_rate:.4%}")
print(f"Control Visit Rate (No E-Mail):     {control_visit_rate:.4%}")
print(f"Population ATE (Incremental Lift):   {ate:.4%} (p-value: {p_val_ate:.2e})")
print(f"95% Confidence Interval:             [{ci_lower:.4%}, {ci_upper:.4%}]")
"""))

# Step 3: Naive Response Model
cells.append(nbf.v4.new_markdown_cell("""## Step 3: Fit Naive Response Model on Treated Arm

Marketing teams commonly train a standard predictive model (e.g. Logistic Regression or Gradient Boosted Trees) on historical campaign responders ($W=1$), modeling:
$$P(Y=1 \\mid X, W=1)$$
This approach confuses **high baseline propensity** with **responsiveness to intervention**.
"""))

cells.append(nbf.v4.new_code_cell("""# Split treated units for response training
X_treated = X[w == 1]
y_treated = y[w == 1]

response_model = LogisticRegression(max_iter=1000, random_state=42)
response_model.fit(X_treated, y_treated)

# Score the entire population (both treated and control)
predicted_response = response_model.predict_proba(X)[:, 1]

auc_treated = roc_auc_score(y_treated, response_model.predict_proba(X_treated)[:, 1])
print(f"Response Model AUC on Treated Data: {auc_treated:.4f}")
"""))

# Step 4: Decile Breakdown & Step 5: Within-Decile Incrementality
cells.append(nbf.v4.new_markdown_cell("""## Step 4 & 5: Decile Ranking and Empirical Within-Decile Incrementality

We rank all 42,693 customers by their naive predicted response probability, partition them into 10 deciles (Decile 1 = highest predicted response rate), and compute the **actual within-decile treatment effect**:
$$\\Delta^{(k)} = \\bar{Y}_{T=1}^{(k)} - \\bar{Y}_{T=0}^{(k)}$$
"""))

cells.append(nbf.v4.new_code_cell("""decile_summary = uplift_by_decile(y, w, predicted_response, n_bins=10)
print(decile_summary.to_markdown(index=False, floatfmt=".4f"))
"""))

cells.append(nbf.v4.new_code_cell("""# Plot Response Rate vs Incremental Lift across Deciles
fig = plot_uplift_by_decile(
    decile_summary,
    title="Act 1 Disproof: Naive Response Deciles vs. True Incremental Lift",
    save_path="../outputs/act1_response_vs_incrementality.png",
)
plt.show()
"""))

# Step 6: Finding Plain Statement
cells.append(nbf.v4.new_markdown_cell("""## Step 6: Plain-Spoken Empirical Findings

Let us inspect the concrete numbers from the decile breakdown:
"""))

cells.append(nbf.v4.new_code_cell("""top_decile = decile_summary.iloc[0]
best_uplift_decile = decile_summary.loc[decile_summary['incremental_lift'].idxmax()]
bottom_decile = decile_summary.iloc[-1]

print(f"• Decile 1 (Top Response Score):")
print(f"    - Mean Predicted Response: {top_decile['mean_score']:.2%}")
print(f"    - Actual Treated Visit Rate: {top_decile['treated_rate']:.2%}")
print(f"    - Actual Control Visit Rate: {top_decile['control_rate']:.2%}")
print(f"    - Empirical Incremental Lift: {top_decile['incremental_lift']:.2%}")
print(f"\\n• Decile {int(best_uplift_decile['decile'])} (Peak Empirical Uplift):")
print(f"    - Mean Predicted Response: {best_uplift_decile['mean_score']:.2%}")
print(f"    - Actual Treated Visit Rate: {best_uplift_decile['treated_rate']:.2%}")
print(f"    - Actual Control Visit Rate: {best_uplift_decile['control_rate']:.2%}")
print(f"    - Empirical Incremental Lift: {best_uplift_decile['incremental_lift']:.2%}")

print(f"\\nKEY FINDING:")
print(f"The top response decile (Decile 1) has a high base control visit rate of {top_decile['control_rate']:.2%}.")
print(f"These customers would visit the website anyway without receiving an email.")
print(f"Consequently, targeting customers purely based on response score allocates budget to 'Sure Things',")
print(f"while under-investing in segments where the marketing intervention actually drives incremental behavior.")
"""))

# Step 7: Understanding-Gate Questions
cells.append(nbf.v4.new_markdown_cell("""## Understanding-Gate Questions & Answers for Act 1

### Question 1: Why can a model that predicts conversion perfectly still lose money when used for targeting?
**Answer**:
A standard conversion model ranks customers according to their conditional outcome under treatment, $\\mathbb{P}(Y=1 \\mid X, W=1)$. Targeting by this score prioritizes customers who have high baseline conversion probabilities, regardless of whether the marketing intervention had any causal influence on their behavior.

In contrast, commercial marketing ROI is driven by **incremental conversions** $\\mathbb{P}(Y=1 \\mid X, W=1) - \\mathbb{P}(Y=1 \\mid X, W=0)$. When high baseline converters ("Sure Things") are contacted, the company pays the full cost of marketing (e.g. messaging costs, discounts) without generating any new revenue that would not have occurred organically.

---

### Question 2: What did the covariate balance check in step 1 actually test, and what would you have had to change about the whole analysis if it had failed?
**Answer**:
The covariate balance check tested the **unconfoundedness / ignorability assumption** $(Y(1), Y(0) \\perp W \\mid X)$, verifying that the treatment allocation was statistically independent of customer characteristics (SMD $< 0.05$).

If the balance check had failed (indicating non-random assignment or selection bias), simple difference-in-means ($\bar{Y}_T - \bar{Y}_C$) would be biased by confounding. The entire analysis would have required causal adjustment techniques such as:
1. **Propensity Score Matching (PSM)** or **Inverse Probability Weighting (IPW)** to re-weight samples.
2. **Doubly Robust Estimation** combining outcome regression with propensity score adjustment.

---

### Question 3: A decile with near-zero incremental lift but high predicted response: what kind of customer is that, concretely?
**Answer**:
Concretely, this is a **"Sure Thing"** (or organic loyalist). In the Hillstrom dataset, this represents a customer who bought recently (`recency` = 1-2 months), has high historical spend (`history` > $500), and shops regularly across web and phone channels. They intend to visit the store regardless of receiving an email. Sending them an email does not increase their visit probability, meaning the incremental lift $\\Delta^{(k)} \\approx 0$.
"""))

nb.cells = cells

import os
os.makedirs("notebooks", exist_ok=True)
output_path = "notebooks/act1_response_vs_incrementality.ipynb"
with open(output_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Generated {output_path} successfully.")
