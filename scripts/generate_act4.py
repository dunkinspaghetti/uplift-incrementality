"""Script to generate Act 4 Notebook: Commercial Targeting, 4-Quadrant Framing, and 3-Arm Campaign."""

import os
import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = []

# Title & Context
cells.append(nbf.v4.new_markdown_cell("""# Act 4: Commercial Payoff, Quadrant Segmentation, and Multi-Arm Campaigns

**Core Fundamental**: Translating continuous individual treatment effect estimates into high-ROI commercial targeting decisions using **4-Quadrant Customer Segmentation** and cost-benefit budget optimization.

---

### Key Workflow
1. **The Four-Quadrant Framing**: Formalize the causal taxonomy: *Persuadables*, *Sure Things*, *Lost Causes*, and *Sleeping Dogs*.
2. **Quadrant Mapping**: Segment customers using uplift scores $\\hat{\\tau}(X)$ and baseline organic propensity $\\hat{\\mu}_0(X)$.
3. **The Commercial Payoff Simulation**: Dollar-quantified financial simulation comparing Uplift Targeting vs Naive Response Targeting across varying marketing budgets (Cost $c$, Value $v$).
4. **The Cost of Sleeping Dogs**: Explicit loss quantification from contacting negative-uplift customers.
5. **3-Arm Hillstrom Campaign Contrast**: Re-introduce the third arm (`Mens E-Mail` vs `Womens E-Mail` vs `No E-Mail`) to evaluate heterogeneous merchandise-affinity targeting.
6. **Understanding-Gate Synthesis**: Concrete real-world examples and causal mechanisms.
"""))

# Setup & Imports
cells.append(nbf.v4.new_code_cell("""import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, Ridge

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(".."))
from src.data import load_hillstrom
from src.learners import XLearner
from src.evaluate import uplift_by_decile

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.size"] = 10
os.makedirs("../outputs", exist_ok=True)
"""))

# Step 1: Quadrant Theory & Mapping
cells.append(nbf.v4.new_markdown_cell("""## Step 1 & 2: The 4-Quadrant Causal Segmentation

In causal inference, the customer population is divided into four latent behavioral archetypes:

| Quadrant Archetype | Potential Outcomes $(Y(0), Y(1))$ | True Uplift $\\tau = Y(1) - Y(0)$ | Optimal Business Action |
|---|---|---|---|
| **Persuadables** | $(0, 1)$ | $+1$ | **Target (Primary Value Driver)** |
| **Sure Things** | $(1, 1)$ | $0$ | **Do Not Target (Wasted Budget)** |
| **Lost Causes** | $(0, 0)$ | $0$ | **Do Not Target (Zero Conversion)** |
| **Sleeping Dogs** | $(1, 0)$ | $-1$ | **DO NOT CONTACT (Active Destruction)** |

We train an X-Learner to estimate:
1. Baseline Control Outcome: $\\hat{\\mu}_0(X) = \\mathbb{P}(Y=1 \\mid X, W=0)$
2. Incremental Uplift: $\\hat{\\tau}(X) = \\mathbb{P}(Y=1 \\mid X, W=1) - \\mathbb{P}(Y=1 \\mid X, W=0)$
"""))

cells.append(nbf.v4.new_code_cell("""# Load full 2-arm data
X, y, w, df = load_hillstrom(
    data_dir="../data",
    subset_arms=["Womens E-Mail", "No E-Mail"],
    encode_categoricals=True,
    return_X_y_w=True,
    outcome_col="visit",
)

# Fit X-Learner
x_learner = XLearner(
    base_estimator=LogisticRegression(max_iter=1000, random_state=42),
    effect_estimator=Ridge(alpha=1.0, random_state=42),
    propensity_estimator=LogisticRegression(max_iter=1000, random_state=42),
    is_classification=True,
)
x_learner.fit(X, y, w)

tau_pred = x_learner.predict_uplift(X)
mu0_pred = x_learner.mu_0.predict_proba(X)[:, 1] if hasattr(x_learner.mu_0, "predict_proba") else x_learner.mu_0.predict(X)

# Assign Quadrants based on thresholds
median_mu0 = np.median(mu0_pred)

def assign_quadrant(row):
    tau, mu0 = row["tau"], row["mu0"]
    if tau < -0.01:
        return "Sleeping Dogs"
    elif tau >= 0.04:
        return "Persuadables"
    elif mu0 >= median_mu0:
        return "Sure Things"
    else:
        return "Lost Causes"

quad_df = pd.DataFrame({"tau": tau_pred, "mu0": mu0_pred})
quad_df["quadrant"] = quad_df.apply(assign_quadrant, axis=1)

print("Customer Distribution across Estimated Quadrants:")
print(quad_df["quadrant"].value_counts(normalize=True).to_frame("Proportion").to_markdown(floatfmt=".2%"))
"""))

cells.append(nbf.v4.new_code_cell("""# Visualize the 4 Quadrants
plt.figure(figsize=(9, 6), dpi=150)
palette = {
    "Persuadables": "#059669",
    "Sure Things": "#2563EB",
    "Lost Causes": "#94A3B8",
    "Sleeping Dogs": "#DC2626",
}

sns.scatterplot(
    data=quad_df.sample(n=3000, random_state=42),
    x="mu0",
    y="tau",
    hue="quadrant",
    palette=palette,
    alpha=0.6,
    s=25,
)

plt.axhline(0, color="gray", linestyle="--", alpha=0.6)
plt.axvline(median_mu0, color="gray", linestyle=":", alpha=0.6)
plt.title("4-Quadrant Causal Segmentation Map", fontsize=13, fontweight="bold", pad=12)
plt.xlabel("Baseline Organic Propensity $\\hat{\\mu}_0(X)$", fontsize=11, labelpad=8)
plt.ylabel("Estimated Incremental Uplift $\\hat{\\tau}(X)$", fontsize=11, labelpad=8)
plt.legend(frameon=True, facecolor="white", title="Quadrant")
plt.tight_layout()
plt.savefig("../outputs/act4_quadrant_map.png", bbox_inches="tight", dpi=150)
plt.show()
"""))

# Step 3: Commercial Payoff Simulation
cells.append(nbf.v4.new_markdown_cell("""## Step 3: Commercial Financial Payoff Simulation

Let:
- $N$ = Total Targetable Customers ($N = 42,693$)
- $c$ = Cost to send an email / marketing contact ($c = \\$0.15$ per customer)
- $v$ = Expected net revenue per incremental visit ($v = \\$12.50$)

For any targeting policy selecting top fraction $f$:
$$\\text{Net Profit}(f) = \\left( \\text{Incremental Visits}(f) \\cdot v \\right) - \\left( N \\cdot f \\cdot c \\right)$$

We compare **Uplift-Guided Policy (X-Learner)** vs **Naive Response Policy** across budgets from 0% to 100% targeting.
"""))

cells.append(nbf.v4.new_code_cell("""# Fit Naive Response Model on Treated Arm
resp_model = LogisticRegression(max_iter=1000, random_state=42)
resp_model.fit(X[w == 1], y[w == 1])
resp_scores = resp_model.predict_proba(X)[:, 1]

# Parameters
c = 0.15   # $0.15 cost per email contact
v = 12.50  # $12.50 net value per incremental visit
N = len(df)

fractions = np.linspace(0.05, 1.0, 20)
profit_uplift = []
profit_response = []
profit_random = []

for f in fractions:
    k = int(f * N)
    
    # Uplift Policy
    order_up = np.argsort(-tau_pred)[:k]
    w_up = w[order_up]
    y_up = y[order_up]
    r_t_up = y_up[w_up == 1].mean() if (w_up == 1).sum() > 0 else 0
    r_c_up = y_up[w_up == 0].mean() if (w_up == 0).sum() > 0 else 0
    inc_visits_up = (r_t_up - r_c_up) * k
    profit_up = (inc_visits_up * v) - (k * c)
    profit_uplift.append(profit_up)
    
    # Response Policy
    order_resp = np.argsort(-resp_scores)[:k]
    w_resp = w[order_resp]
    y_resp = y[order_resp]
    r_t_resp = y_resp[w_resp == 1].mean() if (w_resp == 1).sum() > 0 else 0
    r_c_resp = y_resp[w_resp == 0].mean() if (w_resp == 0).sum() > 0 else 0
    inc_visits_resp = (r_t_resp - r_c_resp) * k
    profit_resp = (inc_visits_resp * v) - (k * c)
    profit_response.append(profit_resp)
    
    # Random Policy
    ate_all = y[w == 1].mean() - y[w == 0].mean()
    profit_rand = (ate_all * k * v) - (k * c)
    profit_random.append(profit_rand)

sim_df = pd.DataFrame({
    "Targeted Fraction": fractions,
    "Targeted Customers": [int(f * N) for f in fractions],
    "Uplift Policy Profit ($)": profit_uplift,
    "Response Policy Profit ($)": profit_response,
    "Random Policy Profit ($)": profit_random,
    "Uplift Value-Add over Response ($)": np.array(profit_uplift) - np.array(profit_response),
})

print("Commercial Campaign Profit Simulation:")
print(sim_df.iloc[::2].to_markdown(index=False, floatfmt=".2f"))
"""))

cells.append(nbf.v4.new_code_cell("""# Plot Commercial Profit Curves
plt.figure(figsize=(10, 5.5), dpi=150)

plt.plot(fractions, profit_uplift, marker="o", linewidth=2.5, color="#059669", label="Uplift-Guided Targeting (X-Learner)")
plt.plot(fractions, profit_response, marker="s", linewidth=2.2, color="#DC2626", label="Naive Response Targeting")
plt.plot(fractions, profit_random, linestyle="--", linewidth=1.8, color="#64748B", label="Random Targeting")

# Highlight peak profit
max_up_idx = np.argmax(profit_uplift)
best_f = fractions[max_up_idx]
best_profit = profit_uplift[max_up_idx]
plt.scatter([best_f], [best_profit], color="#059669", s=120, zorder=5)
plt.annotate(
    f"Max Profit: ${best_profit:,.0f}\\n(Target Top {best_f:.0%})",
    (best_f, best_profit),
    xytext=(best_f + 0.05, best_profit - 1500),
    arrowprops=dict(facecolor="#059669", arrowstyle="->", lw=1.5),
    fontweight="bold",
)

plt.title("Commercial Financial Payoff: Net Campaign Profit vs. Audience Size", fontsize=13, fontweight="bold", pad=12)
plt.xlabel("Audience Targeted Fraction", fontsize=11, labelpad=8)
plt.ylabel("Net Profit ($)", fontsize=11, labelpad=8)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(frameon=True, facecolor="white")
plt.tight_layout()
plt.savefig("../outputs/act4_commercial_profit.png", bbox_inches="tight", dpi=150)
plt.show()
"""))

# Step 4: 3-Arm Hillstrom Multi-Campaign Contrast
cells.append(nbf.v4.new_markdown_cell("""## Step 4: 3-Arm Multi-Campaign Contrast (Mens vs. Womens E-Mail)

We bring back the full 3-arm Hillstrom dataset (64,000 customers) to evaluate heterogeneous campaign affinity:
- How does `Mens E-Mail` perform relative to `Womens E-Mail` when conditioned on customer merchandise purchase history (`mens` vs `womens` merchandise buyers)?
"""))

cells.append(nbf.v4.new_code_cell("""df_3arm = load_hillstrom(data_dir="../data", subset_arms=None, encode_categoricals=False)

# Breakdown visit rates by historical buyer segment across the 3 arms
history_affinity = df_3arm.groupby(["mens", "womens", "segment"])["visit"].agg(
    n_customers="count",
    visit_rate="mean",
).reset_index()

print("3-Arm Empirical Visit Rates by Historical Purchase Category:")
print(history_affinity.to_markdown(index=False, floatfmt=".4f"))
"""))

cells.append(nbf.v4.new_code_cell("""# Compute Differential Incremental Lift (Mens Email vs Womens Email relative to Control)
pivot_rates = history_affinity.pivot(index=["mens", "womens"], columns="segment", values="visit_rate")
pivot_rates["Lift (Womens vs Control)"] = pivot_rates["Womens E-Mail"] - pivot_rates["No E-Mail"]
pivot_rates["Lift (Mens vs Control)"] = pivot_rates["Mens E-Mail"] - pivot_rates["No E-Mail"]
pivot_rates["Mens Advantage over Womens"] = pivot_rates["Lift (Mens vs Control)"] - pivot_rates["Lift (Womens vs Control)"]

print("\\nCampaign Category-Match Affinity Matrix:")
print(pivot_rates[["Lift (Womens vs Control)", "Lift (Mens vs Control)", "Mens Advantage over Womens"]].to_markdown(floatfmt=".4%"))
"""))

# Step 5: Understanding-Gate Questions
cells.append(nbf.v4.new_markdown_cell("""## Understanding-Gate Questions & Answers for Act 4

### Question: Sleeping dogs are the counter-intuitive quadrant. Give a concrete, plausible example of a real customer who would be one, and explain the mechanism that makes contact backfire.
**Answer**:
A classic, concrete example of a **Sleeping Dog** is an **inactive subscription or auto-renew customer** (e.g. an SaaS software subscription, gym membership, or recurring delivery service).

**The Causal Backfire Mechanism**:
1. **Under Control ($W=0$)**: The customer is passively enrolled with automatic monthly card billing. They rarely log in, but they do not actively cancel or churn because the service is out-of-sight and out-of-mind ($Y_i(0) = 1$ retaining revenue).
2. **Under Treatment ($W=1$)**: The company sends a re-engagement email or marketing notification ("Check out what is new!" or "Confirm your account preferences"). 
3. **The Outcome**: The marketing message reminds the customer that they are paying for a service they do not actively use. Prompted by the email, the customer visits the account settings and **cancels their recurring billing immediately** ($Y_i(1) = 0$).

Thus, the treatment directly causes the churn ($\tau_i = 0 - 1 = -1$). Contacting this customer actively destroys customer lifetime value. Uplift modeling successfully detects and suppresses these customers by assigning them $\hat{\tau} < 0$.
"""))

nb.cells = cells

os.makedirs("notebooks", exist_ok=True)
output_path = "notebooks/act4_commercial_targeting.ipynb"
with open(output_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Generated {output_path} successfully.")
