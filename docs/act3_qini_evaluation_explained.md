# Act 3 Explained: How to Score and Evaluate Causal Models
## *Why Standard Machine Learning Metrics Fail for Marketing Incrementality*

---

## 1. Executive Summary / The Big Idea

When data science teams evaluate a machine learning model, they almost always report metrics like **Accuracy**, **ROC-AUC**, **F1-Score**, or **Log-Loss**.

In traditional marketing, this makes sense: you know whether a customer clicked or didn't click (0 or 1), so you can easily check if your model guessed correctly.

**In Causal and Uplift Modeling, all standard machine learning metrics are completely useless.**

Why? Because **true individual incrementality cannot be observed for any single person**:
- If Alice gets an email and visits the website, her observed outcome is `1`.
- But did she visit *because of the email*, or *would she have visited anyway*?
- For Alice alone, the true lift $Y(\text{Email}) - Y(\text{No Email})$ is unobservable because we never see her alternative universe.

If you cannot calculate true lift for single individuals, how can a CMO know if their Uplift Model is actually working before risking millions in ad spend?

**The Solution**: We evaluate models at the **cohort / group level** using **Qini Curves** and **Uplift Curves**. 

Act 3 proves this evaluation framework on a pristine holdout test set of 17,078 customers.

---

## 2. Jargon Buster: Marketing-Friendly Definitions

| Technical Term | Simple Marketing Translation |
|---|---|
| **Fundamental Problem of Causal Inference** | You can never observe both the "treated" and "untreated" outcomes for the same customer at the same time. |
| **Qini Curve** | A marketing cumulative gains chart. It shows how many *extra incremental conversions* you generate as you expand your campaign from the top 1% of your audience to 100%. |
| **Random Baseline** | The straight line connecting 0 to total campaign lift. It represents what happens if you select customers out of a hat (zero targeting intelligence). |
| **Qini Score (Area under Qini Curve)** | A single grade/score measuring targeting efficiency. The higher above the random baseline your curve bends, the more profitable your model is. |
| **Group-Size Correction** | A mathematical adjustment ensuring that if 52% of a bucket got the email and 48% were in holdout, the lift calculation isn't distorted by the uneven headcounts. |
| **Inverted / Anti-Learner** | A sanity-check model deliberately designed to target the worst customers first (delivers a negative Qini score). |

---

## 3. Step-by-Step Walkthrough of the Code & Workflow

```
[Step 1: 60/40 Train/Test Holdout Split]
               │
               ▼
[Step 2: Train All Models on 60% & Score Fresh 40% Holdout]
               │
               ▼
[Step 3: Construct Group-Size Corrected Qini Curves]
               │
               ▼
[Step 4: Calculate Qini Coefficients & Plot Performance]
               │
               ▼
[Step 5: Top 10% Decile Lift Comparison]
               │
               ▼
[Step 6: Understanding-Gate Synthesis]
```

---

### Step 1 & 2: Rigorous Holdout Experiment Setup

To ensure total scientific honesty, the notebook divides all 42,693 customers:
- **Training Set (60% = 25,615 customers)**: Used exclusively to train the models.
- **Holdout Test Set (40% = 17,078 customers)**: A completely untouched vault used exclusively for evaluation.

Five distinct targeting strategies were scored on the holdout set:
1. **X-Learner** (Two-stage counterfactual imputation with propensity weighting)
2. **T-Learner** (Two separate models)
3. **S-Learner** (Single model with treatment flag)
4. **Naive Response Model** (Predicts conversion probability)
5. **Inverted Model** (Anti-targeting: deliberately targets lowest predicted lift first)

---

### Step 3 & 4: How the Qini Curve is Built

Imagine sorting your entire 17,078 holdout customer list from highest predicted lift to lowest predicted lift.

Now, sweep a cutoff line $k$ from 0% to 100% of the audience:
1. Count how many treated customers are in the top $k$ ($N_T(k)$) and how many total treated visits occurred ($Y_T(k)$).
2. Count how many control customers are in the top $k$ ($N_C(k)$) and how many control visits occurred ($Y_C(k)$).
3. Compute the **cumulative incremental gain**:
   $$Q(k) = Y_T(k) - Y_C(k) \cdot \left( \frac{N_T(k)}{N_C(k)} \right)$$

- If your model is smart, the curve shoots straight up in the first 10% to 30% of the audience because it captures all the **Persuadables**.
- As you move past the Persuadables into **Sure Things** and **Lost Causes**, the curve flattens out.
- The total area between your model's curve and the diagonal random baseline is your **Qini Score**.

---

### The Empirical Results: Model Leaderboard

Evaluated on 17,078 unseen holdout customers (60/40 train/test split):

| Model | Qini Coefficient Score | Model Performance Summary |
|:---|:---:|:---|
| **1. T-Learner** | **+70.84** | **Champion.** Highest area over the random baseline on this holdout. |
| **2. X-Learner** | **+65.80** | **Runner-up.** Tracks the T-Learner closely (rankings correlate 0.96); a few points behind. |
| **3. Naive Response Model** | **+30.24** | **Weak.** Better than nothing, but wastes budget on organic shoppers (Sure Things). |
| **4. S-Learner** | **+10.97** | **Near-useless.** Regularization shrinkage flattened its scores; barely beats random. |
| **5. Random Baseline** | **0.00** | **Baseline.** Represents picking names out of a hat. |
| **6. Inverted Anti-Model** | **-65.67** | **Destructive.** Built as $-\hat{\tau}_{\text{X-Learner}}$, so it mirrors the X-Learner's +65.80. Targets the worst customers first; worse than random. |

```
Visual Representation of the Qini Curves:

Cumulative
Incremental
Visits
  │
     │                                     ╭─────── T-Learner   (+70.8)
 +60 │                              ╭──────╯╭────── X-Learner   (+65.8)
     │                       ╭──────╯ ╭─────╯
 +30 │                ╭──────╯ ╭──────╯      ╭────── Naive Resp. (+30.2)
     │         ╭──────╯ ╭──────╯      ╭──────╯
     │  ╭──────╯ ╭──────────────────────────────── S-Learner   (+11.0)
   0 │──────────────────────────────────────────── Random         (0.0)
     │  ╲──────────────────────────────────
 -60 │          ╲─────────────────────────────────  Inverted    (-65.7)
     └──────┴────────┴────────┴────────┴────────────
          20%      40%      60%      80%     100%
                  Audience Contacted (%)
```

**Read this carefully:** the T-Learner and X-Learner are close enough that on a different random split their order could flip. What is stable is the tier structure: the two causal learners (T, X) clearly beat the naive response model, which clearly beats the near-random S-Learner, and the inverted model sits well below zero.

---

### Step 5: What Happens in the Top 10% of Customers?

If a marketing director only has budget to email the top 10% (~1,708 customers in the holdout test set), here is what each model actually delivered:

| Targeting Strategy (Top 10%) | Treated Visit Rate | Control Visit Rate | **Incremental Lift ($\Delta$)** | **Extra Incremental Visits** |
|---|:---:|:---:|:---:|:---:|
| **Naive Response Model** | 26.61% | 18.85% | **+7.76%** | **132.5** |
| **X-Learner** | 17.16% | 10.08% | **+7.08%** | **120.9** |
| **S-Learner** | 26.12% | 19.61% | **+6.52%** | **111.3** |
| **T-Learner** | 20.05% | 13.69% | **+6.36%** | **108.6** |
| **Inverted Anti-Model** | 14.02% | 10.14% | **+3.88%** | **66.3** |

#### Key Takeaway (and it is not the obvious one):
The model that **wins the full Qini curve (T-Learner) captures the *least* incremental lift in the top 10%** of any non-inverted model here, and the **naive response model captures the *most*** despite ranking third overall. This is not a contradiction:

- The **Qini coefficient integrates over the whole curve** (0% to 100% contacted). The T-Learner wins because it ranks the *entire* list well, not because it packs the single best segment up top.
- The **top-10% lift metric rewards whatever model concentrates high-*baseline*-visit customers first.** The naive response model does exactly that, its top decile has a 26.61% treated rate because those people were always likely to visit. Its lift looks large, but a big chunk of those "incremental" visits would have happened anyway.
- The top decile here is only ~1,708 customers, so these numbers carry real sampling noise.

**Practical rule:** if you will only ever contact a tiny top slice, validate directly on that slice. If your budget varies or you target broadly, the Qini coefficient is the better single number. Do not assume the Qini champion is also the best top-decile picker.

---

## 4. Why Traditional Machine Learning Metrics Fail

| Traditional Metric | Why It Fails for Causal / Incrementality Modeling |
|---|---|
| **Accuracy** | Requires knowing the true label for each row. But true individual lift $Y(1) - Y(0)$ is never observed for any single row. |
| **ROC-AUC** | Evaluates whether you can separate buyers from non-buyers. It gives a high score to models that find "Sure Things" (organic buyers), which is the exact opposite of what marketing needs. |
| **Log-Loss / Cross-Entropy** | Measures prediction error against observed clicks/purchases, rewarding models that predict high baseline conversion rather than responsiveness to marketing. |
| **Mean Squared Error (MSE)** | Same issue: penalizes models if a customer was predicted to have low lift but bought organically anyway. |

---

## 5. Answers to the Core Understanding-Gate Questions

### Q1: Why are standard machine learning metrics (Accuracy, ROC-AUC, F1, Log-Loss) unsuited for causal incrementality models?
**Marketing Answer:**
Because standard machine learning metrics require an observable "ground truth" target for every individual customer in your spreadsheet. In marketing uplift, the ground truth we care about is the *difference* between two parallel universes for that customer ($Y_i(1) - Y_i(0)$). 

Because each customer only lived in one universe, the individual label is mathematically unobservable. Standard metrics mistake organic customer behavior for campaign success.

---

### Q2: What does a positive Qini score indicate about a marketing campaign policy?
**Marketing Answer:**
A positive Qini score proves that your targeting model successfully concentrates **Persuadable customers** at the front of your campaign list. 

It means that by contacting the top 20% or 30% of your audience, you capture a significantly higher percentage of the campaign's total potential incremental profit than if you had contacted customers at random or using a naive response model.

---

### Q3: What is the purpose of testing an Inverted / Anti-Learner model?
**Marketing Answer:**
It serves as the ultimate scientific sanity check (negative control). 

An inverted model deliberately targets the customers predicted to have the lowest incremental lift first. Here it was built as the exact negation of the X-Learner's scores ($\hat{\tau}_{\text{inverted}} = -\hat{\tau}_{\text{X-Learner}}$), so it should produce a **near mirror-image negative Qini score**, and it does: **-65.67**, almost the exact negative of the X-Learner's **+65.80**. If an inverted model produced a positive score, it would prove your evaluation code was flawed.

---

## 6. Actionable Takeaways for Marketing Analytics Teams

1. **Adopt the Qini Coefficient and Qini Curve as your primary metric for marketing campaign models.**
2. **Never approve an ad targeting model based on ROC-AUC alone.** High AUC simply means the model found your existing loyal customers.
3. **Use Qini Curves to find the "point of diminishing returns"**—the exact cutoff where adding more marketing spend yields zero incremental return.

---

## 7. Deep-Dive Conceptual & Technical Questions Answered

### Question 1: A classifier can be graded row by row — was this specific prediction right or wrong? Why can't an uplift model be graded that way for any individual customer? What would you need to observe, that you can never observe, to do it row by row?

#### The Short Answer:
A standard classifier predicts an **observable factual label** ($y_i \in \{0, 1\}$) that exists in your dataset for every single row. An uplift model predicts a **causal difference between two parallel universes** ($\tau_i = Y_i(1) - Y_i(0)$) for that same individual. Because no single customer can simultaneously receive the marketing email and not receive the email at the exact same point in time, one of those two outcomes is forever counterfactual and unobservable.

#### Detailed Explanation:
1. **How standard classifiers are graded row by row:**
   In standard supervised machine learning (e.g., predicting website visits or churn), every customer row $i$ in your test set has an observed ground-truth outcome:
   $$y_i \in \{0, 1\}$$
   If the classifier predicts $\hat{y}_i = 0.85$ (or Class 1), and the customer visits ($y_i = 1$), you can evaluate that exact prediction:
   - It is a **True Positive**.
   - You can compute the exact loss $\mathcal{L}(\hat{y}_i, y_i)$ (such as binary cross-entropy or 0-1 error) for that single row.
   - You can sum these row-level errors across the dataset to build a confusion matrix, compute precision, recall, accuracy, and ROC-AUC.

2. **Why uplift models cannot be graded row by row:**
   Uplift modeling does not predict whether a customer will visit ($Y_i$); it predicts the **Individual Treatment Effect (ITE)**:
   $$\tau_i = Y_i(1) - Y_i(0)$$
   where:
   - $Y_i(1)$ is the potential outcome if customer $i$ is treated (sent an email).
   - $Y_i(0)$ is the potential outcome if customer $i$ is control (left uncontacted).

   Notice what the true causal target $\tau_i$ actually is:
   - If Alice visits when emailed ($Y_i(1)=1$) and would not have visited if ignored ($Y_i(0)=0$), her true lift is $\tau_i = 1 - 0 = +1$ (**Persuadable**).
   - If Bob visits when emailed ($Y_i(1)=1$) and would have visited anyway without an email ($Y_i(0)=1$), his true lift is $\tau_i = 1 - 1 = 0$ (**Sure Thing**).
   - If Charlie never visits in either scenario, his true lift is $\tau_i = 0 - 0 = 0$ (**Lost Cause**).
   - If Dana visits without an email ($Y_i(0)=1$) but unsubscribes/does not visit when annoyed by the email ($Y_i(1)=0$), her true lift is $\tau_i = 0 - 1 = -1$ (**Sleeping Dog**).

3. **What you would need to observe (and why it is impossible):**
   To grade an uplift prediction row by row, you would need to observe **both potential outcomes $Y_i(1)$ and $Y_i(0)$ simultaneously for the exact same customer under identical initial conditions**.
   
   This is mathematically and physically impossible. In the real world, customer $i$ is assigned either to treatment ($W_i = 1$) or control ($W_i = 0$). The observed outcome is strictly:
   $$Y_i = W_i \cdot Y_i(1) + (1 - W_i) \cdot Y_i(0)$$
   Whichever branch was not assigned is the **unobservable counterfactual**. 
   
   If Alice received an email and visited the site ($W_i = 1, Y_i = 1$), we have no way of knowing whether she was a Persuadable ($\tau_i = +1$) or a Sure Thing ($\tau_i = 0$), because we can never observe her counterfactual universe $Y_i(0)$. 

Because the ground-truth label $\tau_i$ does not exist in any row of the data, **individual row-level error metrics (Confusion Matrix, MSE, Log-Loss, ROC-AUC) are structurally impossible for causal models**. Uplift can only ever be measured at the **cohort / group level**, by comparing the average conversion rate of a treated group against a statistically equivalent control group.

---

### Question 2: The Qini curve corrects for treated and control group sizes not being equal at each cutoff. If you skipped that correction and just compared raw counts, what kind of wrong conclusion could you draw? Invent a concrete scenario where uneven group sizes make a bad model look artificially good, or a good model look bad.

#### The Short Answer:
If you skip the group-size correction and simply calculate raw count differences ($Y_T(k) - Y_C(k)$), you are **conflating sample size disparity with marketing effectiveness**. If treated units outnumber control units in a decile, raw treated conversions will automatically exceed control conversions simply because there are more people in that bucket—even if the campaign had zero effect. The scaling factor $\frac{N_T(k)}{N_C(k)}$ corrects for this by estimating what the treated customers *would have done* had they converted at the control rate.

#### Detailed Explanation:
The formula for the cumulative incremental gain at cutoff $k$ is:
$$Q(k) = Y_T(k) - Y_C(k) \cdot \left( \frac{N_T(k)}{N_C(k)} \right)$$
where:
- $N_T(k)$ and $N_C(k)$ are the counts of treated and control customers in the top $k$.
- $Y_T(k)$ and $Y_C(k)$ are the counts of treated and control conversions in the top $k$.

Notice the role of the correction ratio $\frac{N_T(k)}{N_C(k)}$:
- The baseline conversion rate of the control cohort in that slice is $\hat{p}_C(k) = \frac{Y_C(k)}{N_C(k)}$.
- Therefore, the term $Y_C(k) \cdot \left(\frac{N_T(k)}{N_C(k)}\right) = N_T(k) \cdot \hat{p}_C(k)$ represents the **expected counterfactual conversions** of the $N_T(k)$ treated customers if they had never been contacted.
- Subtracting this counterfactual baseline from $Y_T(k)$ gives the true apples-to-apples incremental gain.

If you omit the ratio and compute the raw difference:
$$\text{Raw Difference} = Y_T(k) - Y_C(k)$$

---

#### Concrete Scenario A: A Completely Useless Model Looks Artificially Amazing
Suppose a retail campaign has an unequal treatment/control split (e.g., an 80/20 rollout), or a model ranks a cohort such that in the top 1,000 customers:
- **Treated count ($N_T$):** 800 customers
- **Control count ($N_C$):** 200 customers

Now assume the marketing email has **zero incremental impact** (it is a complete dud):
- Both groups convert at an identical baseline rate of **10%**:
  - Treated conversions: $Y_T = 800 \times 10\% = \mathbf{80}$
  - Control conversions: $Y_C = 200 \times 10\% = \mathbf{20}$
  - True incremental lift: $10\% - 10\% = \mathbf{0\%}$

**1. If you skip the correction (Raw Counts):**
$$\text{Raw Gain} = Y_T - Y_C = 80 - 20 = \mathbf{+60} \text{ visits}$$
> **The Wrong Conclusion:** The marketing director looks at this chart and falsely celebrates: *"Our targeting model generated 60 incremental visits in our top segment!"* In reality, the campaign generated **zero** extra visits; the +60 was purely an artifact of having 4x more treated customers in the sample.

**2. With the Qini group-size correction:**
$$Q(k) = 80 - 20 \cdot \left(\frac{800}{200}\right) = 80 - 20 \cdot (4) = 80 - 80 = \mathbf{0}$$
> **The Correct Conclusion:** The Qini curve correctly shows **0.0 incremental gain**, accurately revealing that the model and campaign produced zero lift.

---

#### Concrete Scenario B: A Highly Effective Model Looks Artificially Negative
Now suppose the opposite imbalance occurs in the top cutoff of 1,000 customers (e.g., due to local sampling variation or an arm imbalance):
- **Treated count ($N_T$):** 400 customers
- **Control count ($N_C$):** 600 customers

Suppose the email is **extremely effective**:
- Treated visit rate: **20%** $\implies Y_T = 400 \times 20\% = \mathbf{80}$ visits
- Control visit rate: **15%** $\implies Y_C = 600 \times 15\% = \mathbf{90}$ visits
- True incremental lift: $20\% - 15\% = \mathbf{+5\%}$ (a strong, profitable campaign)

**1. If you skip the correction (Raw Counts):**
$$\text{Raw Gain} = Y_T - Y_C = 80 - 90 = \mathbf{-10} \text{ visits}$$
> **The Wrong Conclusion:** The analytics team panics: *"Our email campaign caused 10 fewer visits—the model is actively harming the business!"* A winning campaign is killed because the raw count ignored the fact that there were 200 extra control customers generating organic visits.

**2. With the Qini group-size correction:**
$$Q(k) = 80 - 90 \cdot \left(\frac{400}{600}\right) = 80 - 90 \cdot \left(\frac{2}{3}\right) = 80 - 60 = \mathbf{+20} \text{ incremental visits}$$
> **The Correct Conclusion:** The Qini curve reveals the truth: treating those 400 customers created **+20 net incremental visits** above their counterfactual baseline ($400 \times 15\% = 60$).

---

### Question 3: The inverted model scored Qini = −65.7. In plain business terms, what does a negative Qini coefficient actually mean is happening if you used that model to pick who to email?

#### The Short Answer:
In plain business terms, a negative Qini score (such as $Q = -65.7$ on the Hillstrom holdout set) means the model is **actively anti-targeting: it performs significantly worse than drawing customer names out of a hat**. If a marketing team deployed this model under a fixed budget, they would burn cash marketing to people who don't care or would have visited anyway, while deliberately hiding the most profitable, responsive customers at the very back of the line where they never get contacted.

#### Detailed Business Breakdown:

1. **What the Baseline ($Q = 0$) Represents:**
   A Qini score of **0.0** is the random baseline. It represents what happens when a marketing team has zero predictive intelligence and simply selects customers at random. A random selection yields a steady, proportional return equal to the average campaign lift.

2. **What $Q = -65.7$ Means Mechanistically:**
   The inverted model was constructed by deliberately taking the negative of the predicted uplift scores ($\hat{\tau}_{\text{inverted}} = -\hat{\tau}$). As a result:
   - **Top of the List (Contacted First):** Populated with the lowest-lift customers. In retail marketing, this means:
     - **Lost Causes:** Disengaged users who will not visit or buy regardless of whether you email them.
     - **Sure Things:** Organic brand loyalists who visit anyway, wasting marketing spend.
     - **Sleeping Dogs (if present):** Annoyed customers who might unsubscribe or react negatively to marketing communications.
   - **Bottom of the List (Contacted Last):** The true **Persuadables**—the high-incrementality customers whose purchase decision genuinely hinges on receiving an email—are pushed down to the 80th–100th percentiles.

3. **The Financial and Commercial Consequences of Deploying This Model:**
   - **Massive Budget Waste & Depressed ROI:** If marketing has budget to contact only the top 10% or 20% of the customer base, this model directs 100% of that budget toward the least responsive customers. As observed in Step 5 of the holdout evaluation, the Inverted Model captured only **+3.88% lift (66.3 incremental visits)** in the top decile, compared to **+7.08% (120.9 visits)** from the X-Learner and **+7.76% (132.5 visits)** from the best top-decile picker.
   - **Worse than Random Selection:** Because the Qini curve drops *below* the random baseline diagonal, targeting the top 20% or 30% with this model delivers **fewer incremental visits and lower revenue than picking customers with a random number generator**.
   - **Severe Opportunity Cost:** Every dollar spent emailing a customer who was going to visit anyway is a dollar withheld from a customer who needed an incentive to return to the store.

4. **Why Testing an Inverted Model is Invaluable for Data Science Teams:**
   The Inverted Model serves as a **negative control (sanity check)**. If an evaluation metric can be fooled by noise or baseline conversion rates, an inverted model might accidentally score positive. The fact that the inverted model achieves an exact, deep negative score ($Q = -65.7$) validates that the Qini evaluation harness is mathematically sound, highly sensitive, and genuinely measures causal incrementality.

