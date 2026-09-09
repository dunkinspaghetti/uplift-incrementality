# Act 4 Explained: Commercial Targeting and Net Profit Optimization
## *From Statistical Scores to Real-World Dollars: The 4 Customer Types and Profit Curves*

---

## 1. Executive Summary / The Big Idea

Acts 1, 2, and 3 built causal uplift models (the **T-Learner** and **X-Learner**, which rank customers almost identically here) and measured them with **Qini Curves**. This act uses the X-Learner's per-customer uplift $\hat{\tau}$ and baseline propensity $\hat{\mu}_0$ to drive the segmentation and profit simulation.

Now comes the ultimate business question: **How does this actually increase the company's bottom-line net profit?**

Act 4 bridges data science and marketing economics in three concrete ways:
1. **The Four Customer Archetypes**: Mapping your entire customer database into a 2x2 grid (Persuadables, Sure Things, Lost Causes, Sleeping Dogs).
2. **Financial Campaign Simulation**: Simulating a live marketing campaign with real contact costs ($0.15 per email) and real revenue value ($12.50 per visit) to calculate exact dollar profit.
3. **Multi-Campaign Merchandise Matching**: Testing how tailoring campaign creative (Men's vs. Women's merchandise) to customer purchase history creates an additional surge in incremental profit.

**The Headline Financial Result**:
At a tight budget, uplift targeting roughly **triples** the profit of response targeting. Emailing the top 5% of customers (2,134 people), the **Uplift Policy nets $1,990.52** versus **$642.03 for traditional response targeting**, from the identical spend, a **3.1x profit multiple**. In absolute dollars the gap peaks in the mid-range (**+$4,804 at 55% targeted**) and closes to near zero as the campaign approaches a blanket send.

---

## 2. Jargon Buster: Marketing-Friendly Definitions

| Technical Term | Simple Marketing Translation |
|---|---|
| **The 4 Customer Quadrants** | A strategic 2x2 matrix segmenting customers by (1) their baseline buying likelihood vs. (2) their responsiveness to marketing. |
| **Persuadables** | Customers who buy **only if contacted**. Marketing creates 100% of their value. **Target these always.** |
| **Sure Things** | Customers who will buy **whether contacted or not**. Marketing spend on them is 100% wasted budget. **Withhold campaigns from these.** |
| **Lost Causes** | Customers who will **never buy**, even if sent 100 emails. Marketing spend on them is wasted. **Do not contact.** |
| **Sleeping Dogs (Do-Not-Disturb)** | Customers who are happy if left alone, but will **unsubscribe, churn, or complain if contacted**. Marketing actively destroys value. **Never contact.** |
| **Unit Contact Cost ($c$)** | The cost to deliver one marketing touch (e.g., $0.15 for creative, agency, and delivery fees). |
| **Value per Conversion ($v$)** | The average gross profit generated when a customer visits/converts (e.g., $12.50). |
| **Net Campaign Profit** | `(Incremental Conversions × Value) - (Total Customers Contacted × Contact Cost)`. |
| **Merchandise Affinity** | Sending the right product category (e.g., Menswear vs. Womenswear) to the customer based on what they bought in the past. |

---

## 3. The 4 Customer Archetypes (The 2x2 Matrix)

By combining an estimate of organic buying probability ($\hat{\mu}_0$) with incremental uplift ($\hat{\tau}$), every customer in your database falls into one of four buckets:

```
                      High Incremental Lift (τ > 0)
                                    ▲
                                    │
                PERSUADABLES         │         PERSUADABLES
            (Lower Organic Base)     │      (High Organic Base)
              [54.8% of List]        │        [Target These!]
                                    │
    ◄────────────────────────────────┼────────────────────────────────►
    Low Organic Probability          │          High Organic Probability
    (μ0 < Median)                    │          (μ0 >= Median)
                                    │
                LOST CAUSES          │          SURE THINGS
              [23.9% of List]        │        [19.9% of List]
             [Do Not Target]         │        [Do Not Target]
                                    │
                                    ▼
                       Negative / Zero Lift (τ <= 0)
                            [SLEEPING DOGS: 1.39%]
                           [Actively Destructive]
```

### Breakdown of the 42,693 Customers:
1. **Persuadables (54.84% / 23,413 customers)**: Customers who generate positive incremental lift ($\tau \ge 4\%$). When emailed, their visit rate jumps significantly.
2. **Lost Causes (23.87% / 10,191 customers)**: Customers with low organic probability and near-zero campaign responsiveness ($\tau \approx 0, \mu_0 < \text{median}$).
3. **Sure Things (19.90% / 8,496 customers)**: Customers with high organic visit probability ($\mu_0 \ge \text{median}$) who show negligible lift from the email ($\tau \approx 0$). They were visiting anyway.
4. **Sleeping Dogs (1.39% / ~594 customers)**: Customers with negative uplift ($\tau < -1\%$). Contacting them actively suppresses conversion. (In email marketing, this is typically 1% to 3%; in high-friction channels like telemarketing or push notifications, this group can reach 5% to 15% of your database!).

---

## 4. The Financial Campaign Simulation

### Campaign Unit Economics:
- **Audience Size**: 42,693 customers
- **Cost per Contact ($c$)**: **$0.15** per customer
- **Gross Profit per Visit ($v$)**: **$12.50** per website visit

The notebook swept the campaign from 5% of the audience to 100% in 20 steps, comparing the **Uplift Policy (X-Learner $\hat{\tau}$ ranking)** against the **Naive Response Policy** and a **Random Policy**:

### Net Profit Across Budget Cutoffs (every other simulated step shown):

| Audience Targeted | Customers Contacted | Uplift Policy Profit | Response Policy Profit | Random Policy Profit | **Uplift minus Response** |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **5% (very tight)** | 2,134 | **$1,990.52** | $642.03 | $886.49 | **+$1,348.49 (3.1x)** |
| **15%** | 6,403 | **$5,662.85** | $4,139.89 | $2,659.89 | **+$1,522.96 (1.4x)** |
| **25%** | 10,673 | **$9,902.12** | $7,778.44 | $4,433.71 | **+$2,123.68** |
| **35%** | 14,942 | **$13,305.14** | $10,662.06 | $6,207.11 | **+$2,643.08** |
| **45%** | 19,211 | **$15,931.97** | $12,164.53 | $7,980.52 | **+$3,767.44** |
| **55%** | 23,481 | **$17,947.07** | $13,143.17 | $9,754.33 | **+$4,803.90 (widest gap)** |
| **65%** | 27,750 | **$18,198.27** | $15,373.26 | $11,527.73 | **+$2,825.01** |
| **75%** | 32,019 | **$18,504.46** | $16,215.48 | $13,301.14 | **+$2,288.98** |
| **85%** | 36,289 | **$18,694.46** | $16,842.74 | $15,074.95 | **+$1,851.72** |
| **95%** | 40,558 | **$18,001.20** | $17,428.56 | $16,848.35 | **+$572.64** |

At a full 100% blanket send every policy contacts everyone, so all three converge to the same **$17,735**.

```
Financial Profit Curves ($ Net Profit vs. Audience %):

$ Net Profit
  │
$18k│                          ╭──────────★─────╮  Uplift Policy (peak ~$18.7k at 85%)
    │                    ╭─────╯      ╭─────────  Response Policy
$14k│              ╭────╯        ╭───╯
    │         ╭───╯          ╭──╯
$10k│      ╭─╯           ╭──╯
    │    ╭╯          ╭──╯          ┈┈┈┈┈┈┈┈┈┈┈┈┈ Random Policy
 $6k│  ╭╯        ╭──╯      ┈┈┈┈┈┈┈┈
    │ ╭╯    ┈┈┈┈┈┈┈┈┈┈┈
 $2k│╭╯┈┈┈┈┈
  $0└──┴───────┴────────┴─────────┴───────────────
     5%      25%      45%       65%      95%
                  Audience Contacted (%)
```

### Why the Uplift Policy Wins (and where):
- **At a tight 5% budget** the Uplift policy contacts only the highest-conviction **Persuadables** and nets **$1,990.52**. The Response policy spends the same money largely on **Sure Things** who visit anyway, and nets only **$642.03**, a 3.1x gap. This is where uplift targeting matters most.
- **The absolute-dollar gap is widest around 55% targeted** (+$4,804): past the tight budget, the Uplift policy keeps adding real Persuadables while the Response policy is already deep into Sure Things and Lost Causes.
- **The peak profit for the Uplift policy is ~$18,700 near 85% targeted**, but that is not a "budget", it is nearly the whole list. It tells you the last ~15% of customers (disproportionately Lost Causes and Sleeping Dogs) are where contact stops paying for itself.
- **As the campaign approaches a blanket send the advantage vanishes**: if you email everyone, ranking is irrelevant.

---

## 5. Multi-Campaign Merchandise Matching (Full 3-Arm Hillstrom Dataset)

Kevin Hillstrom's full dataset contains 3 arms:
1. `Mens E-Mail` (Promotion for Men's clothing)
2. `Womens E-Mail` (Promotion for Women's clothing)
3. `No E-Mail` (Control holdout)

The notebook investigated: **What happens when you match or mismatch the creative message to the customer's purchase history?**

### The Empirical Visit Rates by History Segment:

| Customer Past Purchase History | `Mens E-Mail` Rate | `Womens E-Mail` Rate | `No E-Mail` (Control) Rate | Lift from Mens E-Mail | Lift from Womens E-Mail | **Mens minus Womens Creative** |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Past Women's Buyers Only** (`mens=0, womens=1`) | 16.64% | 16.98% | 9.58% | +7.06% | **+7.40%** | **−0.34%** (roughly equal) |
| **Past Men's Buyers Only** (`mens=1, womens=0`) | **16.90%** | 11.09% | 9.98% | **+6.92%** | +1.11% | **+5.81% for Men's creative** |
| **Both Categories Buyers** (`mens=1, womens=1`) | **31.50%** | 25.17% | 18.05% | **+13.44%** | +7.11% | **+6.33% for Men's creative** |

#### Key Marketing Insights (the real pattern is asymmetric):
1. **Past women's buyers barely care which creative they get.** Women's email lifts them +7.40%, men's email +7.06%, a difference well inside the noise. Matching the creative here buys you almost nothing.
2. **Past men's buyers show a strong match effect.** Men's creative lifts them +6.92%; women's creative only +1.11%. That is a **+5.81% swing** from sending the right category, the mismatch here is genuinely expensive.
3. **Both-category buyers respond hardest, and prefer the men's creative** (+13.44% vs +7.11%). They also have the highest baseline visit rate (18.05%).

So "match the creative to history" is a real rule, but it earns its keep specifically for customers with a men's purchase history. For women's-only buyers, either email works about equally.

---

## 6. Answers to the Core Understanding-Gate Questions

### Q1: What are the four customer quadrants, and which ones should marketing budget NEVER be spent on?
**Marketing Answer:**
1. **Persuadables**: Customers who only visit/buy if contacted. **(Always target)**.
2. **Sure Things**: Customers who buy whether contacted or not. **(NEVER spend budget here — wasted cost)**.
3. **Lost Causes**: Customers who never buy regardless of marketing. **(NEVER spend budget here — wasted cost)**.
4. **Sleeping Dogs**: Customers who churn, unsubscribe, or complain if contacted. **(NEVER spend budget here — actively destroys profit)**.

---

### Q2: How does a marketing team determine the optimal budget cutoff point on a profit curve?
**Marketing Answer:**
Plot the **Net Campaign Profit Curve**:
$$\text{Net Profit}(k) = v \cdot \hat{\Delta}(k) \cdot k - c \cdot k$$
The optimal cutoff is the **peak of the curve** (where the marginal customer's incremental gross profit $v \cdot \Delta$ just equals the contact cost $c$). Beyond the peak, each extra customer costs more to contact than they return.

In this simulation the Uplift policy's profit keeps rising until about **85% of the list** (~$18,700), because with a $0.15 contact cost and a $12.50 visit value, even weakly-incremental customers still clear the bar. The curve only turns down in the last ~15%, dominated by Lost Causes and Sleeping Dogs.

That means the interesting decision here is **not** "where is the peak" but "how tight is my budget". At 5% of the list the Uplift policy returns 3.1x the Response policy; the two only converge near a blanket send. If your budget is unconstrained the peak cutoff applies; if it is constrained (the usual case) you target the tight top slice where uplift ranking pays off most.

---

### Q3: What did the multi-arm merchandise analysis prove about personalized marketing?
**Marketing Answer:**
It proved that incremental lift is not just a customer property, it is an **interaction between the customer's history and the offer creative**, but the interaction is asymmetric.

For customers with a **men's** purchase history, the matched (men's) creative lifted them **+6.92% vs only +1.11%** for the mismatched women's creative, a 5.8-point swing. For customers with a **women's-only** history, both creatives worked about equally (+7.40% vs +7.06%). So creative-matching is worth doing, but the payoff is concentrated in one segment rather than uniform across the base.

---

## 7. Strategic Blueprint for the CMO & Marketing Team

```
┌────────────────────────────────────────────────────────────────────────┐
│               THE 4-STEP INCREMENTAL MARKETING PLAYBOOK                │
├────────────────────────────────────────────────────────────────────────┤
│ 1. BUILD UPLIFT MODELS (X-LEARNER):                                    │
│    Train X-Learners on regular campaign holdouts to estimate           │
│    individual customer lift.                                           │
├────────────────────────────────────────────────────────────────────────┤
│ 2. EXCLUDE SURE THINGS & SLEEPING DOGS:                                │
│    Suppress automatic marketing to loyal organic shoppers who          │
│    purchase without promotions. Put Sleeping Dogs on do-not-disturb.   │
├────────────────────────────────────────────────────────────────────────┤
│ 3. TARGET PERSUADABLES AT THE PROFIT PEAK:                             │
│    Use the financial profit curve to set campaign audience sizes       │
│    at the peak ROI cutoff rather than blasting the full list.          │
├────────────────────────────────────────────────────────────────────────┤
│ 4. MATCH MERCHANDISE CREATIVE TO AFFINITY:                             │
│    Route the matched category creative to past men's buyers            │
│    (a +5.8-point lift swing). Past women's buyers respond about        │
│    equally to either, so don't over-invest there.                     │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 8. Understanding-Gate Deep Dive: The Causal Mechanism of Sleeping Dogs

### The Understanding-Gate Question:
> *Sleeping dogs are only 1.39% of this population (~594 of 42,693 customers), but the quadrant matters enough to name separately. Describe a concrete, plausible real customer who'd be a sleeping dog, and explain the actual mechanism: why does getting contacted make that specific type of person less likely to convert, not just neutral?*

---

### 1. The Empirical Numbers in Context
In Act 4 of our incrementality modeling workflow, the full Hillstrom 2-arm population of **42,693 customers** was segmented using the **X-Learner** ($\hat{\tau}$) and baseline organic visit propensity ($\hat{\mu}_0$).

The empirical distribution across the four quadrants is:
- **Persuadables ($\tau \ge +4\%$)**: **54.84%** (23,413 customers). The profit engine; only visit if contacted.
- **Lost Causes ($\tau \approx 0, \mu_0 < \text{median}$)**: **23.87%** (10,191 customers). Disengaged; never visit regardless of contact.
- **Sure Things ($\tau \approx 0, \mu_0 \ge \text{median}$)**: **19.90%** (8,496 customers). Loyal; visit organically with or without contact.
- **Sleeping Dogs ($\tau < -1\%$)**: **1.39%** (~594 customers). Organic visitors who are actively repelled or churned by contact.

#### The Financial Impact at Tight Budgets (5% Population Targeted = 2,134 Customers):
When simulating a live commercial rollout with unit economics of **$0.15 contact cost** and **$12.50 gross profit per visit**:
- **Uplift-based policy (X-Learner)**: Nets **$1,990.52** in profit.
- **Traditional response-based policy**: Nets only **$642.03** in profit.
- **Uplift Advantage**: **+$1,348.49 more cash profit (+210% / 3.1x increase)** from the exact same marketing spend!

A primary driver of why the traditional response model lags so dramatically at low cutoffs is that it targets customers with the highest raw probability of conversion ($P(Y=1|W=1)$). That greedy selection floods the campaign with Sure Things (zero incremental gain) and inadvertently pulls in high-baseline Sleeping Dogs, while the uplift model specifically suppresses both groups.

---

### 2. The Causal Mechanism: Zero Effect vs. Negative Effect ($\tau = 0$ vs. $\tau < 0$)

The defining error of traditional marketing analytics is treating non-responders as a single monolithic bucket. In causal inference, the potential outcomes framework reveals a fundamental difference between **neutrality** and **suppression**:

| Quadrant | Potential Outcome if Untreated $Y(0)$ | Potential Outcome if Treated $Y(1)$ | Individual Treatment Effect $\tau = Y(1) - Y(0)$ | Marketing Consequence |
|---|:---:|:---:|:---:|---|
| **Lost Causes** | $0$ (No visit) | $0$ (No visit) | $\mathbf{0}$ (Neutral) | Wastes contact cost ($c = \$0.15$). |
| **Sure Things** | $1$ (Organic visit) | $1$ (Visit) | $\mathbf{0}$ (Neutral) | Wastes contact cost ($c = \$0.15$). Customer converts anyway. |
| **Sleeping Dogs** | **$1$ (Organic visit)** | **$0$ (No visit / Churn)** | $\mathbf{-1}$ **(Actively Destructive)** | **Destroys full conversion profit ($v = \$12.50$) PLUS wastes contact fee ($c = \$0.15$).** |

#### Why Sleeping Dogs are Qualitatively Different:
- For **Lost Causes** and **Sure Things**, marketing intervention has **zero incremental effect** ($\tau = 0$). If you email them, you lose $0.15 in send fees, but their underlying behavioral state remains unchanged.
- For **Sleeping Dogs**, the marketing intervention is **actively causal in reversing a positive outcome into a negative one** ($\tau = -1$). Untreated, they generate revenue for free ($Y(0) = 1$). Treated, the communication acts as a negative catalyst that halts or cancels their conversion ($Y(1) = 0$).

The economic penalty is asymmetric:
$$\text{Net Impact per Persuadable Contacted} = v - c = \$12.50 - \$0.15 = \mathbf{+\$12.35}$$
$$\text{Net Impact per Sleeping Dog Contacted} = -v - c = -\$12.50 - \$0.15 = \mathbf{-\$12.65}$$

Contacting just **one** sleeping dog completely erases the net profit gained from converting an entire persuadable customer!

---

### 3. Concrete, Plausible Personas & Causal Backfire Mechanisms

Why would contacting a customer make them *less* likely to convert, rather than simply ignoring the message? In marketing science and behavioral economics, four distinct mechanisms explain this causal suppression:

#### Persona 1: The Inactive Auto-Renew / Subscription "Zombie" (Reminded to Churn)
- **The Customer**: "David", an existing customer enrolled in an auto-renewing service or annual loyalty membership ($15/month or $99/year). David has not actively logged in for several months.
- **Under Control ($W=0$)**: David’s payment quietly auto-renews. The service is out-of-sight and out-of-mind. He remains an active, paying subscriber generating ongoing revenue ($Y_i(0) = 1$).
- **Under Treatment ($W=1$)**: The marketing department fires off an automated "re-engagement" campaign: *"We haven’t seen you in a while! Check out what’s new."* 
- **The Causal Mechanism**: The email directly alerts David to a recurring expense he is not utilizing. He opens his phone, navigates to his subscription management screen, and **clicks "Cancel Subscription"** ($Y_i(1) = 0$). The marketing touch was the sole proximal cause of his churn.

#### Persona 2: The Infrequent Seasonal Shopper with Inbox Fatigue (Unsubscribe & Reactance)
- **The Customer**: "Sarah", a retail customer who shopped at the clothing store 9 months ago. She has warm residual brand affinity and organically browses the online catalog whenever she needs a coat or dress for the upcoming season.
- **Under Control ($W=0$)**: Sarah is left in peace. When autumn arrives, she directly types the retailer’s URL into her browser and makes her seasonal purchase ($Y_i(0) = 1$).
- **Under Treatment ($W=1$)**: Marketing sends a high-frequency email blast or mismatched creative (e.g., promotional spam for Menswear when she historically bought Womenswear). The email lands during a busy workday.
- **The Causal Mechanism (Psychological Reactance & Opt-Out)**: Irritated by unwanted digital clutter, Sarah opens the email solely to scroll down, click **"Unsubscribe from all marketing communications,"** and flag the domain as spam. This negative interaction introduces cognitive friction and brand annoyance. When autumn arrives, instead of returning to the site, she intentionally buys from a competitor ($Y_i(1) = 0$). Contact severed her organic purchase loop.

#### Persona 3: The Full-Price Organic Buyer Prompted into Cart Abandonment (Offer Friction)
- **The Customer**: "Elena", a high-intent shopper who already decided to purchase a pair of shoes this evening at the regular retail price of $80.
- **Under Control ($W=0$)**: She visits the site directly, adds the shoes to her cart, and completes checkout ($Y_i(0) = 1$).
- **Under Treatment ($W=1$)**: She receives a promotional email announcing: *"Flash Sale this Friday: Use code SAVE15 for 15% off orders over $100!"*
- **The Causal Mechanism (Delay and Distraction)**: Elena decides to hold off on her purchase until Friday to save money. By Friday, the immediate shopping impulse has faded; she searches third-party coupon sites, gets frustrated when a code fails, encounters competing retargeting ads, and abandons the transaction altogether ($Y_i(1) = 0$). The discount communication directly cannibalized a guaranteed full-price conversion.

#### Persona 4: The Mobile App User Nagged into App Deletion (Intrusiveness Churn)
- **The Customer**: "Marcus", who orders food delivery or uses a ride-share service organically once or twice a week.
- **Under Control ($W=0$)**: The app sits on his home screen. When hungry, he opens the app and places an order ($Y_i(0) = 1$).
- **Under Treatment ($W=1$)**: The marketing team sends 2 intrusive push notifications or SMS messages per day: *"Hungry? Order now!"*
- **The Causal Mechanism**: Annoyed by notification spam, Marcus deletes the app from his phone to stop the interruptions ($Y_i(1) = 0$). The next time he orders food, he uses a competing platform.

---

### 4. Why 1.39% (~594 Customers) Matters Enough to Name Separately

At first glance, 1.39% appears small enough to dismiss as statistical noise. In marketing data science and executive decision-making, it is critical to name and model this quadrant separately for three vital reasons:

1. **The Compounded Value Destruction of a Blanket Campaign**:
   If a marketing team runs an un-targeted blanket blast to all 42,693 customers, they contact every single one of the **594 sleeping dogs**:
   $$\text{Direct Financial Loss} = 594 \times (\$12.50 \text{ lost visit} + \$0.15 \text{ send fee}) = \mathbf{\$7,514.10 \text{ in destroyed net profit}}$$
   In many marketing budgets, $7,500 of preventable churn represents the entire profit margin of the campaign.

2. **The Structural Blind Spot of Traditional Supervised Learning**:
   Standard response models (predicting $P(Y=1|X)$) cannot differentiate between a Persuadable ($1 - 0 = +1$), a Sure Thing ($1 - 1 = 0$), and a Sleeping Dog ($0 - 1 = -1$). Because Sleeping Dogs have a high baseline conversion rate under control ($Y(0) = 1$), traditional models assign them a **high propensity score** and actively place them at the top of the campaign target list! Only a causal uplift model (like the X-Learner) estimates $\tau = Y(1) - Y(0)$ directly, exposing the negative sign and enabling automatic suppression.

3. **Turning Targeting into a Systematic "Do-Not-Disturb" Policy**:
   Naming the quadrant creates an operational **Suppression List / Do-Not-Disturb Guardrail**. While Persuadables are targeted and Sure Things/Lost Causes are deprioritized to save contact costs, **Sleeping Dogs must be actively suppressed** across all outbound marketing channels to protect the company's existing organic revenue base.

