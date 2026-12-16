[README.md](https://github.com/user-attachments/files/36472163/README.md)
# Behavioral Segmentation & CRM Optimization using K-Medians Clustering

## 1. Executive Summary
> **Designed and executed a targeted CRM campaign strategy for active JDB (game provider) players. By replacing static offer rules with a machine learning approach (K-Medians Clustering), I identified four distinct player personas and sized a cash-bonus offer for each. Modeled per segment, the campaign projected a $15.8K lift in Theoretical Win against $2.9K of offer cost — a 4.4x return — and breaks even at only ~0.2 extra days of play per redeemer.**

---

## 2. The Problem (Situation)

- **Context:** The CRM team needed to engage active users without overspending on "spray and pray" bonuses.
- **Challenge:** Historical data showed that a one-size-fits-all offer was inefficient—either too low to incentivize high rollers or too high for casual players, wasting budget.
- **Goal:** Create a data-driven segmentation strategy to assign the *right* offer amount to the *right* user.

---

## 3. The Solution (Methodology)

### Step 1: Audience & Feature Engineering (SQL) — `src/data_extraction.sql`
Built the eligible audience in Snowflake with **responsible-gaming safeguards** built in. Only players with:
- active email marketing consent,
- no casino / slot / live-dealer game limits and no self-exclusion,
- promotions enabled, and an active account and wallet.

Then aggregated gameplay logs into weekly per-player KPIs (bet, GGR, theo win, days played) over complete weeks only.

---

### Step 2: Unsupervised Learning (Python) — `src/clustering_model.py`

- **Inactive weeks count as zero** so a player active 1 week out of 5 isn't treated like a weekly regular.
- **Log transform** of theo win to tame the long tail of high rollers.
- **Robust scaling** (median / IQR) puts spend and frequency on comparable ranges; **days played is then weighted 1.5x** (`DAYS_WEIGHT`) because visit frequency is the behavior the campaign is designed to move.
- **K-Medians clustering** (Manhattan distance, median centers) chosen over K-Means for robustness to outliers, run with 10 random starts.
- **Optimal K = 4** via the Elbow Method on normalized axes.

---

### Step 3: Offer Optimization

- `CB_AMOUNT` (Cash Bonus) per cluster = **10% of the cluster's *median* weekly Theo Win**, rounded **up** to the nearest $10 (minimum $10).
- Using the median keeps a few whales from inflating the offer for a whole segment, consistent with choosing K-Medians.

---

### Step 4: ROI Modeling (Snowflake) — `src/roi_lift_model.sql`
Uploaded the segmented player list back into Snowflake and projected lift **per cluster**, using each segment's own daily theo and offer cost:
- **30% Redemption Rate**
- **55% Cash Conversion Factor** (50% wagering success × 110% winner premium)
- **+1 incremental day of play** per redeemer

Plus a **sensitivity grid** over redemption rate and lift, since these are assumptions to be validated with a holdout test.

---

## 4. Key Technical Highlights

### Snippet 1: Feature Preparation (Python)
Gambling data is heavily right-skewed. Theo is log-transformed, both features are robust-scaled, and frequency is weighted up.

```python
def build_feature_matrix(users):
    # Log transform tames the long right tail of high rollers
    log_theo = np.log10(users["AVG_WEEKLY_THEO_WIN"].to_numpy() + 1)
    days = users["AVG_WEEKLY_DAYS_PLAYED"].to_numpy()

    # Put both features on comparable ranges, then weight frequency higher
    return np.column_stack([robust_scale(log_theo), robust_scale(days) * DAYS_WEIGHT])
```

---

### Snippet 2: K-Medians Clustering (Python, implemented from scratch in NumPy)
K-Medians minimizes Manhattan distance to per-cluster medians, making it resilient to extreme outliers (e.g., a single $50K win).

```python
def kmedians(X, n_clusters, n_init=N_INIT, random_state=RANDOM_STATE):
    """K-Medians with multiple random starts; returns the lowest-cost run."""
    rng = np.random.default_rng(random_state)
    runs = [kmedians_single(X, n_clusters, rng) for _ in range(n_init)]
    return min(runs, key=lambda run: run[2])

optimal_k = find_optimal_k(X)
labels, _, _ = kmedians(X, n_clusters=optimal_k)
users["CLUSTER"] = labels
users["CLUSTER"] = relabel_by_value(users)  # 1 = lowest value ... k = highest
```

---

### Snippet 3: Automating Offer Assignment Logic (Python)
Manual Excel-based bonus assignment was replaced with a repeatable and auditable function.

```python
def calculate_cb_amount(median_theo):
    """10% of cluster median weekly theo win, rounded UP to the nearest $10."""
    raw = median_theo * CB_PCT_OF_THEO
    return max(CB_MIN, math.ceil(raw / CB_ROUND_TO) * CB_ROUND_TO)

cluster_medians = users.groupby("CLUSTER")["AVG_WEEKLY_THEO_WIN"].median()
cluster_cb_map = cluster_medians.apply(calculate_cb_amount).to_dict()
users["CB_AMOUNT"] = users["CLUSTER"].map(cluster_cb_map)
```

---

### Snippet 4: Per-Cluster ROI & Lift Modeling (SQL | Snowflake)
Each segment is valued with its own daily theo and offer cost, then rolled up to a total.

```sql
, BY_CLUSTER AS (
    SELECT
        CS.CLUSTER::VARCHAR AS SEGMENT,
        CS.NUM_TARGETED_PLAYERS * P.REDEMPTION_RATE AS RESPONDING_USERS,
        RESPONDING_USERS * P.INCREMENTAL_LIFT_DAYS * CS.ADT_PER_PLAYER AS INCREMENTAL_LIFT_TOTAL_THEO,
        RESPONDING_USERS * CS.AVG_OFFER_AMOUNT * P.CASH_CONVERSION_FACTOR AS REDEEMED_OFFER_AMOUNT_COST
    FROM CLUSTER_STATS AS CS
    CROSS JOIN PARAMS AS P
)
```

---

## 5. Results (Business Impact)

- **Targeted Audience:** 751 eligible active players in 4 segments
- **Projected Lift:** +1 incremental day of play per redeemer (assumption)

### Projected Impact by Segment (`data/lift_results.csv`)

| Segment | Players | Offer | Gross Lift | Offer Cost | Net Lift | ROI |
| --- | --- | --- | --- | --- | --- | --- |
| 1 – Casual | 290 | $10 | $3,019 | $479 | $2,540 | 5.3x |
| 2 – Regular | 233 | $20 | $5,709 | $769 | $4,940 | 6.4x |
| 3 – Frequent | 161 | $30 | $3,738 | $797 | $2,941 | 3.7x |
| 4 – VIP | 67 | $80 | $3,319 | $884 | $2,435 | 2.8x |
| **Total** | **751** | **$23.64 avg** | **$15,784** | **$2,929** | **$12,856** | **4.4x** |

ROI = net lift ÷ offer cost.

### Sensitivity (`data/lift_sensitivity.csv`)
Cost and lift both scale with redemption, so **ROI depends only on the lift assumption**:

| Extra days per redeemer | 0.25 | 0.50 | 1.00 |
| --- | --- | --- | --- |
| ROI | 0.35x | 1.69x | 4.39x |

Break-even is ~0.19 extra days per redeemer. **Next step:** validate the lift with a randomized holdout group before scaling.

### What changed vs. the first version
An earlier blended model applied one average daily theo to every redeemer, projecting a $19.8K lift and 576% ROI. That average was weighted toward frequent, high-value players, which overstated lift for casual players. The per-segment model above corrects this.

---

## 6. Repository Structure

```
data/
  weekly_user_kpi.csv     # sample input (output of data_extraction.sql)
  segmented_users.csv     # sample of the production segmentation output
  cluster_summary.csv     # production cluster summary (N=751)
  lift_results.csv        # production ROI by segment
  lift_sensitivity.csv    # production ROI sensitivity grid
src/
  data_extraction.sql     # audience + weekly KPI extraction
  clustering_model.py     # segmentation + offer assignment
  roi_lift_model.sql      # per-segment ROI + sensitivity
output/                   # created by clustering_model.py (git-ignored)
```

Run: `pip install -r requirements.txt && python src/clustering_model.py`

---

## 7. Tools & Technologies
- SQL (Snowflake)
- Python (Pandas, NumPy)
- Unsupervised Machine Learning (K-Medians, implemented from scratch)
- CRM & Marketing Analytics, Responsible Gaming

---

<br>
<small>
<b>🔒 Data Privacy & Sampling Note:</b> The datasets in this repository (`data/`) have been anonymized to protect player privacy and reduced to a small sample (~20 records) for demonstration. Running the script on the sample produces a tiny, illustrative segmentation in <code>output/</code>. The segment results above (cluster_summary, lift_results, lift_sensitivity) come from the full production dataset (N=751) clustered with the original pipeline. Offers of $10/$20/$30/$80 were set from cluster means, before the median-based offer rule, zero-week averaging, and feature scaling described above were introduced.
</small>
