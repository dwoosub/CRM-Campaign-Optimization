"""Behavioral segmentation of active JDB players with K-Medians clustering.

Reads weekly player KPIs (output of data_extraction.sql), builds one row per
player, clusters players on spend (log theo win) and frequency (days played),
and assigns a cash-bonus offer amount to each cluster.

Run from anywhere:  python src/clustering_model.py
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd

# -----------------------------------------------------------------
# --- 1. CONFIGURATION ---
# -----------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = REPO_ROOT / "data" / "weekly_user_kpi.csv"
OUTPUT_DIR = REPO_ROOT / "output"  # kept separate so data/ is never overwritten
OUTPUT_USERS = OUTPUT_DIR / "segmented_users.csv"
OUTPUT_SUMMARY = OUTPUT_DIR / "cluster_summary.csv"

MIN_AVG_WEEKLY_THEO = 10  # drop players below this avg weekly theo win
DAYS_WEIGHT = 1.5  # frequency counts 1.5x spend after scaling; 1.0 = equal weight
MAX_K = 15
N_INIT = 10  # random restarts for K-Medians; best (lowest-cost) run is kept
RANDOM_STATE = 100

CB_PCT_OF_THEO = 0.10  # offer = 10% of cluster median weekly theo win...
CB_ROUND_TO = 10  # ...rounded UP to the nearest $10
CB_MIN = 10  # never offer less than $10

NUMERIC_COLS = ["BET", "GGR", "THEO_WIN", "DAYS_PLAYED"]
INFO_COLS = ["BRAND_ID", "SITE_ID", "NICKNAME", "CID", "TOP_CATEGORY"]


# -----------------------------------------------------------------
# --- 2. LOAD AND PREPARE DATA ---
# -----------------------------------------------------------------
def load_weekly_data(path):
    data = pd.read_csv(path)
    data["GAME_WEEK"] = pd.to_datetime(data["GAME_WEEK"])

    # Strip thousands separators (e.g. "2,608.96") and coerce to numbers
    for col in NUMERIC_COLS:
        data[col] = pd.to_numeric(
            data[col].astype(str).str.replace(",", "", regex=False), errors="coerce"
        ).fillna(0)

    # One row per player-week (guards against duplicate rows from the extract)
    agg = {col: "sum" for col in NUMERIC_COLS}
    agg.update({col: "first" for col in INFO_COLS})
    return data.groupby(["GGPASS_ID", "GAME_WEEK"], as_index=False).agg(agg)


def fill_inactive_weeks(weekly):
    """Add zero rows for weeks a player didn't play.

    Without this, averages only cover weeks with activity, so a player active
    1 week out of 5 looks identical to one who plays every week. Each player is
    tracked from their first active week to the end of the window, so players
    who joined late are not penalised for weeks before they started.
    """
    all_weeks = pd.date_range(
        weekly["GAME_WEEK"].min(), weekly["GAME_WEEK"].max(), freq="7D"
    )
    first_week = weekly.groupby("GGPASS_ID")["GAME_WEEK"].min()

    grid = pd.DataFrame(
        [(user, week) for user, start in first_week.items() for week in all_weeks if week >= start],
        columns=["GGPASS_ID", "GAME_WEEK"],
    )
    full = grid.merge(weekly, on=["GGPASS_ID", "GAME_WEEK"], how="left")
    full[NUMERIC_COLS] = full[NUMERIC_COLS].fillna(0)
    return full


def build_user_features(weekly):
    full = fill_inactive_weeks(weekly)

    user_averages = full.groupby("GGPASS_ID")[["THEO_WIN", "DAYS_PLAYED"]].mean()
    user_averages.columns = ["AVG_WEEKLY_THEO_WIN", "AVG_WEEKLY_DAYS_PLAYED"]

    # ADT (average daily theo) only exists for weeks with play
    active = weekly[weekly["DAYS_PLAYED"] > 0]
    user_averages["AVG_WEEKLY_ADT"] = (
        (active["THEO_WIN"] / active["DAYS_PLAYED"]).groupby(active["GGPASS_ID"]).mean()
    )

    user_totals = weekly.groupby("GGPASS_ID")[["THEO_WIN", "DAYS_PLAYED"]].sum()
    user_totals.columns = ["OVERALL_THEO_WIN", "OVERALL_DAYS_PLAYED"]
    user_totals["OVERALL_ADT"] = (
        user_totals["OVERALL_THEO_WIN"] / user_totals["OVERALL_DAYS_PLAYED"].replace(0, np.nan)
    )

    # Most recent brand/site/category for each player
    user_info = (
        weekly.sort_values("GAME_WEEK", ascending=False).groupby("GGPASS_ID")[INFO_COLS].first()
    )

    users = user_averages.join(user_info).join(user_totals)
    users = users.replace([np.inf, -np.inf], np.nan).fillna(
        {"AVG_WEEKLY_ADT": 0, "OVERALL_ADT": 0}
    )
    return users[users["AVG_WEEKLY_THEO_WIN"] >= MIN_AVG_WEEKLY_THEO].copy()


# -----------------------------------------------------------------
# --- 3. FEATURE SCALING ---
# -----------------------------------------------------------------
def robust_scale(values):
    """Center on the median and divide by the IQR (outlier-resistant z-score)."""
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    iqr = q3 - q1
    return (values - median) / (iqr if iqr > 0 else 1.0)


def build_feature_matrix(users):
    # Log transform tames the long right tail of high rollers
    log_theo = np.log10(users["AVG_WEEKLY_THEO_WIN"].to_numpy() + 1)
    days = users["AVG_WEEKLY_DAYS_PLAYED"].to_numpy()

    # Put both features on comparable ranges, then weight frequency higher
    return np.column_stack([robust_scale(log_theo), robust_scale(days) * DAYS_WEIGHT])


# -----------------------------------------------------------------
# --- 4. CLUSTERING ---
# -----------------------------------------------------------------
def kmedians_single(X, n_clusters, rng, max_iter=100):
    centers = X[rng.choice(len(X), n_clusters, replace=False)]
    for _ in range(max_iter):
        distances = np.abs(X[:, None, :] - centers[None, :, :]).sum(axis=2)  # Manhattan
        labels = np.argmin(distances, axis=1)
        new_centers = np.array(
            [
                np.median(X[labels == k], axis=0) if np.any(labels == k) else centers[k]
                for k in range(n_clusters)
            ]
        )
        if np.allclose(new_centers, centers):
            break
        centers = new_centers

    distances = np.abs(X[:, None, :] - centers[None, :, :]).sum(axis=2)
    labels = np.argmin(distances, axis=1)
    return labels, centers, distances.min(axis=1).sum()


def kmedians(X, n_clusters, n_init=N_INIT, random_state=RANDOM_STATE):
    """K-Medians with multiple random starts; returns the lowest-cost run."""
    rng = np.random.default_rng(random_state)
    runs = [kmedians_single(X, n_clusters, rng) for _ in range(n_init)]
    return min(runs, key=lambda run: run[2])


def find_optimal_k(X, max_k=MAX_K):
    """Elbow method: the k farthest from the line joining the first and last points."""
    k_range = np.arange(1, min(max_k, len(X)) + 1)
    if len(k_range) < 3:
        return int(k_range[-1])

    costs = np.array([kmedians(X, k)[2] for k in k_range])

    # Normalise both axes to [0, 1] so the distance isn't dominated by cost units
    k_norm = (k_range - k_range[0]) / (k_range[-1] - k_range[0])
    cost_span = costs[0] - costs[-1]
    cost_norm = (costs - costs[-1]) / (cost_span if cost_span > 0 else 1.0)

    # Line from (0, 1) to (1, 0) is x + y = 1; distance is |x + y - 1| / sqrt(2)
    distances = np.abs(k_norm + cost_norm - 1) / np.sqrt(2)
    return int(k_range[np.argmax(distances)])


def relabel_by_value(users):
    """Renumber clusters 1..k from lowest to highest median theo win."""
    order = users.groupby("CLUSTER")["AVG_WEEKLY_THEO_WIN"].median().sort_values().index
    mapping = {old: new for new, old in enumerate(order, start=1)}
    return users["CLUSTER"].map(mapping)


# -----------------------------------------------------------------
# --- 5. OFFER ASSIGNMENT ---
# -----------------------------------------------------------------
def calculate_cb_amount(median_theo):
    """10% of cluster median weekly theo win, rounded UP to the nearest $10.

    The median (not the mean) is used so a handful of whales can't inflate the
    offer for a whole cluster, consistent with choosing K-Medians.
    """
    raw = median_theo * CB_PCT_OF_THEO
    return max(CB_MIN, math.ceil(raw / CB_ROUND_TO) * CB_ROUND_TO)


def summarise_clusters(users):
    summary = users.groupby("CLUSTER").agg(
        AVG_WEEKLY_THEO_WIN_mean=("AVG_WEEKLY_THEO_WIN", "mean"),
        AVG_WEEKLY_THEO_WIN_median=("AVG_WEEKLY_THEO_WIN", "median"),
        USER_COUNT=("AVG_WEEKLY_THEO_WIN", "size"),
        AVG_WEEKLY_THEO_WIN_min=("AVG_WEEKLY_THEO_WIN", "min"),
        AVG_WEEKLY_THEO_WIN_max=("AVG_WEEKLY_THEO_WIN", "max"),
        AVG_WEEKLY_DAYS_PLAYED_mean=("AVG_WEEKLY_DAYS_PLAYED", "mean"),
        AVG_WEEKLY_DAYS_PLAYED_median=("AVG_WEEKLY_DAYS_PLAYED", "median"),
        AVG_WEEKLY_DAYS_PLAYED_min=("AVG_WEEKLY_DAYS_PLAYED", "min"),
        AVG_WEEKLY_DAYS_PLAYED_max=("AVG_WEEKLY_DAYS_PLAYED", "max"),
        CB_AMOUNT=("CB_AMOUNT", "first"),
    )
    return summary.reset_index()


# -----------------------------------------------------------------
# --- 6. EXECUTION ---
# -----------------------------------------------------------------
def main():
    print(f"Loading data from: {INPUT_FILE}")
    weekly = load_weekly_data(INPUT_FILE)

    users = build_user_features(weekly)
    print(f"Users remaining (avg weekly theo >= {MIN_AVG_WEEKLY_THEO}): {len(users)}")

    X = build_feature_matrix(users)

    optimal_k = find_optimal_k(X)
    print(f"Elbow found at k={optimal_k}")

    labels, _, _ = kmedians(X, n_clusters=optimal_k)
    users["CLUSTER"] = labels
    users["CLUSTER"] = relabel_by_value(users)

    cluster_medians = users.groupby("CLUSTER")["AVG_WEEKLY_THEO_WIN"].median()
    cluster_cb_map = cluster_medians.apply(calculate_cb_amount).to_dict()
    users["CB_AMOUNT"] = users["CLUSTER"].map(cluster_cb_map)
    print("Offer amounts per cluster:", cluster_cb_map)

    user_cols = [
        "CLUSTER", "CB_AMOUNT", "AVG_WEEKLY_THEO_WIN", "AVG_WEEKLY_DAYS_PLAYED",
        "AVG_WEEKLY_ADT", *INFO_COLS, "OVERALL_THEO_WIN", "OVERALL_ADT", "OVERALL_DAYS_PLAYED",
    ]
    final_users = users[user_cols].round(2).reset_index()

    OUTPUT_DIR.mkdir(exist_ok=True)
    final_users.to_csv(OUTPUT_USERS, index=False)
    summarise_clusters(users).to_csv(OUTPUT_SUMMARY, index=False)

    print("-" * 30)
    print(f"PROCESS COMPLETE. Used {optimal_k} clusters.")
    print(f"Files saved to:\n{OUTPUT_USERS}\n{OUTPUT_SUMMARY}")


if __name__ == "__main__":
    main()
