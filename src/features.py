"""
Leak-free Rossmann Store Sales feature engineering pipeline.

Constructs a high-dimensional sparse CSR design matrix combining:
1. Exact calendar-aligned multi-week sales lags (49, 56, 63, 84, 364 days — all >= 49 days
   so they are 100% observed across the entire 48-day validation and Kaggle test horizons).
2. Historical store & (Store, DayOfWeek, Promo) empirical-Bayes target profiles fit strictly
   on the training split (Date <= cutoff_date).
3. Calendar lead/lag dynamics (pent-up demand after Sunday/Holiday closures, pre-holiday
   shopping rush, Promo streak day, adjacent-week promo cannibalization).
4. Annual Fourier seasonality harmonics, payday indicators, competition tenure, and Promo2 status.
5. Sparse One-Hot Store fixed effects (1,115 stores) + Store x Promo & Store x Weekend interactions,
   creating a realistic multiscale eigenvalue spectrum (high condition number kappa) ideal for
   benchmarking precomputed stepsize schedules.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse


MONTH_ABBR = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}


@dataclass
class RossmannDataset:
    """Container for train, validation (48-day holdout), and Kaggle test splits."""
    X_train: sparse.csr_matrix
    y_train_centered: np.ndarray
    y_offset: float
    train_sales_raw: np.ndarray
    train_meta: pd.DataFrame

    X_val_open: sparse.csr_matrix
    y_val_open_centered: np.ndarray
    val_sales_all: np.ndarray
    val_meta_all: pd.DataFrame

    X_test_open: sparse.csr_matrix
    test_meta_all: pd.DataFrame

    feature_names: list[str]
    n_dense_features: int
    cutoff_date: pd.Timestamp


def _compute_promo2_active(df: pd.DataFrame) -> np.ndarray:
    """Vectorized check for whether continuous promotion Promo2 is active on Date."""
    promo2 = df["Promo2"].fillna(0).values.astype(np.int32)
    p_year = df["Promo2SinceYear"].fillna(9999).values.astype(np.int32)
    p_week = df["Promo2SinceWeek"].fillna(99).values.astype(np.int32)
    year = df["Year"].values.astype(np.int32)
    week = df["WeekOfYear"].values.astype(np.int32)
    month = df["Month"].values.astype(np.int32)
    intervals = df["PromoInterval"].fillna("").astype(str).values

    started = (promo2 == 1) & ((year > p_year) | ((year == p_year) & (week >= p_week)))
    active = np.zeros(len(df), dtype=np.float64)
    for m_num, m_str in MONTH_ABBR.items():
        in_month = started & (month == m_num)
        if np.any(in_month):
            has_str = np.char.find(intervals[in_month].astype("U16"), m_str) >= 0
            idx = np.flatnonzero(in_month)[has_str]
            active[idx] = 1.0
    return active


def build_rossmann_dataset(
    data_dir: str | Path,
    val_days: int = 48,
    standardize_numeric: bool = True,
) -> RossmannDataset:
    """
    Build leak-free chronological train / validation / test matrices from Rossmann CSVs.
    """
    data_dir = Path(data_dir)
    train_df = pd.read_csv(data_dir / "train.csv", low_memory=False)
    test_df = pd.read_csv(data_dir / "test.csv", low_memory=False)
    store_df = pd.read_csv(data_dir / "store.csv", low_memory=False)

    # Normalize data types
    for df in (train_df, test_df):
        df["Date"] = pd.to_datetime(df["Date"])
        df["StateHoliday"] = df["StateHoliday"].astype(str).str.strip()

    # In Rossmann test.csv, Store 622 has 11 NaNs in Open (all Mon-Sat -> open)
    test_df["Open"] = test_df["Open"].fillna((test_df["DayOfWeek"] != 7).astype(float))
    train_df["Open"] = train_df["Open"].fillna(0.0)

    train_df["Split"] = "train"
    cutoff_date = train_df["Date"].max() - pd.Timedelta(days=val_days)
    train_df.loc[train_df["Date"] > cutoff_date, "Split"] = "val"

    test_df["Split"] = "test"
    test_df["Sales"] = np.nan
    test_df["Customers"] = np.nan

    full = pd.concat([train_df, test_df], ignore_index=True, sort=False)
    full = full.merge(store_df, on="Store", how="left")
    full.sort_values(["Date", "Store"], inplace=True, kind="mergesort")
    full.reset_index(drop=True, inplace=True)

    # Calendar attributes
    min_date = full["Date"].min()
    full["DayIdx"] = (full["Date"] - min_date).dt.days.astype(np.int32)
    full["Year"] = full["Date"].dt.year.astype(np.int32)
    full["Month"] = full["Date"].dt.month.astype(np.int32)
    full["Day"] = full["Date"].dt.day.astype(np.int32)
    full["DayOfYear"] = full["Date"].dt.dayofyear.astype(np.int32)
    full["WeekOfYear"] = full["Date"].dt.isocalendar().week.astype(np.int32)

    n_days = int(full["DayIdx"].max()) + 1
    n_stores = int(store_df["Store"].max()) + 1  # 1-indexed 1..1115

    # Build 2D (DayIdx x Store) calendar grids for exact O(1) calendar lags & leads
    log_sales_grid = np.full((n_days, n_stores), np.nan, dtype=np.float64)
    open_grid = np.zeros((n_days, n_stores), dtype=np.float64)
    promo_grid = np.zeros((n_days, n_stores), dtype=np.float64)

    d_idx = full["DayIdx"].values
    s_idx = full["Store"].values.astype(np.int32)
    open_vals = (full["Open"].values > 0.5).astype(np.float64)
    promo_vals = full["Promo"].values.astype(np.float64)

    open_grid[d_idx, s_idx] = open_vals
    promo_grid[d_idx, s_idx] = promo_vals

    # Populate observed positive sales in log_sales_grid (test has NaN; val is >=49 days ahead of its lags!)
    # Note: for val rows (Date in [cutoff+1, cutoff+48]), lags >= 49 strictly reference Date <= cutoff-1!
    pos_sales_mask = (full["Sales"].notna()) & (full["Sales"].values > 0) & (open_vals > 0.5)
    log_sales_grid[
        d_idx[pos_sales_mask],
        s_idx[pos_sales_mask],
    ] = np.log1p(full.loc[pos_sales_mask, "Sales"].values)

    def grid_shift(grid: np.ndarray, offset: int, default_val: float = np.nan) -> np.ndarray:
        """Fetch grid[d + offset, s] safely with bounds checking."""
        target_d = d_idx + offset
        valid = (target_d >= 0) & (target_d < n_days)
        out = np.full(len(full), default_val, dtype=np.float64)
        out[valid] = grid[target_d[valid], s_idx[valid]]
        return out

    # Calendar closure & promo lead/lag features (100% known from store schedule)
    was_closed_yesterday = 1.0 - grid_shift(open_grid, -1, default_val=1.0)
    was_closed_2days_ago = (1.0 - grid_shift(open_grid, -2, default_val=1.0)) * was_closed_yesterday
    closed_tomorrow = 1.0 - grid_shift(open_grid, +1, default_val=1.0)
    promo_yesterday = grid_shift(promo_grid, -1, default_val=0.0)
    promo_tomorrow = grid_shift(promo_grid, +1, default_val=0.0)
    promo_prev_week = grid_shift(promo_grid, -7, default_val=0.0)
    promo_next_week = grid_shift(promo_grid, +7, default_val=0.0)
    promo_first_day = promo_vals * (1.0 - promo_yesterday)
    promo_last_day = promo_vals * (1.0 - promo_tomorrow)

    # Strict training subset (Date <= cutoff_date, Open == 1, Sales > 0) for fitting historical profiles
    fit_mask = (full["Split"].values == "train") & pos_sales_mask
    fit_sub = full.loc[fit_mask, ["Store", "DayOfWeek", "Promo", "Sales", "Customers"]].copy()
    fit_sub["LogSales"] = np.log1p(fit_sub["Sales"].values)
    fit_sub["LogCust"] = np.log1p(fit_sub["Customers"].values)
    fit_sub["LogSpendPerCust"] = fit_sub["LogSales"] - fit_sub["LogCust"]

    global_mean = float(fit_sub["LogSales"].mean())

    # Hierarchical Empirical-Bayes Shrinkage for historical target profiles
    # Level 1: Store stats
    store_grp = fit_sub.groupby("Store")
    store_cnt = store_grp["LogSales"].count()
    store_sum = store_grp["LogSales"].sum()
    store_mean_eb = (store_sum + 10.0 * global_mean) / (store_cnt + 10.0)
    store_std = store_grp["LogSales"].std().fillna(0.2)
    store_cust_mean = store_grp["LogCust"].mean()
    store_spc_mean = store_grp["LogSpendPerCust"].mean()

    full["Hist_Store_Mean"] = full["Store"].map(store_mean_eb).fillna(global_mean).values
    full["Hist_Store_Std"] = full["Store"].map(store_std).fillna(0.2).values
    full["Hist_Store_Cust"] = full["Store"].map(store_cust_mean).fillna(float(fit_sub["LogCust"].mean())).values
    full["Hist_Store_SpendPerCust"] = full["Store"].map(store_spc_mean).fillna(float(fit_sub["LogSpendPerCust"].mean())).values

    # Level 2: (Store, DayOfWeek) stats shrunk toward Store mean
    sd_grp = fit_sub.groupby(["Store", "DayOfWeek"])["LogSales"].agg(["count", "sum"]).reset_index()
    sd_grp["StorePrior"] = sd_grp["Store"].map(store_mean_eb)
    sd_grp["Hist_StoreDOW_Mean"] = (sd_grp["sum"] + 5.0 * sd_grp["StorePrior"]) / (sd_grp["count"] + 5.0)
    full = full.merge(sd_grp[["Store", "DayOfWeek", "Hist_StoreDOW_Mean"]], on=["Store", "DayOfWeek"], how="left")
    full["Hist_StoreDOW_Mean"] = full["Hist_StoreDOW_Mean"].fillna(full["Hist_Store_Mean"])

    # Level 3: (Store, DayOfWeek, Promo) stats shrunk toward (Store, DayOfWeek) mean
    sdp_grp = fit_sub.groupby(["Store", "DayOfWeek", "Promo"])["LogSales"].agg(["count", "sum"]).reset_index()
    sdp_grp = sdp_grp.merge(sd_grp[["Store", "DayOfWeek", "Hist_StoreDOW_Mean"]], on=["Store", "DayOfWeek"], how="left")
    sdp_grp["Hist_StoreDOWPromo_Mean"] = (
        (sdp_grp["sum"] + 5.0 * sdp_grp["Hist_StoreDOW_Mean"]) / (sdp_grp["count"] + 5.0)
    )
    full = full.merge(
        sdp_grp[["Store", "DayOfWeek", "Promo", "Hist_StoreDOWPromo_Mean"]],
        on=["Store", "DayOfWeek", "Promo"],
        how="left",
    )
    full["Hist_StoreDOWPromo_Mean"] = full["Hist_StoreDOWPromo_Mean"].fillna(full["Hist_StoreDOW_Mean"])

    # Store-specific Promo uplift from training data
    sp_piv = fit_sub.groupby(["Store", "Promo"])["LogSales"].mean().unstack("Promo")
    promo_lift = (sp_piv[1] - sp_piv[0]).fillna(0.3)
    full["Hist_Store_PromoLift"] = full["Store"].map(promo_lift).fillna(0.3).values

    # Re-extract sorted indices after merges (merges preserve row order in pandas, verify)
    fallback_lag = full["Hist_StoreDOW_Mean"].values

    # Direct multi-week same-DayOfWeek lags (>= 49 days -> zero leakage across 48-day horizon!)
    lag_days = [49, 56, 63, 70, 84, 182, 364]
    lag_arrays: dict[int, np.ndarray] = {}
    lag_missing_flags: dict[int, np.ndarray] = {}
    for L in lag_days:
        raw_lag = grid_shift(log_sales_grid, -L, default_val=np.nan)
        miss = np.isnan(raw_lag).astype(np.float64)
        lag_arrays[L] = np.where(np.isnan(raw_lag), fallback_lag, raw_lag)
        lag_missing_flags[L] = miss

    lag_recent_4wk_mean = 0.25 * (lag_arrays[49] + lag_arrays[56] + lag_arrays[63] + lag_arrays[70])
    lag_recent_momentum = lag_arrays[49] - lag_arrays[84]
    lag_yoy_diff = lag_arrays[49] - lag_arrays[364]

    # Competition & Promo2 features
    comp_dist_raw = full["CompetitionDistance"].values
    comp_missing = np.isnan(comp_dist_raw).astype(np.float64)
    comp_dist_filled = np.where(np.isnan(comp_dist_raw), np.nanmedian(comp_dist_raw), comp_dist_raw)
    log_comp_dist = np.log1p(np.maximum(0.0, comp_dist_filled))

    comp_year = full["CompetitionOpenSinceYear"].fillna(full["Year"]).values
    comp_month = full["CompetitionOpenSinceMonth"].fillna(full["Month"]).values
    comp_has_date = full["CompetitionOpenSinceYear"].notna().values.astype(np.float64)
    comp_months_open = np.clip(
        12.0 * (full["Year"].values - comp_year) + (full["Month"].values - comp_month),
        0.0,
        240.0,
    ) * comp_has_date
    log_comp_tenure = np.log1p(comp_months_open)
    comp_recent_shock = ((comp_months_open > 0) & (comp_months_open <= 6)).astype(np.float64)

    promo2_active = _compute_promo2_active(full)

    # Smooth Fourier seasonal harmonics + calendar indicators
    doy_angle = 2.0 * np.pi * full["DayOfYear"].values / 365.25
    dom_angle = 2.0 * np.pi * full["Day"].values / 30.4375
    time_trend = full["DayIdx"].values / 365.25

    is_payday_start = (full["Day"].values <= 5).astype(np.float64)
    is_payday_mid = ((full["Day"].values >= 14) & (full["Day"].values <= 16)).astype(np.float64)
    is_payday_end = (full["Day"].values >= 25).astype(np.float64)
    is_december_rush = ((full["Month"].values == 12) & (full["Day"].values <= 23)).astype(np.float64)
    is_easter_christmas_pre = (closed_tomorrow * (full["DayOfWeek"].values != 6)).astype(np.float64)

    # Assemble dense numerical/binary feature dictionary
    numeric_cols: dict[str, np.ndarray] = {
        "Hist_Store_Mean": full["Hist_Store_Mean"].values,
        "Hist_Store_Std": full["Hist_Store_Std"].values,
        "Hist_Store_Cust": full["Hist_Store_Cust"].values,
        "Hist_Store_SpendPerCust": full["Hist_Store_SpendPerCust"].values,
        "Hist_StoreDOW_Mean": full["Hist_StoreDOW_Mean"].values,
        "Hist_StoreDOWPromo_Mean": full["Hist_StoreDOWPromo_Mean"].values,
        "Hist_Store_PromoLift": full["Hist_Store_PromoLift"].values,
        "PromoLift_x_Promo": full["Hist_Store_PromoLift"].values * promo_vals,
        "Lag_49d": lag_arrays[49],
        "Lag_56d": lag_arrays[56],
        "Lag_63d": lag_arrays[63],
        "Lag_70d": lag_arrays[70],
        "Lag_84d": lag_arrays[84],
        "Lag_182d": lag_arrays[182],
        "Lag_364d": lag_arrays[364],
        "Lag_4wk_Mean": lag_recent_4wk_mean,
        "Lag_Momentum_49_84": lag_recent_momentum,
        "Lag_YoY_49_364": lag_yoy_diff,
        "Log_CompetitionDistance": log_comp_dist,
        "Log_CompetitionTenure": log_comp_tenure,
        "Time_Trend_Years": time_trend,
        "Fourier_Year_Sin1": np.sin(doy_angle),
        "Fourier_Year_Cos1": np.cos(doy_angle),
        "Fourier_Year_Sin2": np.sin(2.0 * doy_angle),
        "Fourier_Year_Cos2": np.cos(2.0 * doy_angle),
        "Fourier_Year_Sin3": np.sin(3.0 * doy_angle),
        "Fourier_Year_Cos3": np.cos(3.0 * doy_angle),
        "Fourier_Year_Sin4": np.sin(4.0 * doy_angle),
        "Fourier_Year_Cos4": np.cos(4.0 * doy_angle),
        "Fourier_Month_Sin1": np.sin(dom_angle),
        "Fourier_Month_Cos1": np.cos(dom_angle),
    }

    binary_cols: dict[str, np.ndarray] = {
        "Bias_Intercept": np.ones(len(full), dtype=np.float64),
        "Promo": promo_vals,
        "Promo_FirstDay": promo_first_day,
        "Promo_LastDay": promo_last_day,
        "Promo_PrevWeek": promo_prev_week,
        "Promo_NextWeek": promo_next_week,
        "Promo2_Active": promo2_active,
        "SchoolHoliday": full["SchoolHoliday"].fillna(0).values.astype(np.float64),
        "WasClosed_Yesterday": was_closed_yesterday,
        "WasClosed_2Days": was_closed_2days_ago,
        "Closed_Tomorrow": closed_tomorrow,
        "PreHoliday_NonSunday": is_easter_christmas_pre,
        "Payday_Start": is_payday_start,
        "Payday_Mid": is_payday_mid,
        "Payday_End": is_payday_end,
        "December_Rush": is_december_rush,
        "Comp_Missing": comp_missing,
        "Comp_RecentShock": comp_recent_shock,
        "Lag49_Imputed": lag_missing_flags[49],
        "Lag364_Imputed": lag_missing_flags[364],
    }

    # Categorical one-hots (dense low-cardinality)
    for dow in range(1, 8):
        binary_cols[f"DOW_{dow}"] = (full["DayOfWeek"].values == dow).astype(np.float64)
    for m_num in range(1, 13):
        binary_cols[f"Month_{m_num}"] = (full["Month"].values == m_num).astype(np.float64)
    for st in ("a", "b", "c", "d"):
        st_flag = (full["StoreType"].values == st).astype(np.float64)
        binary_cols[f"StoreType_{st}"] = st_flag
        binary_cols[f"StoreType_{st}_x_Promo"] = st_flag * promo_vals
    for asst in ("a", "b", "c"):
        asst_flag = (full["Assortment"].values == asst).astype(np.float64)
        binary_cols[f"Assortment_{asst}"] = asst_flag
        binary_cols[f"Assortment_{asst}_x_Promo"] = asst_flag * promo_vals
    for sh in ("a", "b", "c"):
        binary_cols[f"StateHoliday_{sh}"] = (full["StateHoliday"].values == sh).astype(np.float64)

    num_names = list(numeric_cols.keys())
    bin_names = list(binary_cols.keys())

    X_num = np.column_stack([numeric_cols[k] for k in num_names])
    X_bin = np.column_stack([binary_cols[k] for k in bin_names])

    # Standardize continuous features using ONLY fit_mask rows (zero leakage)
    if standardize_numeric:
        num_mean = X_num[fit_mask].mean(axis=0)
        num_std = X_num[fit_mask].std(axis=0)
        num_std = np.where(num_std < 1e-8, 1.0, num_std)
        X_num = (X_num - num_mean) / num_std

    X_dense = np.hstack([X_num, X_bin])
    dense_names = num_names + bin_names
    n_dense = X_dense.shape[1]

    # Build sparse Store fixed effects (1,115 stores) + Store x Promo (1,115) + Store x Saturday (1,115)
    n_rows = len(full)
    row_arange = np.arange(n_rows, dtype=np.int32)
    store_zero_idx = s_idx - 1  # 0..1114
    n_unique_stores = 1115

    ohe_store = sparse.csr_matrix(
        (np.ones(n_rows, dtype=np.float64), (row_arange, store_zero_idx)),
        shape=(n_rows, n_unique_stores),
    )
    ohe_store_promo = sparse.csr_matrix(
        (promo_vals, (row_arange, store_zero_idx)),
        shape=(n_rows, n_unique_stores),
    )
    sat_vals = (full["DayOfWeek"].values == 6).astype(np.float64)
    ohe_store_sat = sparse.csr_matrix(
        (sat_vals, (row_arange, store_zero_idx)),
        shape=(n_rows, n_unique_stores),
    )

    sparse_names = (
        [f"Store_{i}" for i in range(1, n_unique_stores + 1)]
        + [f"Store_{i}_x_Promo" for i in range(1, n_unique_stores + 1)]
        + [f"Store_{i}_x_Saturday" for i in range(1, n_unique_stores + 1)]
    )
    feature_names = dense_names + sparse_names

    X_all = sparse.hstack(
        [sparse.csr_matrix(X_dense), ohe_store, ohe_store_promo, ohe_store_sat],
        format="csr",
    )

    # Extract train (open & positive sales), validation, and test splits
    train_rows = np.flatnonzero(fit_mask)
    X_train = X_all[train_rows]
    train_sales_raw = full.loc[train_rows, "Sales"].values.astype(np.float64)
    y_train_log = np.log1p(train_sales_raw)
    y_offset = float(np.mean(y_train_log))
    y_train_centered = y_train_log - y_offset
    train_meta = full.loc[train_rows, ["Store", "Date", "DayOfWeek", "Open", "Promo", "Sales"]].reset_index(drop=True)

    # Validation split (preserve full validation rows for official RMSPE including closed stores)
    val_all_rows = np.flatnonzero(full["Split"].values == "val")
    val_meta_all = full.loc[val_all_rows, ["Store", "Date", "DayOfWeek", "Open", "Promo", "Sales"]].reset_index(drop=True)
    val_sales_all = val_meta_all["Sales"].values.astype(np.float64)
    val_open_submask = val_meta_all["Open"].values > 0.5
    X_val_open = X_all[val_all_rows[val_open_submask]]
    y_val_open_centered = np.log1p(np.maximum(0.0, val_sales_all[val_open_submask])) - y_offset

    # Kaggle test split (sorted back by test Id 1..41088!)
    test_all_rows = np.flatnonzero(full["Split"].values == "test")
    test_sub = full.loc[test_all_rows, ["Id", "Store", "Date", "DayOfWeek", "Open", "Promo"]].copy()
    order_by_id = np.argsort(test_sub["Id"].values)
    sorted_test_rows = test_all_rows[order_by_id]
    test_meta_all = full.loc[sorted_test_rows, ["Id", "Store", "Date", "DayOfWeek", "Open", "Promo"]].reset_index(drop=True)
    test_meta_all["Id"] = test_meta_all["Id"].astype(np.int32)
    test_open_submask = test_meta_all["Open"].values > 0.5
    X_test_open = X_all[sorted_test_rows[test_open_submask]]

    return RossmannDataset(
        X_train=X_train,
        y_train_centered=y_train_centered,
        y_offset=y_offset,
        train_sales_raw=train_sales_raw,
        train_meta=train_meta,
        X_val_open=X_val_open,
        y_val_open_centered=y_val_open_centered,
        val_sales_all=val_sales_all,
        val_meta_all=val_meta_all,
        X_test_open=X_test_open,
        test_meta_all=test_meta_all,
        feature_names=feature_names,
        n_dense_features=n_dense,
        cutoff_date=cutoff_date,
    )
