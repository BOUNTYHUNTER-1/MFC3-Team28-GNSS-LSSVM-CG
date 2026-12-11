# ==============================================================================
# BLOCK 1: IMPORTS, WGS-84 EARTH CONSTANTS & PHYSICAL FEATURE LIST (NO PCA)
# ==============================================================================
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

WGS84_A = 6378137.0
WGS84_E2 = 6.69437999014e-3

FEATURE_COLUMNS = [
    "Cn0DbHz",
    "SvElevationDegrees",
    "SinElevation",
    "RawPseudorangeUncertaintyMeters",
    "InitResidualMeters",
    "AbsInitResidualMeters",
]


# ==============================================================================
# BLOCK 2: COORDINATE FRAME CONVERSIONS (LLA -> ECEF AND ECEF -> ENU)
# ==============================================================================
def lla_to_ecef(lat_deg, lon_deg, alt_m):
    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    n_val = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sin_lat ** 2)
    x = (n_val + alt_m) * cos_lat * np.cos(lon)
    y = (n_val + alt_m) * cos_lat * np.sin(lon)
    z = (n_val * (1.0 - WGS84_E2) + alt_m) * sin_lat
    return np.column_stack([x, y, z])


def ecef_to_enu(ecef_pts, ref_lat_deg, ref_lon_deg, ref_ecef):
    lat = np.deg2rad(ref_lat_deg)
    lon = np.deg2rad(ref_lon_deg)
    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    sin_lon, cos_lon = np.sin(lon), np.cos(lon)
    rot = np.array([
        [-sin_lon, cos_lon, 0.0],
        [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
        [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],
    ])
    return (ecef_pts - ref_ecef) @ rot.T


# ==============================================================================
# BLOCK 3: LEAK-FREE INITIAL PSEUDORANGE RESIDUAL ESTIMATOR
# ==============================================================================
def quick_baseline_residuals(sv_pos, pr_corr, x0=None, max_iter=8):
    x = np.array([0.0, 0.0, 0.0, 0.0], dtype=float) if x0 is None else np.array([x0[0], x0[1], x0[2], 0.0], dtype=float)
    for _ in range(max_iter):
        diff = sv_pos - x[:3]
        rng = np.maximum(np.linalg.norm(diff, axis=1), 1.0)
        los = -diff / rng[:, None]
        H = np.column_stack([los, np.ones(len(sv_pos))])
        v = pr_corr - (rng + x[3])
        try:
            dx = np.linalg.solve(H.T @ H + 1e-6 * np.eye(4), H.T @ v)
        except np.linalg.LinAlgError:
            break
        x += dx
        if np.linalg.norm(dx[:3]) < 1e-3:
            break
    rng = np.linalg.norm(sv_pos - x[:3], axis=1)
    return x, pr_corr - (rng + x[3])


# ==============================================================================
# BLOCK 4: REAL GSDC GPS L1 DATA LOADER, CLEANING AUDIT & 80:20 PARTITION
# ==============================================================================
def load_gsdc_gps_l1(
    gnss_csv_path,
    gt_csv_path,
    min_elevation_deg=5.0,
    min_sats_per_epoch=4,
    multipath_threshold_m=10.0,
    test_size=0.20,
    random_state=42,
):
    if not os.path.exists(gnss_csv_path) or not os.path.exists(gt_csv_path):
        raise FileNotFoundError(
            f"Files not found:\n  GNSS: {gnss_csv_path}\n  GT:   {gt_csv_path}"
        )

    gnss = pd.read_csv(gnss_csv_path, low_memory=False)
    gt = pd.read_csv(gt_csv_path, low_memory=False)
    audit = {"raw_gnss_rows": int(len(gnss)), "raw_gt_epochs": int(len(gt))}
    print(f"[Audit] Raw GNSS rows: {len(gnss)} | Raw GT epochs: {len(gt)}")

    # Detect timestamp & altitude columns safely
    time_col_gnss = next((c for c in ["utcTimeMillis", "UnixTimeMillis", "millisSinceGpsEpoch"] if c in gnss.columns), None)
    time_col_gt = next((c for c in ["UnixTimeMillis", "utcTimeMillis", "millisSinceGpsEpoch"] if c in gt.columns), None)
    alt_col_gt = next((c for c in ["AltitudeMeters", "HeightAboveWgs84EllipsoidMeters", "altitudeMeters"] if c in gt.columns), None)

    if time_col_gnss is None or time_col_gt is None:
        raise ValueError(f"Could not find timestamp column.\nGNSS cols: {list(gnss.columns[:12])}\nGT cols: {list(gt.columns)}")

    # Filter strictly to GPS L1 single-frequency
    if "SignalType" in gnss.columns:
        sig_str = gnss["SignalType"].astype(str).str.strip().str.upper()
        gnss = gnss[sig_str == "GPS_L1"].copy()
    elif "ConstellationType" in gnss.columns:
        gnss = gnss[gnss["ConstellationType"] == 1].copy()
    audit["gps_l1_rows"] = int(len(gnss))
    print(f"[Audit] After GPS_L1 filter: {len(gnss)} rows")

    required_cols = [
        time_col_gnss, "Svid", "Cn0DbHz", "SvElevationDegrees", "SvAzimuthDegrees",
        "RawPseudorangeMeters", "RawPseudorangeUncertaintyMeters",
        "SvPositionXEcefMeters", "SvPositionYEcefMeters", "SvPositionZEcefMeters",
        "SvClockBiasMeters",
    ]
    missing_req = [c for c in required_cols if c not in gnss.columns]
    if missing_req:
        raise ValueError(f"Missing required GSDC columns: {missing_req}")

    for opt_col in ["IsrbMeters", "IonosphericDelayMeters", "TroposphericDelayMeters"]:
        gnss[opt_col] = gnss[opt_col].fillna(0.0) if opt_col in gnss.columns else 0.0

    before_na = len(gnss)
    gnss = gnss.dropna(subset=required_cols).copy()
    audit["dropped_missing_rows"] = int(before_na - len(gnss))

    before_dup = len(gnss)
    gnss = gnss.drop_duplicates(subset=[time_col_gnss, "Svid"]).copy()
    audit["dropped_duplicate_rows"] = int(before_dup - len(gnss))

    before_phys = len(gnss)
    valid_mask = (
        (gnss["SvElevationDegrees"] >= min_elevation_deg)
        & (gnss["SvElevationDegrees"] <= 90.0)
        & (gnss["Cn0DbHz"] > 5.0)
        & (gnss["RawPseudorangeUncertaintyMeters"] > 0.0)
        & (gnss["RawPseudorangeUncertaintyMeters"] < 500.0)
    )
    gnss = gnss[valid_mask].copy()
    audit["dropped_low_elev_or_invalid"] = int(before_phys - len(gnss))
    print(f"[Audit] After missing/dup/physical filters: {len(gnss)} rows")

    gnss["CorrectedPseudorangeMeters"] = (
        gnss["RawPseudorangeMeters"]
        + gnss["SvClockBiasMeters"]
        - gnss["IsrbMeters"]
        - gnss["IonosphericDelayMeters"]
        - gnss["TroposphericDelayMeters"]
    )

    # Clean Ground Truth (fill missing altitude with median or 0 instead of dropping everything)
    gt = gt.dropna(subset=[time_col_gt, "LatitudeDegrees", "LongitudeDegrees"]).copy()
    if alt_col_gt is not None:
        med_alt = gt[alt_col_gt].median()
        gt["_AltM"] = gt[alt_col_gt].fillna(0.0 if pd.isna(med_alt) else med_alt)
    else:
        gt["_AltM"] = 0.0

    gt_ecef = lla_to_ecef(gt["LatitudeDegrees"].values, gt["LongitudeDegrees"].values, gt["_AltM"].values)
    gt["GtXEcef"], gt["GtYEcef"], gt["GtZEcef"] = gt_ecef[:, 0], gt_ecef[:, 1], gt_ecef[:, 2]

    # Force identical int64 timestamp dtype before merge_asof
    gnss[time_col_gnss] = pd.to_numeric(gnss[time_col_gnss], errors="coerce").dropna().astype("int64")
    gt[time_col_gt] = pd.to_numeric(gt[time_col_gt], errors="coerce").dropna().astype("int64")
    gnss = gnss.sort_values(time_col_gnss).reset_index(drop=True)
    gt = gt.sort_values(time_col_gt).reset_index(drop=True)

    print(f"[Audit] GNSS time range: {gnss[time_col_gnss].min()} -> {gnss[time_col_gnss].max()}")
    print(f"[Audit] GT   time range: {gt[time_col_gt].min()} -> {gt[time_col_gt].max()}")

    merged = pd.merge_asof(
        gnss,
        gt[[time_col_gt, "LatitudeDegrees", "LongitudeDegrees", "_AltM", "GtXEcef", "GtYEcef", "GtZEcef"]],
        left_on=time_col_gnss,
        right_on=time_col_gt,
        direction="nearest",
        tolerance=1000,
    )

    before_gt = len(merged)
    merged = merged.dropna(subset=["GtXEcef", "GtYEcef", "GtZEcef"]).copy()
    audit["dropped_unmatched_gt_rows"] = int(before_gt - len(merged))
    print(f"[Audit] After GT timestamp merge (<=1000 ms): {len(merged)} rows")

    if len(merged) == 0:
        raise RuntimeError(
            "0 rows matched between device_gnss.csv and ground_truth.csv!\n"
            "Check the GNSS vs. GT time ranges printed above — both CSVs MUST come from\n"
            "the EXACT same train/<drive_id>/<phone_name>/ folder."
        )

    epoch_counts = merged.groupby(time_col_gnss)["Svid"].transform("count")
    before_sat = len(merged)
    merged = merged[epoch_counts >= min_sats_per_epoch].copy().reset_index(drop=True)
    audit["dropped_insufficient_sats"] = int(before_sat - len(merged))
    print(f"[Audit] Final clean rows (>= {min_sats_per_epoch} sats/epoch): {len(merged)} rows across {merged[time_col_gnss].nunique()} epochs")

    sv_xyz = merged[["SvPositionXEcefMeters", "SvPositionYEcefMeters", "SvPositionZEcefMeters"]].values
    gt_xyz = merged[["GtXEcef", "GtYEcef", "GtZEcef"]].values
    true_range = np.linalg.norm(sv_xyz - gt_xyz, axis=1)
    merged["RawClockPlusErr"] = merged["CorrectedPseudorangeMeters"] - true_range
    epoch_clk_med = merged.groupby(time_col_gnss)["RawClockPlusErr"].transform("median")
    merged["TruePseudorangeErrorMeters"] = merged["RawClockPlusErr"] - epoch_clk_med
    merged["Label"] = np.where(np.abs(merged["TruePseudorangeErrorMeters"]) > multipath_threshold_m, 1, -1)

    init_res = np.zeros(len(merged), dtype=float)
    wls_cols = ["WlsPositionXEcefMeters", "WlsPositionYEcefMeters", "WlsPositionZEcefMeters"]
    has_wls = all(c in merged.columns for c in wls_cols)

    for _, grp in merged.groupby(time_col_gnss, sort=False):
        idx = grp.index.values
        sv_p = grp[["SvPositionXEcefMeters", "SvPositionYEcefMeters", "SvPositionZEcefMeters"]].values
        pr_c = grp["CorrectedPseudorangeMeters"].values
        x0 = grp[wls_cols].values[0] if (has_wls and np.all(np.isfinite(grp[wls_cols].values[0]))) else None
        _, res = quick_baseline_residuals(sv_p, pr_c, x0=x0)
        init_res[idx] = res

    merged["InitResidualMeters"] = init_res
    merged["AbsInitResidualMeters"] = np.abs(init_res)
    merged["SinElevation"] = np.sin(np.deg2rad(merged["SvElevationDegrees"].values))
    merged = merged.rename(columns={time_col_gnss: "EpochMillis"})

    unique_epochs = merged["EpochMillis"].unique()
    rng = np.random.default_rng(random_state)
    shuffled_epochs = rng.permutation(unique_epochs)
    n_test_epochs = max(1, int(round(len(unique_epochs) * test_size)))
    test_epochs = set(shuffled_epochs[:n_test_epochs])

    train_df = merged[~merged["EpochMillis"].isin(test_epochs)].copy().reset_index(drop=True)
    test_df = merged[merged["EpochMillis"].isin(test_epochs)].copy().reset_index(drop=True)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[FEATURE_COLUMNS].values)
    X_test = scaler.transform(test_df[FEATURE_COLUMNS].values)
    y_train = train_df["Label"].values.astype(int)
    y_test = test_df["Label"].values.astype(int)

    audit.update({
        "final_observations": int(len(merged)),
        "final_epochs": int(len(unique_epochs)),
        "total_los": int((merged["Label"] == -1).sum()),
        "total_nlos": int((merged["Label"] == 1).sum()),
        "train_observations": int(len(train_df)),
        "train_epochs": int(train_df["EpochMillis"].nunique()),
        "train_los": int((y_train == -1).sum()),
        "train_nlos": int((y_train == 1).sum()),
        "test_observations": int(len(test_df)),
        "test_epochs": int(test_df["EpochMillis"].nunique()),
        "test_los": int((y_test == -1).sum()),
        "test_nlos": int((y_test == 1).sum()),
        "multipath_threshold_m": float(multipath_threshold_m),
        "pca_applied": False,
        "feature_count": len(FEATURE_COLUMNS),
    })

    ref_row = merged.iloc[0]
    ref_origin = {
        "lat_deg": float(ref_row["LatitudeDegrees"]),
        "lon_deg": float(ref_row["LongitudeDegrees"]),
        "ecef": np.array([ref_row["GtXEcef"], ref_row["GtYEcef"], ref_row["GtZEcef"]], dtype=float),
    }

    return {
        "df": merged, "train_df": train_df, "test_df": test_df,
        "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
        "scaler": scaler, "audit": audit, "ref_origin": ref_origin,
        "feature_names": FEATURE_COLUMNS,
    }