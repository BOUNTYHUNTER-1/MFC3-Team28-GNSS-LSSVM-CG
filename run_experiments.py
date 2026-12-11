# ==============================================================================
# BLOCK 1: IMPORTS
# Ties together data ingestion, scratch & library SVM/LS-SVM/CG models,
# baseline comparators, metric evaluators, and dual-mode plotting.
# ==============================================================================
import argparse
import json
import os
import platform
import time
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.svm import SVC

from data_loader import load_gsdc_gps_l1, ecef_to_enu
from solvers_scratch import (
    ScratchLinearSVM,
    FixedSizeLSSVM_CG,
    solve_epoch_standard_gps,
    solve_epoch_minimal_qr_wls,
    compute_adaptive_svm_weights,
    solve_epoch_adaptive_cg,
)
from plots import generate_all_plots


# ==============================================================================
# BLOCK 2: MULTIPATH / NLOS CLASSIFICATION METRIC EVALUATOR
# Computes Accuracy, Precision, Recall, F1 (with Multipath/NLOS = +1 as the
# positive class), and exact 2x2 confusion matrix counts on the held-out split.
# ==============================================================================
def evaluate_classifier(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[-1, 1])
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": cm.tolist(),
    }


# ==============================================================================
# BLOCK 3: EPOCH-BY-EPOCH 3D POSITIONING EVALUATOR
# Estimates receiver coordinates for every held-out test epoch across all 6
# methods, converts ECEF coordinates to local ENU meters, and computes 50th
# percentile horizontal error, 95th percentile horizontal error, and 3D RMSE.
# ==============================================================================
def evaluate_positioning(test_df, ref_origin, score_map):
    gt_ecef_list = []
    est_ecef = {name: [] for name in ["Standard GPS Baseline", "Minimal QR-WLS", *score_map.keys()]}
    solve_times = {name: 0.0 for name in est_ecef.keys()}

    test_df_sorted = test_df.sort_values("EpochMillis")
    for _, grp in test_df_sorted.groupby("EpochMillis", sort=True):
        idx = grp.index.values
        sv_pos = grp[["SvPositionXEcefMeters", "SvPositionYEcefMeters", "SvPositionZEcefMeters"]].values
        pr_corr = grp["CorrectedPseudorangeMeters"].values
        elev = grp["SvElevationDegrees"].values
        cn0 = grp["Cn0DbHz"].values
        unc = grp["RawPseudorangeUncertaintyMeters"].values
        gt_ecef_list.append(grp[["GtXEcef", "GtYEcef", "GtZEcef"]].values[0])

        # 1. Standard Unweighted GPS Baseline
        t0 = time.perf_counter()
        x_base = solve_epoch_standard_gps(sv_pos, pr_corr)
        solve_times["Standard GPS Baseline"] += time.perf_counter() - t0
        est_ecef["Standard GPS Baseline"].append(x_base)

        # 2. Minimal 1-Line QR-WLS Baseline
        t0 = time.perf_counter()
        x_qr = solve_epoch_minimal_qr_wls(sv_pos, pr_corr, elev, cn0, unc, x0=x_base)
        solve_times["Minimal QR-WLS"] += time.perf_counter() - t0
        est_ecef["Minimal QR-WLS"].append(x_qr)

        # 3–6. Adaptive SVM / LS-SVM Weighting + Scratch CG Positioning Fixes
        for name, full_scores in score_map.items():
            w_adapt = compute_adaptive_svm_weights(full_scores[idx], unc)
            t0 = time.perf_counter()
            x_est = solve_epoch_adaptive_cg(sv_pos, pr_corr, w_adapt, x0=x_base)
            solve_times[name] += time.perf_counter() - t0
            est_ecef[name].append(x_est)

    gt_enu = ecef_to_enu(np.array(gt_ecef_list), ref_origin["lat_deg"], ref_origin["lon_deg"], ref_origin["ecef"])
    pos_summary, est_enu_dict, horiz_err_dict = {}, {}, {}

    for name, pts in est_ecef.items():
        enu = ecef_to_enu(np.array(pts), ref_origin["lat_deg"], ref_origin["lon_deg"], ref_origin["ecef"])
        diff_enu = enu - gt_enu
        h_err = np.sqrt(diff_enu[:, 0] ** 2 + diff_enu[:, 1] ** 2)
        err_3d = np.linalg.norm(diff_enu, axis=1)

        est_enu_dict[name] = enu
        horiz_err_dict[name] = h_err
        pos_summary[name] = {
            "h50_m": float(np.percentile(h_err, 50)),
            "h95_m": float(np.percentile(h_err, 95)),
            "mean_h_m": float(np.mean(h_err)),
            "rmse_3d_m": float(np.sqrt(np.mean(err_3d ** 2))),
            "positioning_time_s": float(solve_times[name]),
        }

    return pos_summary, gt_enu, est_enu_dict, horiz_err_dict


# ==============================================================================
# BLOCK 4: FULL EXPERIMENTAL PIPELINE ORCHESTRATOR
# Trains all 4 SVM/LS-SVM models on identical features (no PCA), logs CG
# diagnostics, runs positioning evaluation, exports experiment_results.json,
# generates all 8 plots (colour + B&W), and prints clean summary tables.
# ==============================================================================
def run_pipeline(
    gnss_csv,
    gt_csv,
    out_dir="outputs",
    C=1.0,
    gamma_lssvm=10.0,
    n_landmarks=200,
    cg_tol=1e-8,
    svm_epochs=3000,
    mp_thresh=10.0,
):
    os.makedirs(out_dir, exist_ok=True)

    # --- 4.1 Load and audit real GPS L1 dataset ---
    data = load_gsdc_gps_l1(gnss_csv, gt_csv, multipath_threshold_m=mp_thresh)
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]

    # --- 4.2 Train Scratch Linear SVM ---
    scratch_svm = ScratchLinearSVM(C=C, lr=1e-4, epochs=svm_epochs).fit(X_train, y_train)
    pred_scratch = scratch_svm.predict(X_test)
    scores_scratch = scratch_svm.decision_function(X_test)

    # --- 4.3 Train scikit-learn Library Linear SVC & RBF SVC ---
    t0 = time.perf_counter()
    lib_lin = SVC(kernel="linear", C=C, random_state=42).fit(X_train, y_train)
    t_lib_lin = time.perf_counter() - t0
    pred_lib_lin, scores_lib_lin = lib_lin.predict(X_test), lib_lin.decision_function(X_test)

    t0 = time.perf_counter()
    lib_rbf = SVC(kernel="rbf", C=C, gamma="scale", random_state=42).fit(X_train, y_train)
    t_lib_rbf = time.perf_counter() - t0
    pred_lib_rbf, scores_lib_rbf = lib_rbf.predict(X_test), lib_rbf.decision_function(X_test)

    # --- 4.4 Train Proposed Fixed-Size LS-SVM solved via Scratch CG & SciPy CG ---
    lssvm_cg = FixedSizeLSSVM_CG(
        gamma_reg=gamma_lssvm, n_landmarks=n_landmarks, cg_tol=cg_tol, max_iter=1000, random_state=42
    ).fit(X_train, y_train)
    pred_lssvm, scores_lssvm = lssvm_cg.predict(X_test), lssvm_cg.decision_function(X_test)

    # --- 4.5 Evaluate classification & downstream positioning accuracy ---
    classification_results = {
        "Scratch Linear SVM": evaluate_classifier(y_test, pred_scratch),
        "Library Linear SVM": evaluate_classifier(y_test, pred_lib_lin),
        "Library RBF SVM": evaluate_classifier(y_test, pred_lib_rbf),
        "CG-Solved LS-SVM": evaluate_classifier(y_test, pred_lssvm),
    }

    score_map = {
        "Scratch Linear SVM": scores_scratch,
        "Library Linear SVM": scores_lib_lin,
        "Library RBF SVM": scores_lib_rbf,
        "CG-Solved LS-SVM": scores_lssvm,
    }

    pos_summary, gt_enu, est_enu_dict, horiz_err_dict = evaluate_positioning(
        data["test_df"], data["ref_origin"], score_map
    )

    # --- 4.6 Save complete JSON report of all metrics & diagnostics ---
    obj_hist = scratch_svm.obj_history
    results = {
        "metadata": {
            "team_number": 28,
            "authors": ["Kevin Crispin (BL.SC.U4AIE25129)", "Rahul R (BL.SC.U4AIE25142)"],
            "guide": "Dr. Mamatha T.M. (tm_mamatha@blr.amrita.edu)",
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "audit": data["audit"],
        "hyperparameters": {
            "C": C, "svm_epochs": svm_epochs, "gamma_lssvm": gamma_lssvm,
            "n_landmarks": n_landmarks, "cg_tol": cg_tol, "multipath_threshold_m": mp_thresh,
        },
        "scratch_svm_summary": {
            "initial_objective": float(obj_hist[0]),
            "final_objective": float(obj_hist[-1]),
            "reduction_pct": float((1.0 - obj_hist[-1] / max(obj_hist[0], 1e-12)) * 100.0),
            "last_five_objectives": [float(v) for v in obj_hist[-5:]],
            "fit_time_s": float(scratch_svm.fit_time),
        },
        "solver_times_s": {
            "Scratch Linear SVM fit": float(scratch_svm.fit_time),
            "Library Linear SVC fit": float(t_lib_lin),
            "Library RBF SVC fit": float(t_lib_rbf),
            "Scratch CG solve": float(lssvm_cg.cg_diagnostics["scratch_cg_time_s"]),
            "SciPy CG solve": float(lssvm_cg.cg_diagnostics["scipy_cg_time_s"]),
        },
        "cg_diagnostics": lssvm_cg.cg_diagnostics,
        "classification": classification_results,
        "positioning": pos_summary,
    }

    with open(os.path.join(out_dir, "experiment_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # --- 4.7 Generate all 8 figures in Colour and Black & White ---
    artifacts = {
        "svm_obj_history": obj_hist,
        "gt_enu": gt_enu,
        "est_enu_dict": est_enu_dict,
        "horiz_err_dict": horiz_err_dict,
    }
    generate_all_plots(out_dir, data, results, artifacts)

    # --- 4.8 Print crisp terminal summary tables ---
    print("\n=== DATASET CLEANING AUDIT (NO PCA) ===")
    for k, v in data["audit"].items():
        print(f"  {k}: {v}")

    print("\n=== CONJUGATE GRADIENT DIAGNOSTICS ===")
    for k, v in lssvm_cg.cg_diagnostics.items():
        if k != "residual_history":
            print(f"  {k}: {v}")

    print("\n=== MULTIPATH/NLOS CLASSIFICATION RESULTS ===")
    for m, vals in classification_results.items():
        print(f"  {m:20s} | Acc={vals['accuracy']*100:.2f}% | Prec={vals['precision']*100:.2f}% | Rec={vals['recall']*100:.2f}% | F1={vals['f1']*100:.2f}%")

    print("\n=== SINGLE-FREQUENCY POSITIONING ACCURACY (HELD-OUT EPOCHS) ===")
    for m, vals in pos_summary.items():
        print(f"  {m:22s} | H50={vals['h50_m']:.2f} m | H95={vals['h95_m']:.2f} m | 3D RMSE={vals['rmse_3d_m']:.2f} m")

    return results, data, artifacts


# ==============================================================================
# BLOCK 5: COMMAND-LINE ENTRY POINT
# Allows running experiments cleanly from VS Code terminal or Google Colab.
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MFC-3 Team 28: GPS L1 LS-SVM + Conjugate Gradient Pipeline")
    parser.add_argument("--gnss_csv", type=str, required=True, help="Path to GSDC device_gnss.csv")
    parser.add_argument("--gt_csv", type=str, required=True, help="Path to GSDC ground_truth.csv")
    parser.add_argument("--out_dir", type=str, default="outputs", help="Output folder for JSON and plots")
    parser.add_argument("--mp_thresh", type=float, default=10.0, help="Multipath/NLOS error threshold in meters")
    args = parser.parse_args()
    run_pipeline(args.gnss_csv, args.gt_csv, out_dir=args.out_dir, mp_thresh=args.mp_thresh)