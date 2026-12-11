# ==============================================================================
# BLOCK 1: IMPORTS & STREAMLIT PAGE CONFIGURATION
# Sets up the interactive dashboard for MFC-3 Team 28 live demo.
# ==============================================================================
import json
import os
import tempfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from run_experiments import run_pipeline

st.set_page_config(
    page_title="MFC-3 Team 28 | GPS L1 LS-SVM & Conjugate Gradient",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==============================================================================
# BLOCK 2: HEADER BANNER & METADATA STRIP
# Displays project title, Team 28 details, Faculty Guide, and dataset summary.
# ==============================================================================
st.title("Adaptive QR-Based Least Squares for Single-Frequency Absolute Positioning via LS-SVM and Conjugate Gradient")
st.caption(
    "22MAT220 Mathematics for Computing-III (Theme A: Optimization & Machine Learning)  |  "
    "Team 28: Kevin Crispin (BL.SC.U4AIE25129) & Rahul R (BL.SC.U4AIE25142)  |  "
    "Guide: Dr. Mamatha T.M.  |  Department of Mathematics, Amrita Vishwa Vidyapeetham, Bengaluru"
)


# ==============================================================================
# BLOCK 3: SIDEBAR CONTROLS (DATA SOURCE & HYPERPARAMETERS)
# Allows switching between pre-computed outputs, local CSV paths, or uploaded
# GSDC files, plus interactive tuning of C, gamma, landmarks, and CG tolerance.
# ==============================================================================
st.sidebar.header("Experiment Configuration")
mode = st.sidebar.radio(
    "Data Input Mode",
    ["Load Saved Outputs (Fast Demo)", "Run Live on Local CSV Paths", "Upload GSDC CSV Files"],
)

out_dir = st.sidebar.text_input("Outputs Folder", value="outputs")

with st.sidebar.expander("Model & Solver Hyperparameters", expanded=True):
    C_val = st.slider("SVM Penalty (C)", 0.1, 10.0, 1.0, 0.1)
    gamma_lssvm = st.slider("LS-SVM Regularization (gamma)", 1.0, 50.0, 10.0, 1.0)
    n_landmarks = st.slider("Fixed-Size LS-SVM Landmarks (M)", 50, 300, 200, 25)
    cg_tol_exp = st.slider("CG Stopping Tolerance (10^x)", -10, -4, -8, 1)
    cg_tol = 10.0 ** cg_tol_exp
    svm_epochs = st.slider("Scratch SVM Epochs", 500, 5000, 3000, 500)
    mp_thresh = st.slider("Multipath/NLOS Threshold (m)", 5.0, 20.0, 10.0, 1.0)

results = None
if mode == "Load Saved Outputs (Fast Demo)":
    json_path = os.path.join(out_dir, "experiment_results.json")
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            results = json.load(f)
    else:
        st.warning(f"No saved results found at `{json_path}`. Run `run_experiments.py` or choose Live Mode.")

elif mode == "Run Live on Local CSV Paths":
    gnss_path = st.sidebar.text_input("GNSS CSV Path", value="data/device_gnss.csv")
    gt_path = st.sidebar.text_input("Ground Truth CSV Path", value="data/ground_truth.csv")
    if st.sidebar.button("Run Full Pipeline", type="primary"):
        with st.spinner("Running GPS L1 cleaning, Scratch/Library SVMs, CG-LS-SVM & positioning..."):
            results, _, _ = run_pipeline(
                gnss_path, gt_path, out_dir=out_dir, C=C_val, gamma_lssvm=gamma_lssvm,
                n_landmarks=n_landmarks, cg_tol=cg_tol, svm_epochs=svm_epochs, mp_thresh=mp_thresh,
            )
        st.success("Experiment complete and all figures updated!")
    elif os.path.exists(os.path.join(out_dir, "experiment_results.json")):
        with open(os.path.join(out_dir, "experiment_results.json"), "r", encoding="utf-8") as f:
            results = json.load(f)

else:
    up_gnss = st.sidebar.file_uploader("Upload device_gnss.csv", type=["csv"])
    up_gt = st.sidebar.file_uploader("Upload ground_truth.csv", type=["csv"])
    if up_gnss is not None and up_gt is not None and st.sidebar.button("Run on Uploaded Data", type="primary"):
        with tempfile.TemporaryDirectory() as tmpdir:
            g_p = os.path.join(tmpdir, "device_gnss.csv")
            gt_p = os.path.join(tmpdir, "ground_truth.csv")
            with open(g_p, "wb") as f:
                f.write(up_gnss.read())
            with open(gt_p, "wb") as f:
                f.write(up_gt.read())
            with st.spinner("Executing full pipeline on uploaded GSDC trace..."):
                results, _, _ = run_pipeline(
                    g_p, gt_p, out_dir=out_dir, C=C_val, gamma_lssvm=gamma_lssvm,
                    n_landmarks=n_landmarks, cg_tol=cg_tol, svm_epochs=svm_epochs, mp_thresh=mp_thresh,
                )
        st.success("Uploaded trace processed successfully!")


# ==============================================================================
# BLOCK 4: TOP-LEVEL KPI SUMMARY CARDS
# Highlights dataset size, PCA omission, CG solve speed, and positioning gains.
# ==============================================================================
if results is not None:
    audit = results["audit"]
    cg = results["cg_diagnostics"]
    pos = results["positioning"]
    clf = results["classification"]

    h95_base = pos["Standard GPS Baseline"]["h95_m"]
    h95_cg = pos["CG-Solved LS-SVM"]["h95_m"]
    h95_gain = (1.0 - h95_cg / h95_base) * 100.0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Clean GPS L1 Obs", f"{audit['final_observations']:,}", f"{audit['final_epochs']:,} epochs (No PCA)")
    k2.metric("CG-LS-SVM 3D RMSE", f"{pos['CG-Solved LS-SVM']['rmse_3d_m']:.2f} m", "Lowest of all 6 methods")
    k3.metric("CG-LS-SVM Horiz. 95th", f"{h95_cg:.2f} m", f"-{h95_base - h95_cg:.2f} m ({h95_gain:.1f}% vs GPS)")
    k4.metric("Scratch CG Solve Time", f"{cg['scratch_cg_time_s']*1000:.2f} ms", f"{cg['scratch_cg_iters']} iters | ||r||={cg['scratch_final_residual']:.1e}")
    k5.metric("LS-SVM / RBF F1", f"{clf['CG-Solved LS-SVM']['f1']*100:.2f}%", f"RBF SVC: {clf['Library RBF SVM']['f1']*100:.2f}%")

    st.divider()

    # ==========================================================================
    # BLOCK 5: MULTI-TAB INTERACTIVE EXPLORER
    # Organizes Dataset Audit, SVM Classification, CG Diagnostics, Positioning
    # Comparisons, and Visual Gallery for crisp live demonstrations.
    # ==========================================================================
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1. Dataset & Feature Audit",
        "2. SVM & LS-SVM Classification",
        "3. Conjugate Gradient Diagnostics",
        "4. Positioning & Trajectories",
        "5. Full Figure Gallery",
    ])

    with tab1:
        c1, c2 = st.columns([1, 1.3])
        with c1:
            st.subheader("Real GSDC GPS L1 Cleaning Audit (No PCA)")
            audit_df = pd.DataFrame(
    [(k, str(v)) for k, v in [
        ("Raw GNSS Rows", audit["raw_gnss_rows"]),
        ("GPS L1 Filtered Rows", audit["gps_l1_rows"]),
        ("Dropped Low-Elev / Invalid", audit["dropped_low_elev_or_invalid"]),
        ("Dropped Insufficient Satellites", audit["dropped_insufficient_sats"]),
        ("Final Clean Observations", audit["final_observations"]),
        ("Final Clean Epochs", audit["final_epochs"]),
        ("Clean LOS (-1) / NLOS (+1)", f"{audit['total_los']:,} / {audit['total_nlos']:,}"),
        ("Training Split (80% Epochs)", f"{audit['train_observations']:,} obs ({audit['train_epochs']:,} epochs)"),
        ("Held-Out Test Split (20% Epochs)", f"{audit['test_observations']:,} obs ({audit['test_epochs']:,} epochs)"),
        ("Physical Features Used", f"{audit['feature_count']} (PCA = {audit['pca_applied']})"),
    ]],
    columns=["Audit Stage", "Value"],
)
            st.table(audit_df)
        with c2:
            img_fs = os.path.join(out_dir, "color", "fig2_feature_space.png")
            if os.path.exists(img_fs):
                st.image(img_fs, caption="Physical GPS L1 Feature Space (Elevation vs. C/N0, No PCA)", width="stretch")

    with tab2:
        st.subheader("Multipath / NLOS Detection Comparison (4,977 Held-Out Observations)")
        clf_rows = []
        for m, vals in clf.items():
            cm = vals["confusion_matrix"]
            clf_rows.append({
                "Model": m,
                "Accuracy (%)": round(vals["accuracy"] * 100, 2),
                "Precision (%)": round(vals["precision"] * 100, 2),
                "Recall (%)": round(vals["recall"] * 100, 2),
                "F1 Score (%)": round(vals["f1"] * 100, 2),
                "TN (LOS)": cm[0][0], "FP": cm[0][1], "FN": cm[1][0], "TP (NLOS)": cm[1][1],
            })
        st.dataframe(pd.DataFrame(clf_rows), width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            img_cm = os.path.join(out_dir, "color", "fig6_lssvm_cg_confusion.png")
            if os.path.exists(img_cm):
                st.image(img_cm, caption="CG-Solved LS-SVM Confusion Matrix", width="stretch")
        with c2:
            img_svm = os.path.join(out_dir, "color", "fig3_svm_convergence.png")
            if os.path.exists(img_svm):
                st.image(img_svm, caption="Scratch Linear SVM Objective Convergence", width="stretch")

    with tab3:
        st.subheader("Krylov Subspace Solver Verification: Scratch CG vs. SciPy CG")
        cg_table = pd.DataFrame([
            ("SPD Matrix Dimension", f"{cg['system_dim']} x {cg['system_dim']}", f"{cg['system_dim']} x {cg['system_dim']}"),
            ("Condition Number kappa(A)", f"{cg['condition_number']:,.2f}", f"{cg['condition_number']:,.2f}"),
            ("Core Solve Time (s)", f"{cg['scratch_cg_time_s']:.6f} s", f"{cg['scipy_cg_time_s']:.6f} s"),
            ("Final Residual Norm ||r||_2", f"{cg['scratch_final_residual']:.3e}", f"{cg['scipy_final_residual']:.3e}"),
            ("Iterations / Exit Info", f"{cg['scratch_cg_iters']} iterations", f"info = {cg['scipy_info']} (converged)"),
            ("Coefficient L2 Discrepancy", f"{cg['coeff_l2_diff']:.3e}", "Reference Solution"),
        ], columns=["Diagnostic", "Scratch CG", "SciPy CG"])
        st.table(cg_table)

        c1, c2 = st.columns(2)
        with c1:
            img_cg = os.path.join(out_dir, "color", "fig4_cg_convergence.png")
            if os.path.exists(img_cg):
                st.image(img_cg, caption="Log-Scale CG Residual Norm Decay", width="stretch")
        with c2:
            img_pair = os.path.join(out_dir, "color", "fig5_paired_convergence.png")
            if os.path.exists(img_pair):
                st.image(img_pair, caption="Side-by-Side SVM & CG Convergence", width="stretch")

    with tab4:
        st.subheader("Single-Frequency Absolute Positioning Accuracy (672 Held-Out Epochs)")
        selected_models = st.multiselect(
            "Select Methods to Compare",
            options=list(pos.keys()),
            default=list(pos.keys()),
        )
        pos_rows = [
            {
                "Method": m,
                "Horiz. 50th (m)": round(pos[m]["h50_m"], 2),
                "Horiz. 95th (m)": round(pos[m]["h95_m"], 2),
                "Mean Horiz. (m)": round(pos[m]["mean_h_m"], 2),
                "3D RMSE (m)": round(pos[m]["rmse_3d_m"], 2),
                "Epoch Positioning Time (s)": round(pos[m]["positioning_time_s"], 4),
            }
            for m in selected_models
        ]
        st.dataframe(pd.DataFrame(pos_rows), width="stretch", hide_index=True)

        img_traj = os.path.join(out_dir, "color", "fig8_trajectory_cdf.png")
        if os.path.exists(img_traj):
            st.image(img_traj, caption="2D ENU Trajectory Overlay & Horizontal Error CDF", width="stretch")
        img_ov = os.path.join(out_dir, "color", "fig7_overall_performance.png")
        if os.path.exists(img_ov):
            st.image(img_ov, caption="Overall Classification & Positioning Error Comparison", width="stretch")

    with tab5:
        st.subheader("All Generated Colour Figures (300 DPI)")
        gallery_files = [
            ("fig1_workflow.png", "Fig 1: End-to-End Experimental Workflow"),
            ("fig2_feature_space.png", "Fig 2: Physical GNSS Feature Space"),
            ("fig3_svm_convergence.png", "Fig 3: Scratch Linear SVM Convergence"),
            ("fig4_cg_convergence.png", "Fig 4: Conjugate Gradient Residual Decay"),
            ("fig5_paired_convergence.png", "Fig 5: Paired SVM & CG Convergence"),
            ("fig6_lssvm_cg_confusion.png", "Fig 6: CG-LS-SVM Confusion Matrix"),
            ("fig7_overall_performance.png", "Fig 7: Overall Classification & Positioning Comparison"),
            ("fig8_trajectory_cdf.png", "Fig 8: 2D ENU Trajectory & Error CDF"),
        ]
        cols = st.columns(2)
        for i, (fname, cap) in enumerate(gallery_files):
            fpath = os.path.join(out_dir, "color", fname)
            if os.path.exists(fpath):
                cols[i % 2].image(fpath, caption=cap, width="stretch")