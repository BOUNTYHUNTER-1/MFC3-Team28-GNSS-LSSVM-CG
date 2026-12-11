# ==============================================================================
# BLOCK 1: IMPORTS, GLOBAL MATPLOTLIB STYLING & DUAL PALETTE (COLOR + B&W)
# Configures large, publication-grade typography (300 DPI) and automatically
# saves every figure in BOTH colour (for PPT, UI, and final report colour sheet)
# and high-contrast grayscale (for black-and-white back-to-back report print).
# ==============================================================================
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import gaussian_kde

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def _palette(bw=False):
    if bw:
        return {
            "c1": "#111111", "c2": "#4D4D4D", "c3": "#808080", "c4": "#B3B3B3",
            "los": "#7A7A7A", "nlos": "#111111", "cmap": "Greys",
            "box_bg": "#F2F2F2", "box_edge": "#222222", "accent_bg": "#D9D9D9",
        }
    return {
        "c1": "#1F77B4", "c2": "#FF7F0E", "c3": "#2CA02C", "c4": "#D62728",
        "los": "#1F77B4", "nlos": "#D62728", "cmap": "viridis",
        "box_bg": "#EEF4FA", "box_edge": "#1B4F72", "accent_bg": "#D4EFDF",
    }


def _save_both(plot_fn, filename, out_dir, **kwargs):
    os.makedirs(os.path.join(out_dir, "color"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "bw"), exist_ok=True)
    for bw, sub in [(False, "color"), (True, "bw")]:
        fig = plot_fn(bw=bw, **kwargs)
        fig.savefig(os.path.join(out_dir, sub, filename), dpi=300, bbox_inches="tight")
        plt.close(fig)


# ==============================================================================
# BLOCK 2: FIGURE 1 — DIRECTED EXPERIMENTAL & POSITIONING WORKFLOW FLOWCHART
# Visualizes the shared GPS L1 preprocessing (no PCA) branching into baselines,
# SVM classifiers, and the proposed CG-Solved LS-SVM positioning pipeline.
# ==============================================================================
def _fig_workflow(bw=False):
    pal = _palette(bw)
    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10.5)
    ax.axis("off")

    def draw_box(x, y, w, h, text, bg=None, bold=False):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.15",
            facecolor=bg or pal["box_bg"], edgecolor=pal["box_edge"], linewidth=1.4
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=10, fontweight="bold" if bold else "normal", color="#111111"
        )

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.4, color=pal["box_edge"]))

    draw_box(1.5, 9.3, 7.0, 0.85, "Real GSDC GPS L1 Dataset (device_gnss.csv + ground_truth.csv)", bold=True)
    draw_box(1.5, 8.0, 7.0, 0.85, "Cleaning Audit: GPS L1 Filter, Deduplication & Atmospheric Corrections")
    draw_box(1.5, 6.7, 7.0, 0.85, "Epoch-Grouped 80:20 Split (seed=42) & Train-Only Feature Scaling (NO PCA)")
    arrow(5.0, 9.3, 5.0, 8.85)
    arrow(5.0, 8.0, 5.0, 7.55)

    draw_box(0.3, 4.7, 2.8, 1.15, "Baselines\nStandard GPS Baseline\nMinimal QR-WLS")
    draw_box(3.55, 4.7, 2.9, 1.15, "SVM Classifiers\nScratch Linear SVM\nLibrary Linear & RBF SVC")
    draw_box(6.9, 4.7, 2.8, 1.15, "Proposed Pipeline\nFixed-Size LS-SVM\nScratch CG vs. SciPy CG", bg=pal["accent_bg"], bold=True)
    arrow(3.2, 6.7, 1.7, 5.85)
    arrow(5.0, 6.7, 5.0, 5.85)
    arrow(6.8, 6.7, 8.3, 5.85)

    draw_box(2.0, 2.9, 6.0, 0.95, "Adaptive Multipath Down-Weighting & CG Positioning Update")
    arrow(1.7, 4.7, 3.2, 3.85)
    arrow(5.0, 4.7, 5.0, 3.85)
    arrow(8.3, 4.7, 6.8, 3.85)

    draw_box(1.2, 1.2, 7.6, 0.95, "Held-Out Evaluation: Classification (F1/Confusion), CG Diagnostics & 2D/3D ENU Error", bg=pal["accent_bg"], bold=True)
    arrow(5.0, 2.9, 5.0, 2.15)

    ax.set_title("End-to-End Experimental and Positioning Workflow", pad=8)
    return fig


# ==============================================================================
# BLOCK 3: FIGURE 2 — PHYSICAL GNSS FEATURE SPACE DISTRIBUTION (NO PCA)
# Plots Satellite Elevation vs. C/N0 with KDE density contours showing how
# clean LOS signals cluster separately from degraded Multipath/NLOS signals.
# ==============================================================================
def _fig_feature_space(bw=False, df=None):
    pal = _palette(bw)
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    los = df[df["Label"] == -1]
    nlos = df[df["Label"] == 1]

    los_s = los.sample(min(2500, len(los)), random_state=42)
    nlos_s = nlos.sample(min(2500, len(nlos)), random_state=42)

    ax.scatter(los_s["SvElevationDegrees"], los_s["Cn0DbHz"], s=14, alpha=0.35, color=pal["los"], marker="o", label="Clean LOS (-1)")
    ax.scatter(nlos_s["SvElevationDegrees"], nlos_s["Cn0DbHz"], s=22, alpha=0.55, color=pal["nlos"], marker="^", label="Multipath / NLOS (+1)")

    x_grid = np.linspace(df["SvElevationDegrees"].min(), df["SvElevationDegrees"].max(), 80)
    y_grid = np.linspace(df["Cn0DbHz"].min(), df["Cn0DbHz"].max(), 80)
    XX, YY = np.meshgrid(x_grid, y_grid)
    positions = np.vstack([XX.ravel(), YY.ravel()])

    for sub_df, col, ls in [(los_s, pal["los"], "--"), (nlos_s, pal["nlos"], "-")]:
        if len(sub_df) > 20:
            kde = gaussian_kde(np.vstack([sub_df["SvElevationDegrees"].values, sub_df["Cn0DbHz"].values]))
            ax.contour(XX, YY, np.reshape(kde(positions).T, XX.shape), levels=5, colors=[col], linestyles=ls, linewidths=1.3)

    ax.set_xlabel("Satellite Elevation Angle (degrees)")
    ax.set_ylabel("Carrier-to-Noise Density Ratio, C/N0 (dB-Hz)")
    ax.set_title("Physical GPS L1 Feature Space: LOS vs. Multipath/NLOS (No PCA)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", frameon=True)
    return fig


# ==============================================================================
# BLOCK 4: FIGURES 3, 4 & 5 — CONVERGENCE CURVES (SVM, CG & SIDE-BY-SIDE)
# Plots primal SVM objective decay, logarithmic Scratch CG residual decay with
# SciPy CG reference line, and both optimization curves side-by-side.
# ==============================================================================
def _fig_svm_convergence(bw=False, obj_history=None):
    pal = _palette(bw)
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    epochs = np.arange(1, len(obj_history) + 1)
    ax.plot(epochs, obj_history, color=pal["c1"], linewidth=2.0)
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Primal SVM Objective J(w, b)")
    ax.set_title("Scratch Linear SVM Convergence Curve")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.annotate(
        f"Final J = {obj_history[-1]:.2f}",
        xy=(epochs[-1], obj_history[-1]),
        xytext=(epochs[-1] * 0.65, obj_history[0] * 0.45),
        arrowprops=dict(arrowstyle="->", color=pal["c1"]),
        fontsize=10, fontweight="bold",
    )
    return fig


def _fig_cg_convergence(bw=False, res_history=None, scipy_res=None):
    pal = _palette(bw)
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.semilogy(np.arange(len(res_history)), res_history, color=pal["c1"], linewidth=2.2, label="Scratch CG Residual ||r_k||_2")
    ax.axhline(scipy_res, color=pal["c2"], linestyle="--", linewidth=1.8, label=f"SciPy CG Final Residual ({scipy_res:.2e})")
    ax.set_xlabel("Conjugate Gradient Iteration (k)")
    ax.set_ylabel("Residual Norm ||r_k||_2 (Log Scale)")
    ax.set_title("Conjugate Gradient Convergence: Scratch CG vs. SciPy CG")
    ax.grid(True, which="both", linestyle=":", alpha=0.55)
    ax.legend(loc="upper right", frameon=True)
    return fig


def _fig_paired_convergence(bw=False, obj_history=None, res_history=None, scipy_res=None):
    pal = _palette(bw)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax1.plot(np.arange(1, len(obj_history) + 1), obj_history, color=pal["c1"], linewidth=2.0)
    ax1.set_title("Scratch Linear SVM Convergence")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Objective J(w, b)")
    ax1.grid(True, linestyle=":", alpha=0.55)

    ax2.semilogy(np.arange(len(res_history)), res_history, color=pal["c1"], linewidth=2.0, label="Scratch CG")
    ax2.axhline(scipy_res, color=pal["c2"], linestyle="--", linewidth=1.6, label="SciPy CG Final")
    ax2.set_title("LS-SVM Conjugate Gradient Convergence")
    ax2.set_xlabel("Iteration (k)")
    ax2.set_ylabel("Residual Norm ||r_k||_2")
    ax2.grid(True, which="both", linestyle=":", alpha=0.55)
    ax2.legend(loc="upper right")
    fig.tight_layout()
    return fig


# ==============================================================================
# BLOCK 5: FIGURE 6 — CONFUSION MATRIX HEATMAP FOR CG-SOLVED LS-SVM
# Displays exact TN, FP, FN, TP counts on the held-out GPS L1 test split.
# ==============================================================================
def _fig_confusion_matrix(bw=False, cm=None, title="Confusion Matrix — CG-Solved LS-SVM"):
    pal = _palette(bw)
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    im = ax.imshow(cm, interpolation="nearest", cmap=pal["cmap"])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    labels = ["Clean LOS (-1)", "Multipath / NLOS (+1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    ax.set_title(title)

    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            txt_color = "white" if (cm[i, j] > thresh and bw) or (cm[i, j] < thresh and not bw) else "black"
            ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=14, fontweight="bold", color=txt_color)
    return fig


# ==============================================================================
# BLOCK 6: FIGURE 7 — ENLARGED OVERALL CLASSIFICATION & POSITIONING BAR CHARTS
# Shows exact numerical values printed directly above every bar for all models
# across Accuracy/Precision/Recall/F1 and Horizontal 50th/95th & 3D RMSE.
# ==============================================================================
def _fig_overall_performance(bw=False, clf_metrics=None, pos_metrics=None):
    pal = _palette(bw)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))

    clf_names = list(clf_metrics.keys())
    x = np.arange(len(clf_names))
    w = 0.20
    metrics_keys = [
        ("accuracy", "Accuracy", pal["c1"], ""),
        ("precision", "Precision", pal["c2"], "//"),
        ("recall", "Recall", pal["c3"], ".."),
        ("f1", "F1 Score", pal["c4"], "xx"),
    ]
    for idx, (k, lbl, col, hatch) in enumerate(metrics_keys):
        vals = [clf_metrics[m][k] * 100.0 for m in clf_names]
        bars = ax1.bar(x + (idx - 1.5) * w, vals, width=w, label=lbl, color=col, edgecolor="#111111", hatch=hatch if bw else None)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels(clf_names, rotation=18, ha="right")
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(0, 114)
    ax1.set_title("Multipath / NLOS Classification Performance")
    ax1.grid(axis="y", linestyle=":", alpha=0.55)
    ax1.legend(loc="lower right", ncol=2, fontsize=8.5)

    pos_names = list(pos_metrics.keys())
    x2 = np.arange(len(pos_names))
    w2 = 0.26
    pos_keys = [
        ("h50_m", "Horiz. 50th (m)", pal["c1"], ""),
        ("h95_m", "Horiz. 95th (m)", pal["c2"], "//"),
        ("rmse_3d_m", "3D RMSE (m)", pal["c4"], ".."),
    ]
    max_y = 1.0
    for idx, (k, lbl, col, hatch) in enumerate(pos_keys):
        vals = [pos_metrics[m][k] for m in pos_names]
        max_y = max(max_y, max(vals))
        bars = ax2.bar(x2 + (idx - 1.0) * w2, vals, width=w2, label=lbl, color=col, edgecolor="#111111", hatch=hatch if bw else None)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + max_y * 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(pos_names, rotation=18, ha="right")
    ax2.set_ylabel("Positioning Error (meters)")
    ax2.set_ylim(0, max_y * 1.38)
    ax2.set_title("Single-Frequency Positioning Error Comparison")
    ax2.grid(axis="y", linestyle=":", alpha=0.55)
    ax2.legend(loc="upper center", ncol=3, fontsize=8.5, frameon=True)

    fig.tight_layout()
    return fig


# ==============================================================================
# BLOCK 7: FIGURE 8 — 2D ENU TRAJECTORY OVERLAY & CUMULATIVE ERROR CDF
# Compares ground-truth track vs. Standard GPS Baseline, Minimal QR-WLS,
# Library RBF SVM, and Proposed CG-Solved LS-SVM across held-out test epochs.
# ==============================================================================
def _fig_trajectory_and_cdf(bw=False, gt_enu=None, est_enu_dict=None, horiz_err_dict=None):
    pal = _palette(bw)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))

    styles = [
        ("Standard GPS Baseline", pal["c4"], ":", 1.5),
        ("Minimal QR-WLS", pal["c2"], "-.", 1.6),
        ("Library RBF SVM", pal["c3"], "--", 1.7),
        ("CG-Solved LS-SVM", pal["c1"], "-", 2.2),
    ]

    ax1.plot(gt_enu[:, 0], gt_enu[:, 1], color="#000000", linewidth=2.4, label="Ground Truth")
    for name, col, ls, lw in styles:
        if name in est_enu_dict:
            enu = est_enu_dict[name]
            ax1.plot(enu[:, 0], enu[:, 1], color=col, linestyle=ls, linewidth=lw, alpha=0.85, label=name)
    ax1.set_xlabel("East (m)")
    ax1.set_ylabel("North (m)")
    ax1.set_title("Held-Out 2D ENU Trajectory Overlay")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(loc="best", fontsize=8.5)

    for name, col, ls, lw in styles:
        if name in horiz_err_dict:
            errs = np.sort(horiz_err_dict[name])
            cdf = np.arange(1, len(errs) + 1) / len(errs)
            ax2.plot(errs, cdf * 100.0, color=col, linestyle=ls, linewidth=lw, label=name)
    ax2.axhline(50.0, color="#666666", linestyle=":", linewidth=1.0)
    ax2.axhline(95.0, color="#666666", linestyle=":", linewidth=1.0)
    ax2.set_xlabel("Horizontal Positioning Error (m)")
    ax2.set_ylabel("Cumulative Distribution (%)")
    ax2.set_title("Cumulative Horizontal Positioning Error (CDF)")
    ax2.set_xlim(0, np.percentile(horiz_err_dict["Standard GPS Baseline"], 98) * 1.1)
    ax2.set_ylim(0, 102)
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    return fig


# ==============================================================================
# BLOCK 8: MASTER PLOT DISPATCHER
# Saves all 8 figures in both outputs/color/ and outputs/bw/ in a single call.
# ==============================================================================
def generate_all_plots(out_dir, data, results, artifacts):
    _save_both(_fig_workflow, "fig1_workflow.png", out_dir)
    _save_both(_fig_feature_space, "fig2_feature_space.png", out_dir, df=data["df"])
    _save_both(_fig_svm_convergence, "fig3_svm_convergence.png", out_dir, obj_history=artifacts["svm_obj_history"])
    _save_both(
        _fig_cg_convergence, "fig4_cg_convergence.png", out_dir,
        res_history=results["cg_diagnostics"]["residual_history"],
        scipy_res=results["cg_diagnostics"]["scipy_final_residual"],
    )
    _save_both(
        _fig_paired_convergence, "fig5_paired_convergence.png", out_dir,
        obj_history=artifacts["svm_obj_history"],
        res_history=results["cg_diagnostics"]["residual_history"],
        scipy_res=results["cg_diagnostics"]["scipy_final_residual"],
    )
    _save_both(
        _fig_confusion_matrix, "fig6_lssvm_cg_confusion.png", out_dir,
        cm=np.array(results["classification"]["CG-Solved LS-SVM"]["confusion_matrix"]),
    )
    _save_both(
        _fig_overall_performance, "fig7_overall_performance.png", out_dir,
        clf_metrics=results["classification"],
        pos_metrics=results["positioning"],
    )
    _save_both(
        _fig_trajectory_and_cdf, "fig8_trajectory_cdf.png", out_dir,
        gt_enu=artifacts["gt_enu"],
        est_enu_dict=artifacts["est_enu_dict"],
        horiz_err_dict=artifacts["horiz_err_dict"],
    )