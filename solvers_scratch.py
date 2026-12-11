# ==============================================================================
# BLOCK 1: IMPORTS
# Uses NumPy for linear algebra and SciPy's Conjugate Gradient strictly as an
# external benchmark to validate our from-scratch CG Krylov solver.
# ==============================================================================
import inspect
import time
import numpy as np
from scipy.sparse.linalg import cg as scipy_cg


# ==============================================================================
# BLOCK 2: FROM-SCRATCH CONJUGATE GRADIENT (CG) KRYLOV SUBSPACE SOLVER
# Solves Symmetric Positive Definite (SPD) linear systems A*x = b iteratively
# without matrix inversion by generating A-conjugate search directions p_k.
# Logs the L2 residual norm ||r_k||_2 at every iteration for convergence plots.
# ==============================================================================
def conjugate_gradient_scratch(A, b, x0=None, tol=1e-8, max_iter=1000):
    n = len(b)
    x = np.zeros(n, dtype=float) if x0 is None else x0.astype(float).copy()
    r = b - A @ x                   # Initial residual r_0 = b - A*x_0
    p = r.copy()                    # Initial search direction p_0 = r_0
    rs_old = float(r @ r)
    residuals = [float(np.sqrt(rs_old))]

    t0 = time.perf_counter()
    iters = 0
    for k in range(1, max_iter + 1):
        if residuals[-1] < tol:
            break
        Ap = A @ p
        denom = float(p @ Ap)
        if denom <= 1e-18:          # Safeguard against numerical breakdown
            break
        alpha = rs_old / denom      # Exact optimal step length along p_k
        x = x + alpha * p           # Solution update
        r = r - alpha * Ap          # Residual update
        rs_new = float(r @ r)
        residuals.append(float(np.sqrt(rs_new)))
        iters = k
        if residuals[-1] < tol:     # Absolute residual stopping criterion
            break
        beta = rs_new / rs_old      # Conjugacy scalar
        p = r + beta * p            # Next A-conjugate search direction
        rs_old = rs_new
    elapsed = time.perf_counter() - t0
    return x, residuals, iters, elapsed


# ==============================================================================
# BLOCK 3: SCIPY CONJUGATE GRADIENT REFERENCE WRAPPER
# Runs scipy.sparse.linalg.cg on the exact same SPD matrix A and vector b so we
# can verify our Scratch CG accuracy, residual norm, and solve time.
# ==============================================================================
def solve_scipy_cg(A, b, rtol=1e-8, atol=0.0, maxiter=1000):
    sig = inspect.signature(scipy_cg)
    t0 = time.perf_counter()
    if "rtol" in sig.parameters:
        x_sp, info = scipy_cg(A, b, rtol=rtol, atol=atol, maxiter=maxiter)
    else:
        x_sp, info = scipy_cg(A, b, tol=rtol, atol=atol, maxiter=maxiter)
    elapsed = time.perf_counter() - t0
    final_res = float(np.linalg.norm(b - A @ x_sp))
    return x_sp, final_res, int(info), elapsed


# ==============================================================================
# BLOCK 4: FROM-SCRATCH PRIMAL LINEAR SVM (CONSTRAINED CONVEX HINGE LOSS)
# Optimizes J(w, b) = 0.5*||w||^2 + C * sum(max(0, 1 - y_i*(w^T x_i + b)))
# using full-batch subgradient descent and logs J(w, b) at every epoch.
# ==============================================================================
class ScratchLinearSVM:
    def __init__(self, C=1.0, lr=1e-4, epochs=3000):
        self.C = float(C)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.w = None
        self.b = 0.0
        self.obj_history = []
        self.fit_time = 0.0

    def fit(self, X, y):
        n, d = X.shape
        self.w = np.zeros(d, dtype=float)
        self.b = 0.0
        self.obj_history = []

        t0 = time.perf_counter()
        for _ in range(self.epochs):
            margins = y * (X @ self.w + self.b)
            viol = margins < 1.0
            hinge = np.sum(np.maximum(0.0, 1.0 - margins))
            obj = 0.5 * float(self.w @ self.w) + self.C * float(hinge)
            self.obj_history.append(obj)

            grad_w = self.w - self.C * (X[viol].T @ y[viol])
            grad_b = -self.C * float(np.sum(y[viol]))
            step = self.lr / max(1.0, n / 1000.0)
            self.w -= step * grad_w
            self.b -= step * grad_b
        self.fit_time = time.perf_counter() - t0
        return self

    def decision_function(self, X):
        return X @ self.w + self.b

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0.0, 1, -1)


# ==============================================================================
# BLOCK 5: PROPOSED FIXED-SIZE LS-SVM SOLVED VIA CONJUGATE GRADIENT
# Converts equality-constrained LS-SVM with a nonlinear RBF Nystrom feature map
# into a strictly Symmetric Positive Definite (SPD) KKT normal system A*theta=q,
# then solves it with BOTH Scratch CG and SciPy CG for direct solver validation.
# ==============================================================================
class FixedSizeLSSVM_CG:
    def __init__(self, gamma_reg=10.0, n_landmarks=200, rbf_sigma=None, cg_tol=1e-8, max_iter=1000, random_state=42):
        self.gamma_reg = float(gamma_reg)
        self.n_landmarks = int(n_landmarks)
        self.rbf_sigma = rbf_sigma
        self.cg_tol = float(cg_tol)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)
        self.landmarks = None
        self.sigma_used = None
        self.nystrom_transform = None
        self.theta_scratch = None
        self.theta_scipy = None
        self.cg_diagnostics = {}

    def _rbf_kernel(self, X1, X2):
        sq_dists = (
            np.sum(X1 ** 2, axis=1, keepdims=True)
            + np.sum(X2 ** 2, axis=1)
            - 2.0 * (X1 @ X2.T)
        )
        return np.exp(-np.maximum(sq_dists, 0.0) / (2.0 * self.sigma_used ** 2))

    def _fit_nystrom_basis(self, X):
        rng = np.random.default_rng(self.random_state)
        m = min(self.n_landmarks, len(X))
        self.landmarks = X[rng.choice(len(X), size=m, replace=False)].copy()

        # Median-distance heuristic sets RBF kernel width automatically
        if self.rbf_sigma is None:
            sub = X[rng.choice(len(X), size=min(600, len(X)), replace=False)]
            d2 = np.sum(sub ** 2, axis=1, keepdims=True) + np.sum(sub ** 2, axis=1) - 2.0 * (sub @ sub.T)
            pos_d2 = d2[d2 > 1e-12]
            self.sigma_used = float(np.sqrt(np.median(pos_d2))) if len(pos_d2) > 0 else 1.0
        else:
            self.sigma_used = float(self.rbf_sigma)

        K_mm = self._rbf_kernel(self.landmarks, self.landmarks)
        eigvals, eigvecs = np.linalg.eigh(K_mm)
        eigvals = np.maximum(eigvals, 1e-8)
        self.nystrom_transform = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T

    def _transform_phi(self, X):
        Phi = self._rbf_kernel(X, self.landmarks) @ self.nystrom_transform
        return np.column_stack([Phi, np.ones(len(X), dtype=float)])

    def fit(self, X, y):
        # Build SPD KKT linear system: A = Phi^T Phi + (1/gamma)*D, q = Phi^T y
        t_build0 = time.perf_counter()
        self._fit_nystrom_basis(X)
        Phi_aug = self._transform_phi(X)
        m_aug = Phi_aug.shape[1]
        reg_diag = np.full(m_aug, 1.0 / self.gamma_reg, dtype=float)
        reg_diag[-1] = 1e-6             # Tiny regularization on bias ensures strict SPD
        A = Phi_aug.T @ Phi_aug + np.diag(reg_diag)
        q = Phi_aug.T @ y.astype(float)
        build_time = time.perf_counter() - t_build0

        # Solve identical SPD system with Scratch CG and SciPy CG
        cond_num = float(np.linalg.cond(A))
        theta_s, res_hist, iters, time_scratch = conjugate_gradient_scratch(
            A, q, tol=self.cg_tol, max_iter=self.max_iter
        )
        theta_sp, res_sp, info_sp, time_scipy = solve_scipy_cg(
            A, q, rtol=self.cg_tol, atol=0.0, maxiter=self.max_iter
        )

        self.theta_scratch = theta_s
        self.theta_scipy = theta_sp
        self.cg_diagnostics = {
            "system_dim": int(m_aug),
            "condition_number": cond_num,
            "matrix_build_time_s": float(build_time),
            "scratch_cg_time_s": float(time_scratch),
            "scipy_cg_time_s": float(time_scipy),
            "scratch_cg_iters": int(iters),
            "scratch_final_residual": float(res_hist[-1]),
            "scipy_final_residual": float(res_sp),
            "scipy_info": int(info_sp),
            "coeff_l2_diff": float(np.linalg.norm(theta_s - theta_sp)),
            "residual_history": [float(v) for v in res_hist],
        }
        return self

    def decision_function(self, X):
        return self._transform_phi(X) @ self.theta_scratch

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0.0, 1, -1)


# ==============================================================================
# BLOCK 6: STANDARD UNWEIGHTED GPS BASELINE (BLACK-BOX COMPARATOR)
# Standard off-the-shelf unweighted single-frequency GPS fix with zero multipath
# filtering. Used purely as the "before" error baseline to measure improvement.
# ==============================================================================
def solve_epoch_standard_gps(sv_pos, pr_corr, x0=None, max_iter=10):
    x = np.array([0.0, 0.0, 0.0, 0.0], dtype=float) if x0 is None else np.array([x0[0], x0[1], x0[2], 0.0], dtype=float)
    for _ in range(max_iter):
        diff = sv_pos - x[:3]
        rng = np.maximum(np.linalg.norm(diff, axis=1), 1.0)
        H = np.column_stack([-diff / rng[:, None], np.ones(len(sv_pos))])
        v = pr_corr - (rng + x[3])
        dx = np.linalg.solve(H.T @ H + 1e-8 * np.eye(4), H.T @ v)
        x += dx
        if np.linalg.norm(dx[:3]) < 1e-4:
            break
    return x[:3]


# ==============================================================================
# BLOCK 7: MINIMAL 1-LINE QR-WLS BASELINE (LIGHTWEIGHT SECONDARY COMPARATOR)
# Uses heuristic elevation/C/N0 weights and NumPy's 1-line np.linalg.qr purely
# as a compact secondary comparator aligned with the project title.
# ==============================================================================
def solve_epoch_minimal_qr_wls(sv_pos, pr_corr, elev_deg, cn0, unc, x0=None, max_iter=10):
    sin_e = np.maximum(np.sin(np.deg2rad(elev_deg)), 0.1)
    cn0_factor = np.clip((cn0 - 15.0) / 30.0, 0.1, 1.0)
    w = (sin_e ** 2) * cn0_factor / np.maximum(unc ** 2, 1.0)
    sqrt_w = np.sqrt(w / np.maximum(np.mean(w), 1e-12))

    x = np.array([0.0, 0.0, 0.0, 0.0], dtype=float) if x0 is None else np.array([x0[0], x0[1], x0[2], 0.0], dtype=float)
    for _ in range(max_iter):
        diff = sv_pos - x[:3]
        rng = np.maximum(np.linalg.norm(diff, axis=1), 1.0)
        H = np.column_stack([-diff / rng[:, None], np.ones(len(sv_pos))])
        v = pr_corr - (rng + x[3])
        Hw, vw = H * sqrt_w[:, None], v * sqrt_w
        Q, R = np.linalg.qr(Hw, mode="reduced")         # Minimal 1-line QR call
        try:
            dx = np.linalg.solve(R, Q.T @ vw)
        except np.linalg.LinAlgError:
            dx = np.linalg.lstsq(Hw, vw, rcond=None)[0]
        x += dx
        if np.linalg.norm(dx[:3]) < 1e-4:
            break
    return x[:3]


# ==============================================================================
# BLOCK 8: SVM/LS-SVM ADAPTIVE WEIGHTING & CONJUGATE GRADIENT POSITIONING FIX
# Converts continuous SVM/LS-SVM multipath decision scores into smooth adaptive
# satellite weights (heavily down-weighting NLOS signals) and solves the
# regularized 3D positioning update via our Scratch Conjugate Gradient solver.
# ==============================================================================
def compute_adaptive_svm_weights(scores, unc, beta=1.8):
    sig = 1.0 / (1.0 + np.exp(np.clip(beta * scores, -20.0, 20.0)))
    w = (0.05 + 0.95 * sig) / np.maximum(unc ** 2, 1.0)
    return w / np.maximum(np.mean(w), 1e-12)


def solve_epoch_adaptive_cg(sv_pos, pr_corr, weights, x0=None, max_iter=10, use_qr_fallback=True):
    x = np.array([0.0, 0.0, 0.0, 0.0], dtype=float) if x0 is None else np.array([x0[0], x0[1], x0[2], 0.0], dtype=float)
    for _ in range(max_iter):
        diff = sv_pos - x[:3]
        rng = np.maximum(np.linalg.norm(diff, axis=1), 1.0)
        H = np.column_stack([-diff / rng[:, None], np.ones(len(sv_pos))])
        v = pr_corr - (rng + x[3])
        Hw = H * weights[:, None]
        A = H.T @ Hw + 1e-6 * np.eye(4)                 # Strictly SPD 4x4 system
        b = Hw.T @ v
        if use_qr_fallback and np.linalg.cond(A) > 1e8: # Extreme geometry safeguard
            sw = np.sqrt(weights)
            Q, R = np.linalg.qr(H * sw[:, None], mode="reduced")
            dx = np.linalg.lstsq(R, Q.T @ (v * sw), rcond=None)[0]
        else:
            dx, _, _, _ = conjugate_gradient_scratch(A, b, tol=1e-9, max_iter=50)
        x += dx
        if np.linalg.norm(dx[:3]) < 1e-4:
            break
    return x[:3]