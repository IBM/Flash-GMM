"""
flash_gmm_sklearn — a scikit-learn–compatible GMM backed by Flash-GMM kernels.

Drop-in replacement for ``sklearn.mixture.GaussianMixture`` whose E-step runs on
the GPU through the fused Triton kernels in this repository. The whole EM loop
(E-step + M-step) stays on the GPU; data is moved to the device once at the start
of ``fit`` and results are returned as NumPy arrays, exactly like scikit-learn.

Integrating into an existing sklearn workflow is a one-line change::

    # before
    from sklearn.mixture import GaussianMixture
    gm = GaussianMixture(n_components=8, covariance_type="diag").fit(X)

    # after
    from flash_gmm_sklearn import FlashGaussianMixture as GaussianMixture
    gm = GaussianMixture(n_components=8, covariance_type="diag").fit(X)

The constructor, fitted attributes (``weights_``, ``means_``, ``covariances_``,
``precisions_``, ``precisions_cholesky_``, ``converged_``, ``n_iter_``,
``lower_bound_``) and methods (``fit``, ``predict``, ``predict_proba``,
``score_samples``, ``score``, ``fit_predict``, ``bic``, ``aic``, ``sample``,
``get_params``, ``set_params``) mirror scikit-learn so downstream code that
inspects or uses those attributes keeps working unchanged.

Supported ``covariance_type`` values and the kernel each maps to:

    "spherical"  -> flash_gmm_estep        (one scalar variance per component)
    "diag"       -> flash_gmm_estep_diag   (per-dimension variance)
    "full"       -> flash_gmm_estep_full   (full D x D covariance)

``"tied"`` is not supported (no kernel for a shared covariance); requesting it
raises at construction time.

Requirements: a CUDA GPU, ``torch``, ``triton``. ``scikit-learn`` is optional —
only used for ``get_params``/``set_params`` base-class behaviour when available.
"""

from __future__ import annotations

import math
from typing import Optional, Union

import numpy as np
import torch

# scikit-learn base classes are optional: if present we inherit from them so
# FlashGaussianMixture slots into pipelines / clones cleanly. If absent we fall
# back to a tiny local shim that provides get_params/set_params.
try:  # pragma: no cover - exercised only by import environment
    from sklearn.base import BaseEstimator, DensityMixin
    _HAVE_SKLEARN = True
except Exception:  # pragma: no cover
    _HAVE_SKLEARN = False

    class BaseEstimator:  # minimal stand-in (get_params/set_params)
        def get_params(self, deep=True):
            return {k: getattr(self, k) for k in self._get_param_names()}

        def set_params(self, **params):
            for k, v in params.items():
                setattr(self, k, v)
            return self

        @classmethod
        def _get_param_names(cls):
            import inspect

            sig = inspect.signature(cls.__init__)
            return sorted(
                p.name
                for p in sig.parameters.values()
                if p.name != "self" and p.kind != p.VAR_KEYWORD
            )

    class DensityMixin:
        pass


from flash_gmm_h100 import flash_gmm_estep
from flash_gmm_diag_h100 import flash_gmm_estep_diag
from flash_gmm_full_h100 import flash_gmm_estep_full

__all__ = ["FlashGaussianMixture"]

_LOG_2PI = math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _as_tensor(X, device, dtype=torch.float32) -> torch.Tensor:
    """Accept numpy arrays or torch tensors; return a contiguous device tensor."""
    if isinstance(X, torch.Tensor):
        t = X.to(device=device, dtype=dtype)
    else:
        t = torch.as_tensor(np.asarray(X), device=device, dtype=dtype)
    if t.ndim == 1:
        t = t.reshape(-1, 1)
    return t.contiguous()


def _covariances_to_prec_chol_full(cov: torch.Tensor, reg_covar: float) -> torch.Tensor:
    """Full covariances (K, D, D) -> lower-tri Cholesky of the precision Σ⁻¹.

    Matches sklearn's convention: precisions_cholesky_ is the Cholesky factor of
    the precision matrix. The full kernel wants exactly this lower-triangular L
    with L L^T = Σ⁻¹.
    """
    K, D, _ = cov.shape
    eye = torch.eye(D, device=cov.device, dtype=cov.dtype)
    cov = cov + reg_covar * eye  # ridge for numerical stability
    # cov = L_c L_c^T ; then precision chol = (L_c^{-1})^T is upper-tri, so we
    # instead Cholesky the precision directly for a lower-tri factor.
    L_cov = torch.linalg.cholesky(cov)                       # Σ = L_c L_c^T
    prec = torch.cholesky_inverse(L_cov)                     # Σ⁻¹
    prec = 0.5 * (prec + prec.transpose(-1, -2))             # symmetrize
    prec_chol = torch.linalg.cholesky(prec)                  # Σ⁻¹ = L L^T
    return prec_chol.contiguous()


# ---------------------------------------------------------------------------
# Estimator
# ---------------------------------------------------------------------------

class FlashGaussianMixture(DensityMixin, BaseEstimator):
    """GPU Gaussian mixture model with a scikit-learn-compatible API.

    Parameters mirror ``sklearn.mixture.GaussianMixture``. The two additions are
    ``device`` (defaults to ``"cuda"``) and ``verbose`` semantics kept minimal.

    Parameters
    ----------
    n_components : int, default=1
        Number of mixture components.
    covariance_type : {"spherical", "diag", "full"}, default="full"
        Covariance parameterization. ``"tied"`` is not supported.
    tol : float, default=1e-3
        EM stops when the per-sample average log-likelihood gain drops below tol.
    reg_covar : float, default=1e-6
        Non-negative ridge added to the diagonal of covariances for stability.
    max_iter : int, default=100
        Maximum number of EM iterations per initialization.
    n_init : int, default=1
        Number of random restarts; the best (highest lower bound) is kept.
    init_params : {"kmeans", "random", "random_from_data"}, default="kmeans"
        How responsibilities/means are initialized. "kmeans" uses sklearn KMeans
        when available, else falls back to "random_from_data".
    weights_init, means_init : array-like, optional
        User-supplied initial weights / means.
    random_state : int or None
        Seed for reproducible initialization.
    device : str or torch.device, default="cuda"
        Device the kernels run on. Must be CUDA for the Triton kernels.
    verbose : int, default=0
        If > 0, print per-iteration log-likelihood.
    """

    def __init__(
        self,
        n_components: int = 1,
        *,
        covariance_type: str = "full",
        tol: float = 1e-3,
        reg_covar: float = 1e-6,
        max_iter: int = 100,
        n_init: int = 1,
        init_params: str = "kmeans",
        weights_init: Optional[np.ndarray] = None,
        means_init: Optional[np.ndarray] = None,
        random_state: Optional[int] = None,
        device: Union[str, torch.device] = "cuda",
        verbose: int = 0,
    ):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.tol = tol
        self.reg_covar = reg_covar
        self.max_iter = max_iter
        self.n_init = n_init
        self.init_params = init_params
        self.weights_init = weights_init
        self.means_init = means_init
        self.random_state = random_state
        self.device = device
        self.verbose = verbose

    # -- validation -------------------------------------------------------

    def _check_params(self):
        if self.covariance_type not in ("spherical", "diag", "full"):
            if self.covariance_type == "tied":
                raise ValueError(
                    "covariance_type='tied' is not supported by FlashGaussianMixture; "
                    "use 'spherical', 'diag', or 'full'."
                )
            raise ValueError(f"Unknown covariance_type={self.covariance_type!r}")
        if self.reg_covar < 0:
            raise ValueError("reg_covar must be non-negative.")
        if self.n_components < 1:
            raise ValueError("n_components must be >= 1.")

    def _device(self) -> torch.device:
        dev = torch.device(self.device)
        if dev.type != "cuda":
            raise RuntimeError(
                "FlashGaussianMixture requires a CUDA device; the Triton kernels "
                f"do not run on device {dev!r}."
            )
        return dev

    # -- parameter <-> kernel-input conversions ---------------------------

    def _pack_kernel_params(self, device):
        """Build the per-covariance-type kernel parameter tensors from the
        current self.means_/self.covariances_/self.weights_."""
        log_pi = torch.log(self._weights_t.clamp_min(1e-300))
        mu = self._means_t
        if self.covariance_type == "spherical":
            # covariances_: (K,) scalar variance
            log_sigma_sq = torch.log(self._covariances_t.clamp_min(1e-300))
            return dict(mu=mu, log_sigma_sq=log_sigma_sq, log_pi=log_pi)
        if self.covariance_type == "diag":
            # covariances_: (K, D)
            log_sigma_sq = torch.log(self._covariances_t.clamp_min(1e-300))
            return dict(mu=mu, log_sigma_sq=log_sigma_sq, log_pi=log_pi)
        # full
        prec_chol = _covariances_to_prec_chol_full(self._covariances_t, self.reg_covar)
        return dict(mu=mu, prec_chol=prec_chol, log_pi=log_pi)

    def _run_estep(self, X_t, params):
        """Return (logZ, Nk, mu_acc, sig_stat) for the current params."""
        if self.covariance_type == "spherical":
            return flash_gmm_estep(
                X_t, params["mu"], params["log_sigma_sq"], params["log_pi"]
            )
        if self.covariance_type == "diag":
            return flash_gmm_estep_diag(
                X_t, params["mu"], params["log_sigma_sq"], params["log_pi"]
            )
        return flash_gmm_estep_full(
            X_t, params["mu"], params["prec_chol"], params["log_pi"]
        )

    def _mstep(self, X_t, Nk, mu_acc, sig_stat, mu_in):
        """GPU M-step: update self._weights_t/_means_t/_covariances_t in place.

        mu_in is the mu passed to the E-step. sig_stat measures the spread about
        it, so the shift in the mean is subtracted to obtain the variance about
        the updated means:
            Σ r ||x - mu_new||^2 = sig_stat - Nk ||mu_new - mu_in||^2
        """
        N, D = X_t.shape
        Nk_safe = Nk.clamp_min(1e-10)
        self._weights_t = Nk / N
        means = mu_acc / Nk_safe[:, None]                    # (K, D)
        self._means_t = means

        if self.covariance_type == "spherical":
            # sig_acc (K,) = Σ r ||x-mu_in||^2
            shift = ((means - mu_in) ** 2).sum(1)            # (K,)
            var = (sig_stat - Nk_safe * shift) / (D * Nk_safe)
            self._covariances_t = var.clamp_min(0.0) + self.reg_covar
        elif self.covariance_type == "diag":
            # sig_acc (K, D) = Σ r (x-mu_in)^2 (per-dim)
            shift = (means - mu_in) ** 2                     # (K, D)
            var = (sig_stat - Nk_safe[:, None] * shift) / Nk_safe[:, None]
            self._covariances_t = var.clamp_min(0.0) + self.reg_covar
        else:
            # full: sig_outer (K, D, D) = Σ r x x^T  ->  Σ = sig/Nk - mu mu^T
            second = sig_stat / Nk_safe[:, None, None]
            cov = second - means[:, :, None] * means[:, None, :]
            eye = torch.eye(D, device=X_t.device, dtype=cov.dtype)
            cov = cov + self.reg_covar * eye
            cov = 0.5 * (cov + cov.transpose(-1, -2))        # symmetrize
            self._covariances_t = cov

    # -- initialization ---------------------------------------------------

    def _initialize(self, X_t, rng):
        N, D = X_t.shape
        K = self.n_components
        device = X_t.device

        if self.means_init is not None:
            means = torch.as_tensor(
                np.asarray(self.means_init), device=device, dtype=torch.float32
            )
        else:
            means, resp = self._init_means_resp(X_t, rng)

        if self.weights_init is not None:
            weights = torch.as_tensor(
                np.asarray(self.weights_init), device=device, dtype=torch.float32
            )
        else:
            weights = torch.full((K,), 1.0 / K, device=device, dtype=torch.float32)

        self._means_t = means.contiguous()
        self._weights_t = (weights / weights.sum()).contiguous()
        # Initialize covariances from the data global variance — a standard,
        # stable starting point (matches the spirit of sklearn's init).
        global_var = X_t.var(dim=0, unbiased=False).clamp_min(self.reg_covar)  # (D,)
        if self.covariance_type == "spherical":
            self._covariances_t = torch.full(
                (K,), float(global_var.mean()), device=device, dtype=torch.float32
            )
        elif self.covariance_type == "diag":
            self._covariances_t = global_var[None, :].repeat(K, 1).contiguous()
        else:
            base = torch.diag(global_var)
            self._covariances_t = base[None].repeat(K, 1, 1).contiguous()

    def _init_means_resp(self, X_t, rng):
        """Pick initial means via kmeans (if available) or sampled data points."""
        N, D = X_t.shape
        K = self.n_components
        method = self.init_params
        if method == "kmeans":
            try:
                from sklearn.cluster import KMeans

                seed = None if self.random_state is None else int(self.random_state)
                km = KMeans(n_clusters=K, n_init=10, random_state=seed)
                labels = km.fit_predict(X_t.detach().cpu().numpy())
                means = torch.as_tensor(
                    km.cluster_centers_, device=X_t.device, dtype=torch.float32
                )
                return means, labels
            except Exception:
                method = "random_from_data"
        # random_from_data / random: sample K distinct rows as initial means
        idx = torch.as_tensor(
            rng.choice(N, size=K, replace=(K > N)), device=X_t.device, dtype=torch.long
        )
        return X_t[idx].clone(), None

    # -- EM loop ----------------------------------------------------------

    def _fit_single(self, X_t, rng):
        self._initialize(X_t, rng)
        N = X_t.shape[0]
        lower_bound = -np.inf
        converged = False
        n_iter = 0
        for n_iter in range(1, self.max_iter + 1):
            params = self._pack_kernel_params(X_t.device)
            logZ, Nk, mu_acc, sig_stat = self._run_estep(X_t, params)
            # logZ is natural-log p(x_i); mean is the per-sample avg log-likelihood.
            prev = lower_bound
            lower_bound = float(logZ.mean().item())
            self._mstep(X_t, Nk, mu_acc, sig_stat, params["mu"])
            if self.verbose:
                print(f"  [init] iter {n_iter:3d}  avg log-likelihood = {lower_bound:.6f}")
            if abs(lower_bound - prev) < self.tol:
                converged = True
                break
        return lower_bound, n_iter, converged

    # -- public API -------------------------------------------------------

    def fit(self, X, y=None):
        self.fit_predict(X, y)
        return self

    def fit_predict(self, X, y=None):
        self._check_params()
        device = self._device()
        X_t = _as_tensor(X, device)
        self.n_features_in_ = X_t.shape[1]
        seed = self.random_state
        rng = np.random.default_rng(seed)

        best = None  # (lower_bound, state_dict, n_iter, converged)
        for init in range(self.n_init):
            lb, n_iter, converged = self._fit_single(X_t, rng)
            if best is None or lb > best[0]:
                best = (
                    lb,
                    dict(
                        weights=self._weights_t.clone(),
                        means=self._means_t.clone(),
                        covariances=self._covariances_t.clone(),
                    ),
                    n_iter,
                    converged,
                )
            if self.verbose:
                print(f"Init {init + 1}/{self.n_init}: lower_bound={lb:.6f}")

        lb, state, n_iter, converged = best
        self._weights_t = state["weights"]
        self._means_t = state["means"]
        self._covariances_t = state["covariances"]
        self.lower_bound_ = lb
        self.n_iter_ = n_iter
        self.converged_ = converged
        self._finalize_fitted_attrs()

        # Final assignment for fit_predict
        labels = self.predict(X_t)
        return labels

    def _finalize_fitted_attrs(self):
        """Materialize the sklearn-style NumPy fitted attributes."""
        self.weights_ = self._weights_t.detach().cpu().numpy()
        self.means_ = self._means_t.detach().cpu().numpy()
        self.covariances_ = self._covariances_t.detach().cpu().numpy()

        # precisions_cholesky_ / precisions_ in sklearn's per-type layout.
        if self.covariance_type in ("spherical", "diag"):
            prec = 1.0 / self._covariances_t.clamp_min(1e-300)
            self.precisions_ = prec.detach().cpu().numpy()
            self.precisions_cholesky_ = torch.sqrt(prec).detach().cpu().numpy()
        else:
            prec_chol = _covariances_to_prec_chol_full(
                self._covariances_t, self.reg_covar
            )
            self.precisions_cholesky_ = prec_chol.detach().cpu().numpy()
            prec = prec_chol @ prec_chol.transpose(-1, -2)
            self.precisions_ = prec.detach().cpu().numpy()

    def _check_fitted(self):
        if not hasattr(self, "_means_t"):
            raise RuntimeError("This FlashGaussianMixture instance is not fitted yet.")

    def _estep_logZ_resp(self, X_t):
        """Compute responsibilities densely in torch (N×K), for predict_proba.

        The kernels return only sufficient statistics, not the N×K responsibility
        matrix. For predict/predict_proba we recompute log p(x,k) densely in torch
        (O(N·K·D), inference only — not used in the EM hot loop). The normalizer is
        taken from the SAME dense log_prob via logsumexp so the responsibilities sum
        to exactly 1 (mixing in the kernel's BF16 logZ would break that invariant).
        """
        log_prob = self._log_prob_components(X_t)              # (N, K) natural log
        logZ = torch.logsumexp(log_prob, dim=1)                # (N,)
        log_resp = log_prob - logZ[:, None]
        return logZ, log_resp

    def _log_prob_components(self, X_t):
        """Dense per-component log N(x | mu_k, Σ_k) + log π_k  (N, K), natural log."""
        N, D = X_t.shape
        mu = self._means_t                                    # (K, D)
        log_pi = torch.log(self._weights_t.clamp_min(1e-300))  # (K,)
        diff = X_t[:, None, :] - mu[None, :, :]                # (N, K, D)
        if self.covariance_type == "spherical":
            var = self._covariances_t.clamp_min(1e-300)        # (K,)
            maha = (diff * diff).sum(-1) / var[None, :]        # (N, K)
            log_det = D * torch.log(var)                       # (K,)
        elif self.covariance_type == "diag":
            var = self._covariances_t.clamp_min(1e-300)        # (K, D)
            maha = ((diff * diff) / var[None, :, :]).sum(-1)   # (N, K)
            log_det = torch.log(var).sum(-1)                   # (K,)
        else:
            prec_chol = _covariances_to_prec_chol_full(
                self._covariances_t, self.reg_covar
            )                                                  # (K, D, D), L L^T = Σ⁻¹
            # y = diff @ L  -> maha = ||y||^2
            y = torch.einsum("nkd,kde->nke", diff, prec_chol)  # (N, K, D)
            maha = (y * y).sum(-1)                             # (N, K)
            log_det_prec = torch.log(
                prec_chol.diagonal(dim1=-2, dim2=-1).abs().clamp_min(1e-300)
            ).sum(-1) * 2.0                                    # log|Σ⁻¹|
            log_det = -log_det_prec                            # log|Σ|
        log_prob = log_pi[None, :] - 0.5 * (D * _LOG_2PI + log_det[None, :] + maha)
        return log_prob

    def score_samples(self, X):
        """Per-sample log-likelihood log p(x_i). Uses the fused kernel."""
        self._check_fitted()
        X_t = _as_tensor(X, self._means_t.device)
        params = self._pack_kernel_params(X_t.device)
        logZ, _, _, _ = self._run_estep(X_t, params)
        return logZ.detach().cpu().numpy()

    def score(self, X, y=None):
        """Mean per-sample log-likelihood (sklearn's GaussianMixture.score)."""
        return float(np.mean(self.score_samples(X)))

    def predict(self, X):
        """Most likely component label per sample."""
        self._check_fitted()
        X_t = _as_tensor(X, self._means_t.device)
        log_prob = self._log_prob_components(X_t)
        return log_prob.argmax(dim=1).detach().cpu().numpy()

    def predict_proba(self, X):
        """Posterior responsibilities (N, K)."""
        self._check_fitted()
        X_t = _as_tensor(X, self._means_t.device)
        _, log_resp = self._estep_logZ_resp(X_t)
        return torch.exp(log_resp).detach().cpu().numpy()

    def _n_parameters(self) -> int:
        K, D = self.n_components, self.n_features_in_
        if self.covariance_type == "spherical":
            cov_params = K
        elif self.covariance_type == "diag":
            cov_params = K * D
        else:  # full
            cov_params = K * D * (D + 1) // 2
        mean_params = K * D
        return int(cov_params + mean_params + K - 1)

    def bic(self, X):
        X_t = _as_tensor(X, self._means_t.device)
        n = X_t.shape[0]
        ll = self.score(X_t) * n
        return -2 * ll + self._n_parameters() * math.log(n)

    def aic(self, X):
        X_t = _as_tensor(X, self._means_t.device)
        n = X_t.shape[0]
        ll = self.score(X_t) * n
        return -2 * ll + 2 * self._n_parameters()

    def sample(self, n_samples: int = 1):
        """Draw samples from the fitted mixture. Returns (X, y) like sklearn."""
        self._check_fitted()
        if n_samples < 1:
            raise ValueError("n_samples must be >= 1.")
        rng = np.random.default_rng(self.random_state)
        weights = self.weights_
        D = self.n_features_in_
        counts = rng.multinomial(n_samples, weights / weights.sum())
        Xs, ys = [], []
        for k, c in enumerate(counts):
            if c == 0:
                continue
            mean = self.means_[k]
            if self.covariance_type == "spherical":
                cov = np.eye(D) * self.covariances_[k]
            elif self.covariance_type == "diag":
                cov = np.diag(self.covariances_[k])
            else:
                cov = self.covariances_[k]
            Xs.append(rng.multivariate_normal(mean, cov, int(c)))
            ys.append(np.full(int(c), k))
        X = np.vstack(Xs)
        y = np.concatenate(ys)
        perm = rng.permutation(len(y))
        return X[perm], y[perm]
