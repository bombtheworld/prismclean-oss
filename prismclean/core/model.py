"""
PrismCleanNet: Self-Supervised Robust Masked Denoising Autoencoder (R-MDAE)
for data quality scoring & explainable anomaly attribution (pure NumPy).

Key design ideas:
1. Robust Median/MAD input scaling so extreme outliers don't distort feature scales.
2. Stochastic feature masking during training so the network learns genuine
   cross-feature manifold structure instead of the identity mapping.
3. IRLS (Iteratively Reweighted Least Squares) Cauchy sample weighting during
   training so dirty samples automatically receive low gradient weight and
   cannot poison the learned "clean manifold".
4. Dual anomaly signal: per-feature reconstruction residual + latent bottleneck
   deviation, yielding both a [0, 100] quality score and human-readable
   per-feature attribution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import os
import tempfile
import numpy as np


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))))


def _gelu_grad(x: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    inner = c * (x + 0.044715 * (x ** 3))
    t = np.tanh(inner)
    sech2 = 1.0 - t * t
    return 0.5 * (1.0 + t) + 0.5 * x * sech2 * c * (1.0 + 3.0 * 0.044715 * (x ** 2))


class RobustScaler:
    """Median / MAD scaler that remains stable even under 30%+ corrupted records."""

    def __init__(self, clip_val: float = 6.0):
        self.clip_val = clip_val
        self.median_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "RobustScaler":
        X = np.asarray(X, dtype=np.float64)
        self.median_ = np.median(X, axis=0)
        mad = np.median(np.abs(X - self.median_), axis=0)
        scale = 1.4826 * mad
        # Fallback to std if a feature has zero MAD (e.g. sparse spikes like clipping)
        std = np.std(X, axis=0)
        zero_mad = scale < 1e-5
        scale = np.where(zero_mad, np.where(std > 1e-5, std, 1.0), scale)
        self.scale_ = scale
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.median_ is not None and self.scale_ is not None
        Z = (np.asarray(X, dtype=np.float64) - self.median_) / self.scale_
        return np.clip(Z, -self.clip_val, self.clip_val)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


@dataclass
class ScoreOutput:
    quality_scores: np.ndarray                  # [N], 0..100 (higher = closer to clean manifold)
    anomaly_scores: np.ndarray                  # [N], >= 0 (higher = more anomalous)
    feature_residuals: np.ndarray               # [N, D], per-feature squared error
    latent_vectors: np.ndarray                  # [N, Z], compressed representation
    top_reasons: List[List[Tuple[str, float]]]  # Top contributing features per record
    threshold: float                            # Recommended anomaly cutoff


class PrismCleanNet:
    """
    Pure-NumPy self-supervised neural quality & anomaly scoring model.

    Architecture:
        Input(D) -> Linear(D, H) -> LayerNorm -> GELU
                 -> Linear(H, Z) (Latent Manifold)
                 -> Linear(Z, H) -> LayerNorm -> GELU
                 -> Linear(H, D) (Reconstructed Clean Feature Vector)
    """

    def __init__(
        self,
        hidden_dim: int = 24,
        latent_dim: Optional[int] = None,
        mask_prob: float = 0.15,
        noise_std: float = 0.05,
        lr: float = 8e-3,
        weight_decay: float = 1e-4,
        epochs: int = 260,
        seed: int = 42,
    ):
        for name, val in (
            ("mask_prob", mask_prob),
            ("noise_std", noise_std),
            ("lr", lr),
            ("weight_decay", weight_decay),
        ):
            if isinstance(val, bool) or not math.isfinite(float(val)):
                raise ValueError(f"{name} must be a finite number, got {val!r}")
        if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 1:
            raise ValueError(f"hidden_dim must be an integer >= 1, got {hidden_dim!r}")
        if latent_dim is not None and (isinstance(latent_dim, bool) or not isinstance(latent_dim, int) or latent_dim < 1):
            raise ValueError(f"latent_dim must be None or an integer >= 1, got {latent_dim!r}")
        if not (0.0 <= mask_prob < 1.0):
            raise ValueError(f"mask_prob must be in [0.0, 1.0), got {mask_prob!r}")
        if noise_std < 0.0:
            raise ValueError(f"noise_std must be >= 0.0, got {noise_std!r}")
        if lr <= 0.0:
            raise ValueError(f"lr must be > 0.0, got {lr!r}")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0.0, got {weight_decay!r}")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError(f"epochs must be an integer >= 1, got {epochs!r}")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"seed must be a non-negative integer, got {seed!r}")

        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.mask_prob = mask_prob
        self.noise_std = noise_std
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.seed = seed

        self.scaler = RobustScaler()
        self.feature_names: List[str] = []
        self.params: Dict[str, np.ndarray] = {}
        self.latent_center_: Optional[np.ndarray] = None
        self.latent_scale_: Optional[np.ndarray] = None
        self.train_history_: List[float] = []
        self.input_dim_: int = 0
        self.z_dim_: int = 0

    def _init_params(self, input_dim: int, rng: np.random.Generator) -> None:
        self.input_dim_ = input_dim
        self.z_dim_ = self.latent_dim or max(2, min(6, input_dim // 2))
        h = max(self.hidden_dim, input_dim * 2)

        def xavier(fan_in: int, fan_out: int) -> np.ndarray:
            limit = math.sqrt(6.0 / (fan_in + fan_out))
            return rng.uniform(-limit, limit, size=(fan_in, fan_out))

        self.params = {
            "W1": xavier(input_dim, h),
            "b1": np.zeros(h),
            "g1": np.ones(h),
            "beta1": np.zeros(h),
            "W2": xavier(h, self.z_dim_),
            "b2": np.zeros(self.z_dim_),
            "W3": xavier(self.z_dim_, h),
            "b3": np.zeros(h),
            "g3": np.ones(h),
            "beta3": np.zeros(h),
            "W4": xavier(h, input_dim),
            "b4": np.zeros(input_dim),
        }

    @staticmethod
    def _layernorm_fwd(x: np.ndarray, g: np.ndarray, beta: np.ndarray, eps: float = 1e-5):
        mean = x.mean(axis=1, keepdims=True)
        var = x.var(axis=1, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + eps)
        x_hat = (x - mean) * inv_std
        out = g * x_hat + beta
        return out, (x_hat, inv_std, g)

    @staticmethod
    def _layernorm_bwd(dout: np.ndarray, cache):
        x_hat, inv_std, g = cache
        D = dout.shape[1]
        dg = np.sum(dout * x_hat, axis=0)
        dbeta = np.sum(dout, axis=0)
        dx_hat = dout * g
        dx = (inv_std / D) * (
            D * dx_hat
            - np.sum(dx_hat, axis=1, keepdims=True)
            - x_hat * np.sum(dx_hat * x_hat, axis=1, keepdims=True)
        )
        return dx, dg, dbeta

    def _forward(self, X: np.ndarray):
        p = self.params
        a1 = X @ p["W1"] + p["b1"]
        n1, ln1_cache = self._layernorm_fwd(a1, p["g1"], p["beta1"])
        h1 = _gelu(n1)

        z = h1 @ p["W2"] + p["b2"]

        a3 = z @ p["W3"] + p["b3"]
        n3, ln3_cache = self._layernorm_fwd(a3, p["g3"], p["beta3"])
        h3 = _gelu(n3)

        out = h3 @ p["W4"] + p["b4"]
        cache = (X, n1, ln1_cache, h1, z, n3, ln3_cache, h3)
        return out, z, cache

    def fit(self, X: np.ndarray, feature_names: Optional[List[str]] = None) -> "PrismCleanNet":
        """Train PrismCleanNet directly on raw (potentially dirty) feature matrix X [N, D]."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] < 4:
            raise ValueError("PrismCleanNet requires at least 4 samples with shape [N, D].")

        N, D = X.shape
        self.feature_names = feature_names or [f"f{i}" for i in range(D)]
        X_scaled = self.scaler.fit_transform(X)

        rng = np.random.default_rng(self.seed)
        self._init_params(D, rng)

        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(val) for k, val in self.params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        self.train_history_ = []
        warmup_epochs = max(20, int(self.epochs * 0.15))
        sample_weights = np.ones((N, 1), dtype=np.float64)

        for epoch in range(1, self.epochs + 1):
            mask = (rng.random(X_scaled.shape) >= self.mask_prob).astype(np.float64)
            X_noisy = X_scaled * mask + rng.normal(0.0, self.noise_std, size=X_scaled.shape)

            out, _, cache = self._forward(X_noisy)
            X_in, n1, ln1_cache, h1, z, n3, ln3_cache, h3 = cache

            diff = out - X_scaled
            per_sample_mse = np.mean(diff ** 2, axis=1, keepdims=True)

            if epoch > warmup_epochs:
                med = float(np.median(per_sample_mse))
                mad = float(np.median(np.abs(per_sample_mse - med)))
                scale = max(med + 1.4826 * mad, 1e-4)
                raw_w = 1.0 / (1.0 + (per_sample_mse / (2.0 * scale)) ** 2)
                sample_weights = raw_w / (np.mean(raw_w) + 1e-8)

            loss = float(np.mean(sample_weights * per_sample_mse))
            self.train_history_.append(loss)

            dout = (2.0 / (N * D)) * sample_weights * diff
            grads: Dict[str, np.ndarray] = {}

            grads["W4"] = h3.T @ dout + self.weight_decay * self.params["W4"]
            grads["b4"] = np.sum(dout, axis=0)
            dh3 = dout @ self.params["W4"].T

            dn3 = dh3 * _gelu_grad(n3)
            da3, grads["g3"], grads["beta3"] = self._layernorm_bwd(dn3, ln3_cache)

            grads["W3"] = z.T @ da3 + self.weight_decay * self.params["W3"]
            grads["b3"] = np.sum(da3, axis=0)
            dz = da3 @ self.params["W3"].T

            grads["W2"] = h1.T @ dz + self.weight_decay * self.params["W2"]
            grads["b2"] = np.sum(dz, axis=0)
            dh1 = dz @ self.params["W2"].T

            dn1 = dh1 * _gelu_grad(n1)
            da1, grads["g1"], grads["beta1"] = self._layernorm_bwd(dn1, ln1_cache)

            grads["W1"] = X_in.T @ da1 + self.weight_decay * self.params["W1"]
            grads["b1"] = np.sum(da1, axis=0)

            lr_t = self.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * epoch / self.epochs)))
            for k in self.params:
                g = np.clip(grads[k], -5.0, 5.0)
                m[k] = beta1 * m[k] + (1.0 - beta1) * g
                v[k] = beta2 * v[k] + (1.0 - beta2) * (g * g)
                m_hat = m[k] / (1.0 - beta1 ** epoch)
                v_hat = v[k] / (1.0 - beta2 ** epoch)
                self.params[k] -= lr_t * m_hat / (np.sqrt(v_hat) + eps)

        out_clean, z_clean, _ = self._forward(X_scaled)
        recon_mse = np.mean((out_clean - X_scaled) ** 2, axis=1)
        core_mask = recon_mse <= np.percentile(recon_mse, 70)
        z_core = z_clean[core_mask] if np.sum(core_mask) >= 3 else z_clean
        self.latent_center_ = np.median(z_core, axis=0)
        z_mad = np.median(np.abs(z_core - self.latent_center_), axis=0)
        self.latent_scale_ = np.maximum(1.4826 * z_mad, 0.25)
        return self

    def score(self, X: np.ndarray, feature_weights: Optional[np.ndarray] = None) -> ScoreOutput:
        """Score records on [0, 100] quality scale and return per-feature anomaly attribution."""
        X_scaled = self.scaler.transform(X)
        out, z, _ = self._forward(X_scaled)

        sq_err = (out - X_scaled) ** 2
        if feature_weights is not None:
            fw = np.asarray(feature_weights, dtype=np.float64).reshape(1, -1)
            fw = fw / (np.mean(fw) + 1e-8)
            weighted_err = sq_err * fw
        else:
            weighted_err = sq_err

        recon_score = np.mean(weighted_err, axis=1)

        assert self.latent_center_ is not None and self.latent_scale_ is not None
        z_dev = (z - self.latent_center_) / self.latent_scale_
        latent_score = np.mean(z_dev ** 2, axis=1)

        anomaly = 0.72 * recon_score + 0.28 * latent_score

        med = float(np.median(anomaly))
        mad = float(np.median(np.abs(anomaly - med)))
        robust_sigma = max(1.4826 * mad, 0.08)
        threshold = med + 2.5 * robust_sigma

        rel = np.maximum(0.0, anomaly - med * 0.5) / (robust_sigma * 3.0 + 1e-6)
        quality = 100.0 * np.exp(-0.55 * rel)
        quality = np.clip(quality, 0.0, 100.0)

        top_reasons: List[List[Tuple[str, float]]] = []
        row_sums = np.sum(weighted_err, axis=1, keepdims=True) + 1e-9
        shares = weighted_err / row_sums
        for i in range(len(X)):
            order = np.argsort(shares[i])[::-1][:3]
            reasons = [
                (self.feature_names[idx], float(shares[i, idx]))
                for idx in order
                if shares[i, idx] >= 0.12
            ]
            top_reasons.append(reasons)

        return ScoreOutput(
            quality_scores=quality,
            anomaly_scores=anomaly,
            feature_residuals=weighted_err,
            latent_vectors=z,
            top_reasons=top_reasons,
            threshold=threshold,
        )

    def save(self, path: str) -> None:
        abs_path = os.path.abspath(path)
        parent = os.path.dirname(abs_path)
        os.makedirs(parent, exist_ok=True)
        payload = {
            **{f"param_{k}": v for k, v in self.params.items()},
            "scaler_median": self.scaler.median_,
            "scaler_scale": self.scaler.scale_,
            "latent_center": self.latent_center_,
            "latent_scale": self.latent_scale_,
            "feature_names": np.array(self.feature_names, dtype=object),
            "meta": np.array([self.input_dim_, self.z_dim_], dtype=np.int64),
        }
        fd, tmp_path = tempfile.mkstemp(dir=parent, prefix=".prismclean_model_", suffix=".npz")
        os.close(fd)
        try:
            with open(tmp_path, "wb") as f:
                np.savez(f, **payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, abs_path)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            raise

    @classmethod
    def load(cls, path: str) -> "PrismCleanNet":
        data = np.load(path, allow_pickle=True)
        meta = data["meta"]
        model = cls(latent_dim=int(meta[1]))
        model.input_dim_ = int(meta[0])
        model.z_dim_ = int(meta[1])
        model.params = {
            k.replace("param_", ""): data[k]
            for k in data.files
            if k.startswith("param_")
        }
        model.scaler.median_ = data["scaler_median"]
        model.scaler.scale_ = data["scaler_scale"]
        model.latent_center_ = data["latent_center"]
        model.latent_scale_ = data["latent_scale"]
        model.feature_names = [str(x) for x in data["feature_names"].tolist()]
        return model
