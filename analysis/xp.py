"""Cross-product regression engine with year-clustered inference.  Hi!ckathon #7, group38.

Why: a parliament has 300k+ speeches but only 18-38 years.  A year trend is identified from between-year variation,
so speech-level (HC1) standard errors overstate precision.  Every regression here is computed from per-year cross
products (X'X, X'Y, sums of squares), which gives, without touching the rows again:
  * OLS for any subset of design columns (nested models, specification curves);
  * cluster-robust (CR1) standard errors by year, with t(G-1) critical values;
  * the Gelbach (2016, JLE) decomposition of how much of a slope each control group explains;
  * a year (cluster) bootstrap (resample whole years) for any of the above;
  * year-fixed-effect "adjusted" yearly means (within-year regression on the controls).
"""
from __future__ import annotations

import numpy as np
from scipy import stats


class YearXP:
    """Per-year cross products of a design ``X`` (n x k, first column = constant) and outcomes ``Y`` (n x m)."""

    def __init__(self, years: np.ndarray, X: np.ndarray, Y: np.ndarray, xnames: list[str], ynames: list[str]):
        years = np.asarray(years)
        order = np.argsort(years, kind="stable")
        years, X, Y = years[order], np.asarray(X, np.float64)[order], np.asarray(Y, np.float64)[order]
        self.years, start = np.unique(years, return_index=True)
        stop = np.r_[start[1:], len(years)]
        G, k, m = len(self.years), X.shape[1], Y.shape[1]
        self.S = np.empty((G, k, k))
        self.C = np.empty((G, k, m))
        self.Q = np.empty((G, m))
        for g, (a, b) in enumerate(zip(start, stop)):
            x, y = X[a:b], Y[a:b]
            self.S[g] = x.T @ x
            self.C[g] = x.T @ y
            self.Q[g] = (y * y).sum(axis=0)
        self.n = self.S[:, 0, 0].copy()
        self.xnames, self.ynames = list(xnames), list(ynames)
        self.xi = {c: i for i, c in enumerate(xnames)}
        self.yi = {c: i for i, c in enumerate(ynames)}

    # ------------------------------------------------------------------ helpers
    def cols(self, names: list[str]) -> list[int]:
        return [self.xi[c] for c in names]

    def usable(self, names: list[str], w: np.ndarray | None = None) -> list[str]:
        """Drop design columns that are constant (zero centred variance) in this sample, e.g. an empty length bin."""
        w = np.ones(len(self.years)) if w is None else w
        S = np.einsum("g,gij->ij", w, self.S)
        N = S[0, 0]
        keep = []
        for c in names:
            j = self.xi[c]
            if j == 0:
                keep.append(c)
                continue
            var = S[j, j] / N - (S[0, j] / N) ** 2
            if var > 1e-10 * max(1.0, S[j, j] / N):
                keep.append(c)
        return keep

    @staticmethod
    def _pinv(A: np.ndarray) -> np.ndarray:
        """Scaled pseudo-inverse.  Columns with (numerically) zero variance (e.g. a format-era dummy that is constant
        within every year under year fixed effects) are dropped (their coefficient is set to 0, not blown up)."""
        dg = np.diag(A).copy()
        keep = dg > 1e-9 * max(dg.max(), 1e-300)
        out = np.zeros_like(A)
        if keep.any():
            Ak = A[np.ix_(keep, keep)]
            d = np.sqrt(np.diag(Ak))
            out[np.ix_(keep, keep)] = np.linalg.pinv(Ak / np.outer(d, d), rcond=1e-10) / np.outer(d, d)
        return out

    # ------------------------------------------------------------------ OLS
    def ols(self, names: list[str], w: np.ndarray | None = None, se: bool = True) -> dict:
        """OLS of every outcome on the columns ``names`` (must include "const").

        Returns ``beta`` (k x m); with ``se`` also CR1 year-clustered ``se`` (k x m), ``G``, ``N``, ``df`` = G-1.
        ``w`` = per-year multiplicities (year bootstrap); default 1.
        """
        J = self.cols(names)
        w = np.ones(len(self.years)) if w is None else w
        S = self.S[:, J][:, :, J]
        C = self.C[:, J, :]
        A = np.einsum("g,gij->ij", w, S)
        Ai = self._pinv(A)
        beta = Ai @ np.einsum("g,gim->im", w, C)
        out = {"names": names, "beta": beta}
        if se:
            sc = C - np.einsum("gij,jm->gim", S, beta)                     # per-year score X_t' e_t
            meat = np.einsum("g,gim,gjm->mij", w, sc, sc)                   # (m, k, k)
            G = int((w > 0).sum())
            N = float(np.dot(w, self.n))
            kk = len(J)
            corr = (G / max(G - 1, 1)) * ((N - 1) / max(N - kk, 1))
            V = corr * np.einsum("ij,mjk,kl->mil", Ai, meat, Ai)
            out.update(se=np.sqrt(np.clip(np.einsum("mii->im", V), 0, None)), G=G, N=N, df=max(G - 1, 1))
        return out

    def coef(self, names: list[str], term: str, y: str, level: float = 0.95) -> dict:
        """One coefficient with its year-clustered CI (t with G-1 df)."""
        r = self.ols(names)
        j, m = names.index(term), self.yi[y]
        b, s = r["beta"][j, m], r["se"][j, m]
        t = stats.t.ppf(0.5 + level / 2, r["df"])
        return dict(est=b, se=s, lo=b - t * s, hi=b + t * s, p=2 * stats.t.sf(abs(b / s), r["df"]) if s > 0 else np.nan,
                    G=r["G"], N=r["N"])

    # ------------------------------------------------------------------ Gelbach
    def gelbach(self, base: list[str], groups: dict[str, list[str]], term: str, w: np.ndarray | None = None) -> dict:
        """Gelbach decomposition of the change in ``term``'s coefficient from ``base`` to base + all groups.

        beta_base - beta_full = sum_groups sum_{j in group} delta_j * gamma_j, where gamma_j is the full-model coefficient
        of control j and delta_j the coefficient of ``term`` in the auxiliary regression of control j on ``base``.
        Returns, per outcome, base / full coefficients and each group's explained part (exact, sums to the gap).
        """
        w = np.ones(len(self.years)) if w is None else w
        ctrl = [c for g in groups.values() for c in g]
        full = base + ctrl
        rb = self.ols(base, w, se=False)["beta"]
        rf = self.ols(full, w, se=False)["beta"]
        Jb, Jc = self.cols(base), self.cols(ctrl)
        A00 = np.einsum("g,gij->ij", w, self.S[:, Jb][:, :, Jb])
        A0c = np.einsum("g,gij->ij", w, self.S[:, Jb][:, :, Jc])
        delta = (self._pinv(A00) @ A0c)[base.index(term)]                  # (n_ctrl,)
        gamma = rf[len(base):]                                               # (n_ctrl, m)
        contrib, k = {}, 0
        for g, cs in groups.items():
            contrib[g] = (delta[k:k + len(cs), None] * gamma[k:k + len(cs)]).sum(axis=0)
            k += len(cs)
        return {"base": rb[base.index(term)], "full": rf[full.index(term)], "contrib": contrib}

    # ------------------------------------------------------------------ bootstrap
    def boot_weights(self, n_boot: int, rng: np.random.Generator) -> np.ndarray:
        """(n_boot x G) year multiplicities: whole years drawn with replacement."""
        G = len(self.years)
        return np.stack([np.bincount(rng.integers(0, G, G), minlength=G).astype(float) for _ in range(n_boot)])

    # ------------------------------------------------------------------ adjusted yearly means
    def adjusted_year_means(self, controls: list[str]) -> dict:
        """Year fixed effects + ``controls``: adjusted mean_t = ybar_t - (xbar_t - xbar)' gamma (within-year gamma).

        Also returns raw means and the within-year SE of the raw mean (speech-level; descriptive only).
        """
        J = self.cols(controls)
        n = self.n
        sx = self.S[:, 0, J]                                                 # (G, kc) sums of controls
        sy = self.C[:, 0, :]                                                 # (G, m)
        W = self.S[:, J][:, :, J] - np.einsum("gi,gj->gij", sx, sx) / n[:, None, None]
        wv = self.C[:, J, :] - np.einsum("gi,gm->gim", sx, sy) / n[:, None, None]
        gamma = self._pinv(W.sum(axis=0)) @ wv.sum(axis=0)                   # (kc, m)
        xbar_t = sx / n[:, None]
        xbar = sx.sum(axis=0) / n.sum()
        ybar = sy / n[:, None]
        adj = ybar - (xbar_t - xbar) @ gamma
        var = (self.Q - sy ** 2 / n[:, None]) / np.maximum(n[:, None] - 1, 1)
        return {"years": self.years, "n": n, "raw": ybar, "adj": adj, "se": np.sqrt(var / n[:, None]), "gamma": gamma}

    def fe_ols(self, controls: list[str], level: float = 0.95) -> dict:
        """Year fixed effects + ``controls`` (no constant needed): within-year OLS coefficients with CR1 year-clustered
        SEs (the within-year score of year t is w_t - W_t gamma).  Returns dict of arrays (kc x m): est, se, lo, hi, p."""
        J = self.cols(controls)
        n = self.n
        sx = self.S[:, 0, J]
        sy = self.C[:, 0, :]
        W = self.S[:, J][:, :, J] - np.einsum("gi,gj->gij", sx, sx) / n[:, None, None]
        wv = self.C[:, J, :] - np.einsum("gi,gm->gim", sx, sy) / n[:, None, None]
        Ai = self._pinv(W.sum(axis=0))
        gamma = Ai @ wv.sum(axis=0)
        sc = wv - np.einsum("gij,jm->gim", W, gamma)
        meat = np.einsum("gim,gjm->mij", sc, sc)
        G, N, kk = len(self.years), n.sum(), len(J) + len(self.years)
        corr = (G / max(G - 1, 1)) * ((N - 1) / max(N - kk, 1))
        V = corr * np.einsum("ij,mjk,kl->mil", Ai, meat, Ai)
        se = np.sqrt(np.clip(np.einsum("mii->im", V), 0, None))
        t = stats.t.ppf(0.5 + level / 2, max(G - 1, 1))
        with np.errstate(divide="ignore", invalid="ignore"):
            p = 2 * stats.t.sf(np.abs(gamma / se), max(G - 1, 1))
        return {"names": controls, "est": gamma, "se": se, "lo": gamma - t * se, "hi": gamma + t * se, "p": p,
                "G": G, "N": N}

    def total_sd(self) -> np.ndarray:
        """Speech-level SD of every outcome over the whole sample (for 'SD per decade' units)."""
        N = self.n.sum()
        s1 = self.C[:, 0, :].sum(axis=0)
        s2 = self.Q.sum(axis=0)
        return np.sqrt((s2 - s1 ** 2 / N) / (N - 1))

    def total_mean(self) -> np.ndarray:
        return self.C[:, 0, :].sum(axis=0) / self.n.sum()


def tucker(a: np.ndarray, b: np.ndarray) -> float:
    """Tucker congruence coefficient between two loading vectors."""
    return float(np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b)))
