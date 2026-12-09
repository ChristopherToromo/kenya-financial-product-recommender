"""Steps 4-5 - Five recommenders, from a popularity baseline to a learning-to-rank hybrid.

Every model takes the products a person already holds (their "basket", a 0/1 row per adult)
and returns a score for every product. Products already held are never recommended.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

from src import config

SEGMENT = ["wealth_quintile", "urban_rural"]


class Popularity:
    """Recommend what most adults use (survey-weighted)."""

    name = "Popularity"

    def fit(self, M, users):
        self.p = np.average(M, axis=0, weights=users[config.WEIGHT])
        return self

    def score(self, B, users):
        return np.tile(self.p, (len(B), 1))


class SegmentPopularity:
    """Recommend what most adults in the same wealth quintile and area (urban/rural) use."""

    name = "Segment popularity"

    def fit(self, M, users):
        self.glob = np.average(M, axis=0, weights=users[config.WEIGHT])
        d = pd.DataFrame(M * users[config.WEIGHT].to_numpy()[:, None])
        d["w"] = users[config.WEIGHT].to_numpy()
        keys = users[SEGMENT].astype(str).agg("|".join, axis=1).to_numpy()
        g = d.groupby(keys).sum()
        self.table = {k: (row.iloc[:-1] / row["w"]).to_numpy() for k, row in g.iterrows()}
        return self

    def score(self, B, users):
        keys = users[SEGMENT].astype(str).agg("|".join, axis=1)
        return np.vstack([self.table.get(k, self.glob) for k in keys])


class ItemItem:
    """Item-to-item collaborative filtering: P(product j | holds product i), averaged over the basket.

    The classic "people who use X also use Y". Falls back to popularity for an empty basket.
    """

    name = "Item-item CF"

    def fit(self, M, users):
        w = users[config.WEIGHT].to_numpy()
        co = (M * w[:, None]).T @ M                  # weighted co-holding counts
        held = np.diag(co).copy()
        self.cond = co / np.maximum(held[:, None], 1e-9)   # row i: P(j | i)
        np.fill_diagonal(self.cond, 0)
        self.pop = np.average(M, axis=0, weights=w)
        self.lift = self.cond / np.maximum(self.pop[None, :], 1e-9)
        return self

    def score(self, B, users=None):
        B = np.asarray(B, dtype=float)
        n = B.sum(axis=1, keepdims=True)
        s = (B @ self.cond) / np.maximum(n, 1)
        return np.where(n > 0, s, self.pop)


class LatentFactors:
    """Matrix factorisation: truncated SVD of the adult x product matrix (k latent factors)."""

    name = "Matrix factorisation (SVD)"

    def fit(self, M, users):
        w = np.sqrt(users[config.WEIGHT].to_numpy())[:, None]
        self.svd = TruncatedSVD(config.SVD_COMPONENTS, random_state=config.RANDOM_STATE).fit(M * w)
        self.V = self.svd.components_
        self.pop = np.average(M, axis=0, weights=users[config.WEIGHT])
        return self

    def score(self, B, users=None):
        B = np.asarray(B, dtype=float)
        s = B @ self.V.T @ self.V
        return np.where(B.sum(axis=1, keepdims=True) > 0, s, self.pop)


def recommendable(n_items=None) -> np.ndarray:
    from src.data import ITEMS
    return np.array([i not in config.NOT_RECOMMENDED for i in ITEMS])


def mask_one(M, rng):
    """Hide one held, recommendable product per adult at random.

    Adults with no recommendable product are skipped. Returns (basket, hidden index, row ids)."""
    ok = recommendable()
    rows = np.where((M[:, ok]).sum(axis=1) > 0)[0]
    hidden = np.array([rng.choice(np.flatnonzero(M[r] * ok)) for r in rows])
    B = M[rows].copy()
    B[np.arange(len(rows)), hidden] = 0
    return B, hidden, rows


class HybridRanker:
    """Learning to rank (LightGBM LambdaRank) on who the person is + what they hold + the
    scores of the simpler models. Works for adults with no products too (cold start)."""

    name = "Hybrid ranker (LightGBM)"

    def __init__(self):
        self.base = [Popularity(), SegmentPopularity(), ItemItem(), LatentFactors()]
        self.levels = {}

    def _frame(self, B, users):
        n, m = B.shape
        base = [b.score(B, users) for b in self.base]
        u = users.reset_index(drop=True)
        f = pd.DataFrame({
            "query": np.repeat(np.arange(n), m),
            "item": np.tile(np.arange(m), n),
            "basket_size": np.repeat(B.sum(axis=1), m),
            **{f"score_{i}": s.ravel() for i, s in enumerate(base)},
        })
        for j in range(m):
            f[f"holds_{j}"] = np.repeat(B[:, j], m)
        for c in config.USER_CATEGORICAL:
            f[c] = pd.Categorical(np.repeat(u[c].to_numpy(), m), categories=self.levels.get(c))
        for c in config.USER_NUMERIC:
            f[c] = np.repeat(u[c].to_numpy(dtype=float), m)
        f["item"] = f["item"].astype("category")
        candidate = ((B == 0) & recommendable()[None, :]).ravel()
        return f, candidate

    def _examples(self, M, users, rng):
        Bs, ys, us = [], [], []
        for _ in range(config.MASKS_PER_USER):
            B, hidden, rows = mask_one(M, rng)
            y = np.zeros_like(B)
            y[np.arange(len(rows)), hidden] = 1
            Bs.append(B), ys.append(y), us.append(users.iloc[rows])
        B, y, u = np.vstack(Bs), np.vstack(ys), pd.concat(us)
        f, cand = self._frame(B, u)
        f, y = f[cand], y.ravel()[cand]
        groups = f.groupby("query", sort=True).size().to_numpy()
        return f.drop(columns="query"), y, groups

    def fit(self, M, users, M_valid, users_valid):
        for b in self.base:
            b.fit(M, users)
        self.levels = {c: sorted(users[c].astype(str).unique()) for c in config.USER_CATEGORICAL}
        rng = np.random.default_rng(config.RANDOM_STATE)
        X, y, g = self._examples(M, users, rng)
        Xv, yv, gv = self._examples(M_valid, users_valid, rng)
        self.model = lgb.LGBMRanker(
            objective="lambdarank", n_estimators=2000, learning_rate=0.03, num_leaves=31,
            min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=config.RANDOM_STATE, verbose=-1,
        ).fit(X, y, group=g, eval_set=[(Xv, yv)], eval_group=[gv], eval_at=[config.K],
              callbacks=[lgb.early_stopping(100, verbose=False)])
        self.columns = list(X.columns)
        return self

    def score(self, B, users):
        f, _ = self._frame(np.asarray(B), users)
        s = self.model.predict(f[self.columns], num_iteration=self.model.best_iteration_)
        return s.reshape(len(B), -1)


def recommend(scores, B, k=config.K):
    """Top-k product indices per adult, never recommending a product already held."""
    s = np.where((np.asarray(B) > 0) | ~recommendable()[None, :], -np.inf, scores)
    return np.argsort(-s, axis=1, kind="stable")[:, :k]
