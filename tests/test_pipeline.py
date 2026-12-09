import numpy as np
import pandas as pd

from src import config, data
from src import evaluate as E
from src import recommenders as R

N = len(data.ITEMS)
MM = data.ITEMS.index("Mobile money")


def _users(n):
    return pd.DataFrame({config.WEIGHT: np.ones(n), "wealth_quintile": ["Middle"] * n, "urban_rural": ["Rural"] * n})


def test_recommend_skips_held_and_mobile_money():
    scores = np.arange(N, dtype=float)[None, :]  # highest index scores highest
    B = np.zeros((1, N), dtype=int)
    B[0, N - 1] = 1
    top = R.recommend(scores, B, k=3)[0]
    assert N - 1 not in top and MM not in top
    assert list(top) == sorted(top, reverse=True)


def test_rank_is_pessimistic_on_ties():
    B = np.zeros((1, N), dtype=int)
    hidden = np.array([1])
    r = E.ranks(np.zeros((1, N)), B, hidden)  # all tied: worst possible rank among candidates
    assert r[0] == N - 1  # mobile money is not a candidate


def test_metrics_perfect_ranker():
    m = E.metrics([1, 1, 1])
    assert m["hit_rate@1"] == 1 and m["ndcg@3"] == 1 and m["mrr"] == 1


def test_mask_one_hides_exactly_one_recommendable_item():
    rng = np.random.default_rng(0)
    M = np.zeros((3, N), dtype=int)
    M[0, [MM, 1, 2]] = 1
    M[1, MM] = 1           # only mobile money -> skipped
    M[2, 5] = 1
    B, hidden, rows = R.mask_one(M, rng)
    assert list(rows) == [0, 2]
    assert (M[rows].sum(1) - B.sum(1) == 1).all()
    assert MM not in hidden


def test_item_item_learns_co_holding():
    M = np.zeros((4, N), dtype=int)
    M[:, 1] = 1
    M[:2, 2] = 1           # everyone with item 1; half also hold item 2; nobody holds item 3
    cf = R.ItemItem().fit(M, _users(4))
    assert np.isclose(cf.cond[2, 1], 1.0) and np.isclose(cf.cond[1, 2], 0.5)
    B = np.zeros((1, N), dtype=int)
    B[0, 1] = 1
    s = cf.score(B)
    assert s[0, 2] > s[0, 3]
