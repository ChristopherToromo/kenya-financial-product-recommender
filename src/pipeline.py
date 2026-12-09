"""Run the whole project end to end: python -m src.pipeline"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from src import config, data, plots
from src import evaluate as E
from src import recommenders as R


def main() -> dict:
    # Step 2-3: data and exploration
    df = data.load()
    M = data.matrix(df)
    w = df[config.WEIGHT].to_numpy()
    items = data.ITEMS
    rec = R.recommendable()
    share = pd.Series(np.average(M, axis=0, weights=w), index=items)
    held = (M[:, rec]).sum(axis=1)
    results = {"dataset": {
        "adults": len(df), "adults_represented_millions": round(w.sum() / 1e6, 2), "products": len(items),
        "adoption": share.round(4).to_dict(),
        "share_with_no_recommendable_product": round(float(np.average(held == 0, weights=w)), 4),
        "mean_products_held": round(float(np.average(M.sum(axis=1), weights=w)), 2),
    }}
    plots.adoption(share)
    cf_all = R.ItemItem().fit(M, df)
    lift = pd.DataFrame(cf_all.lift, index=items, columns=items)
    plots.lift_heatmap(lift)
    pairs = lift.where(~np.eye(len(items), dtype=bool)).stack().sort_values(ascending=False)
    results["top_lift_pairs"] = {f"{a} -> {b}": round(v, 2) for (a, b), v in pairs.head(8).items()}

    # Step 4-5: models, trained on whole survey clusters
    split = data.cluster_split(df)
    tr, va, te = [(split == s).to_numpy() for s in ("train", "valid", "test")]
    rng = np.random.default_rng(config.RANDOM_STATE + 1)
    Bv, hv, rv = R.mask_one(M[va], rng)
    best_k = max([1, 2, 3, 4, 6], key=lambda k: (
        setattr(config, "SVD_COMPONENTS", k),
        E.metrics(E.ranks(R.LatentFactors().fit(M[tr], df[tr]).score(Bv), Bv, hv))[f"hit_rate@{config.K}"])[1])
    config.SVD_COMPONENTS = best_k
    hybrid = R.HybridRanker().fit(M[tr], df[tr], M[va], df[va])
    models = hybrid.base + [hybrid]

    # Step 6: leave-one-out evaluation on test clusters
    B, hidden, rows = R.mask_one(M[te], np.random.default_rng(config.RANDOM_STATE + 2))
    users = df[te].iloc[rows]
    wt = users[config.WEIGHT].to_numpy()
    size = (B[:, rec]).sum(axis=1)
    table, by_size, rank_of = {}, {}, {}
    for m in models:
        r = E.ranks(m.score(B, users), B, hidden)
        rank_of[m.name] = r
        table[m.name] = E.metrics(r)
        table[m.name]["weighted_hit_rate@3"] = E.metrics(r, wt)[f"hit_rate@{config.K}"]
        by_size[m.name] = {s: E.metrics(r[np.minimum(size, 3) == s])[f"hit_rate@{config.K}"] for s in range(4)}
    t = pd.DataFrame(table).T
    results["svd_components"] = best_k
    results["ranker_trees"] = int(hybrid.model.best_iteration_)
    results["test"] = t.to_dict(orient="index")
    best_base = t.drop(index=hybrid.name)[f"hit_rate@{config.K}"].idxmax()
    results["best_baseline"] = best_base
    plots.model_comparison(t)
    bs = pd.DataFrame(by_size).rename(index={3: "3+"})[[hybrid.name, best_base, "Popularity"]]
    results["hit_rate_by_basket_size"] = bs.to_dict()
    results["test_by_basket_size_n"] = {str(s): int((np.minimum(size, 3) == s).sum()) for s in range(4)}
    plots.by_basket(bs)

    # Accuracy by group (hybrid), with cluster bootstrap CIs
    hit = (rank_of[hybrid.name] <= config.K).astype(float)
    cl = users[config.CLUSTER].to_numpy()
    groups = {
        **{f"Sex: {g}": users["sex"].astype(str).to_numpy() == g for g in ["Male", "Female"]},
        **{f"Area: {g}": users["urban_rural"].to_numpy() == g for g in ["Urban", "Rural"]},
        **{f"Wealth: {g}": users["wealth_quintile"].to_numpy() == g for g in ["Lowest", "Middle", "Highest"]},
    }
    boot = np.random.default_rng(0)
    uc = np.unique(cl)
    fair = {}
    for g, m in groups.items():
        est = []
        for _ in range(300):
            pick = boot.choice(uc, len(uc))
            idx = np.concatenate([np.flatnonzero((cl == c) & m) for c in pick])
            est.append(hit[idx].mean())
        fair[g] = {"hit": hit[m].mean(), "lo": np.percentile(est, 2.5), "hi": np.percentile(est, 97.5), "n": int(m.sum())}
    fair = pd.DataFrame(fair).T
    plots.fairness(fair)
    results["hit_rate_by_group"] = fair.round(3).to_dict(orient="index")

    # Step 7: next best product for every adult in Kenya, scored by a model that never saw them
    # is not possible for train clusters, so national counts use the test and validation clusters
    # (weights scaled up to the national adult population).
    hold = va | te
    s = hybrid.score(M[hold], df[hold])
    top = R.recommend(s, M[hold], k=config.K)
    wh = df.loc[hold, config.WEIGHT].to_numpy()
    wh = wh * w.sum() / wh.sum()
    first = pd.Series(wh).groupby(pd.Series(np.array(items)[top[:, 0]])).sum()
    in_top3 = {items[j]: float(wh[(top == j).any(axis=1)].sum()) for j in np.flatnonzero(rec)}
    plots.next_product(first)
    results["next_best_product_millions"] = (first / 1e6).round(2).sort_values(ascending=False).to_dict()
    results["in_top3_millions"] = {k: round(v / 1e6, 2) for k, v in sorted(in_top3.items(), key=lambda x: -x[1])}

    gain = pd.Series(hybrid.model.booster_.feature_importance("gain"), index=hybrid.columns)
    names = {"score_0": "Popularity score", "score_1": "Segment popularity score", "score_2": "Item-item CF score",
             "score_3": "SVD score", "item": "Which product", "basket_size": "Products held",
             **{f"holds_{j}": f"Holds {items[j].split(' (')[0]}" for j in range(len(items))},
             **{c: c.replace("_", " ").capitalize() for c in config.USER_CATEGORICAL + config.USER_NUMERIC}}
    gain = gain.rename(index=names)
    plots.importance(gain)
    results["ranker_importance_share"] = (gain / gain.sum()).sort_values(ascending=False).head(10).round(3).to_dict()

    # Step 8: save for the app
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"hybrid": hybrid, "items": items, "lift": lift, "cond": pd.DataFrame(cf_all.cond, index=items, columns=items),
                 "levels": hybrid.levels}, config.MODEL_DIR / "recommender.joblib")
    config.METRICS_FILE.write_text(json.dumps(results, indent=2, default=float))
    return results


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, default=float))
