"""Financial product recommender for Kenya (FinAccess 2024).

Run: streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src import recommenders as R  # noqa: E402

st.set_page_config(page_title="Kenya financial product recommender", layout="centered")


@st.cache_resource
def load():
    return joblib.load(config.MODEL_DIR / "recommender.joblib")


b = load()
hybrid, items, cond, levels = b["hybrid"], b["items"], b["cond"], b["levels"]
offerable = [i for i in items if i not in config.NOT_RECOMMENDED]

st.title("What financial product should we offer next?")
st.write("A recommender trained on 19,750 adults in the FinAccess 2024 survey. Tell it what a customer "
         "already uses and who they are; it ranks the products they don't have yet.")

tab1, tab2 = st.tabs(["Recommend", "Products that go together"])

with tab1:
    held = st.multiselect("Products the customer already uses", items, default=["Mobile money", "Fuliza", "Chama"])
    c1, c2 = st.columns(2)

    def pick(label, col, default, box):
        opts = [o for o in levels[col] if o != "Unknown"]
        return box.selectbox(label, opts, index=opts.index(default) if default in opts else 0)

    user = pd.DataFrame([{
        "county": pick("County", "county", "Nairobi", c1),
        "urban_rural": pick("Area", "urban_rural", "Urban", c2),
        "age": c1.slider("Age", 18, 90, 30),
        "education": pick("Education", "education", "Secondary", c2),
        "wealth_quintile": pick("Wealth quintile", "wealth_quintile", "Middle", c1),
        "livelihood": pick("Livelihood", "livelihood", "Own Business", c2),
        "financial_literacy": pick("Financial literacy (quiz)", "financial_literacy", "Two correct", c1),
        "phone_ownership": pick("Phone", "phone_ownership", "Own phone", c2),
        "internet_frequency": pick("Internet use", "internet_frequency", "Daily", c1),
        "has_smartphone": int(c2.checkbox("Has a smartphone", True)),
        "has_id": int(c2.checkbox("Has a national ID", True)),
        config.WEIGHT: 1.0,
    }])
    B = np.array([[int(i in held) for i in items]])
    scores = hybrid.score(B, user)
    top = R.recommend(scores, B, k=config.K)[0]

    st.subheader("Top recommendations")
    for rank, j in enumerate(top, 1):
        name = items[j]
        held_offerable = [h for h in held if h in cond.index and h != name]
        reasons = cond.loc[held_offerable, name] if held_offerable else pd.Series(dtype=float)
        if len(reasons):
            src = reasons.idxmax()
            why = f"{reasons.max():.0%} of adults who use {src} also use it."
        else:
            seg = hybrid.base[1].score(B, user)[0, j]
            why = f"{seg:.0%} of adults in the same wealth group and area use it."
        st.markdown(f"**{rank}. {name}**  \n{why}")
    if len(held) == len(items):
        st.info("This customer already uses every product in the catalogue.")

with tab2:
    src = st.selectbox("Adults who use", items, index=items.index("Bank account"))
    t = pd.DataFrame({"Also use": cond.loc[src].drop(src), "Lift vs average adult": b["lift"].loc[src].drop(src)})
    t = t.sort_values("Also use", ascending=False)
    st.dataframe(t.style.format({"Also use": "{:.0%}", "Lift vs average adult": "{:.1f}×"}), use_container_width=True)
    st.caption("Lift above 1 means the products are held together more often than chance.")

st.caption("Survey-weighted. Mobile money is used as an input but never recommended, since 89% of adults "
           "already have it. Data: FinAccess 2024 (CBK, KNBS, FSD Kenya).")
