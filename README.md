# What financial product should we offer next?

A recommender system for cross-selling financial products in Kenya, built on the **FinAccess 2024 household survey** (19,750 adults, representing 28.1 million). Given what a customer already uses and who they are, it ranks the 12 products they don't have yet: bank account, mobile bank, SACCO, chama, Fuliza, Hustler Fund, digital app loan, private insurance, NHIF/SHA, NSSF, private pension and investments.

**Result:** on survey clusters it never saw, the hybrid learning-to-rank model finds a customer's hidden product in its **top 3 for 81%** of adults and **ranks it first for 48%**. The best simple recommender manages 73% and 36%.

![Model comparison](reports/figures/03_model_comparison.png)

---

## The end-to-end process

| Step | What was done | Where |
|---|---|---|
| 1. Business understanding | Cross-selling framed as ranking: for each customer, order the products they don't hold. Mobile money (89% of adults) is an input, never a recommendation. | `src/config.py` |
| 2. Data acquisition | Official FinAccess 2024 public file, verified by SHA-256. A 0/1 adult × product matrix (implicit feedback) plus a user profile. | `src/data.py` |
| 3. Exploratory analysis | Survey-weighted adoption and a co-holding lift matrix. | figures 01–02 |
| 4. Models | Popularity → segment popularity → item-item collaborative filtering → matrix factorisation (SVD) → hybrid LightGBM LambdaRank. | `src/recommenders.py` |
| 5. Training | Whole survey clusters split 70/15/15. The ranker learns from training adults with one product hidden at a time; the number of SVD factors and the ranker's trees are chosen on validation. | `src/pipeline.py` |
| 6. Evaluation | Leave-one-out: hide one product per test adult and measure hit rate@1, hit rate@3, NDCG@3 and MRR. Ties count against the model. Accuracy is checked by basket size, sex, area and wealth. | `src/evaluate.py`, figures 03–04, 07 |
| 7. Recommendations | Next best product for every adult in held-out clusters, scaled to the national population. | figures 05–06 |
| 8. Deployment | Streamlit app: pick a customer's products and profile, get the top 3 with a reason for each. | `app/` |

Full walkthrough with outputs: **[notebooks/kenya_product_recommender.ipynb](notebooks/kenya_product_recommender.ipynb)**

---

## What the data shows

Mobile money reaches 89% of adults, followed by mobile banking (33%), the Hustler Fund (29%), chamas (28%) and bank accounts (28%). Private insurance (6%), investments (3%), digital app loans (2%) and private pensions (2%) are rare. 29% of adults use nothing besides mobile money.

![Co-holding lift](reports/figures/02_co_holding_lift.png)

Products cluster. People with private insurance are about 10 times as likely as the average adult to have a private pension, and pension holders are 7 times as likely to invest. Fuliza, Hustler Fund and digital app loans form a separate credit cluster. No pair of products is held together less often than chance.

## Model results (test clusters, 1,982 adults)

| Model | Hit rate@1 | Hit rate@3 | NDCG@3 | MRR |
|---|---|---|---|---|
| Popularity | 0.24 | 0.70 | 0.50 | 0.49 |
| Segment popularity | 0.36 | 0.73 | 0.57 | 0.58 |
| Item-item CF | 0.29 | 0.72 | 0.53 | 0.52 |
| Matrix factorisation (SVD, 2 factors) | 0.29 | 0.73 | 0.55 | 0.53 |
| **Hybrid ranker (LightGBM LambdaRank)** | **0.48** | **0.81** | **0.67** | **0.66** |

- **Cold start is where the hybrid helps most.** For adults who hold nothing besides mobile money, hit rate@3 is 81% against 69% for the other models. It can use who the customer is, not just what they hold.
- **What it relies on:** the item-item CF score (34% of split gain), county (15%), segment popularity (12%), the product itself (10%) and the SVD score (8%).
- **By group:** hit rate@3 is 84% for women and 78% for men; 81% in both urban and rural areas; 79–83% across wealth groups. Sex is not a model input.

## What to offer next, across Kenya

| #1 recommendation | Adults (millions) |
|---|---|
| Chama (group savings) | 8.9 |
| Mobile bank (M-Shwari, KCB M-Pesa) | 5.9 |
| Hustler Fund | 5.0 |
| Bank account | 3.5 |
| Fuliza | 1.7 |
| NHIF / SHA | 1.5 |
| SACCO | 1.1 |

Insurance, pension and investments are top picks only for a small, already-banked group. To grow them, a provider has to first bring customers into banking or SACCOs.

## Limits

- FinAccess is one cross-section, so "next" means "most likely missing", not a time-ordered purchase.
- Leave-one-out on survey data is an offline test. The real test is an A/B test of offers measuring uptake.
- Usage flags record whether someone uses a product, not how much.

## Run it

```bash
pip install -r requirements.txt
# put 2024_Finaccess_Publicdata.dta in data/raw/ (see below)
python -m src.pipeline        # figures, model, reports/metrics.json
pytest -q
streamlit run app/streamlit_app.py
```

The app uses only `models/recommender.joblib`, so it deploys on Streamlit Community Cloud without the survey file: set the main file to `app/streamlit_app.py` and Python to 3.12.

## Getting the data

Download the **FinAccess 2024 household survey public dataset (Stata)** from the KNBS FinAccess portal: finaccess.knbs.or.ke → Reports and datasets. Save it as `data/raw/2024_Finaccess_Publicdata.dta`. The pipeline checks its SHA-256 against the official file.

## Project layout

```
src/        config, data, recommenders, evaluation, plots, pipeline
app/        Streamlit app
notebooks/  executed 8-step notebook
models/     saved recommender
reports/    metrics.json and figures
tests/      pytest
```
