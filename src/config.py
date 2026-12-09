"""Project settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RAW_FILE = RAW_DIR / "2024_Finaccess_Publicdata.dta"
PROCESSED_FILE = ROOT / "data" / "processed" / "adults.parquet"
FIG_DIR = ROOT / "reports" / "figures"
MODEL_DIR = ROOT / "models"
METRICS_FILE = ROOT / "reports" / "metrics.json"

# Official FinAccess 2024 public microdata (CBK, KNBS, FSD Kenya), Stata format.
RAW_SHA256 = "fe2d1839b2433f79541942f541c4b83822f525b38d98e50c8b40906974f70a4c"

# The product catalogue: survey usage flag -> product name. Each is a separate product a
# provider could offer. Tiny ones (Postbank, microfinance, crypto: under 1% of adults) are left out.
PRODUCTS = {
    "mobile_money_access": "Mobile money",
    "bank_usage2": "Bank account",
    "Mobile_bank_usage": "Mobile bank (M-Shwari, KCB M-Pesa)",
    "Sacco_usage": "SACCO",
    "chama_usage": "Chama",
    "Fuliza_loan": "Fuliza",
    "hustler_fund_loan": "Hustler Fund",
    "digital_app_loan": "Digital app loan",
    "Insurance_excluding_NHIF_fnl": "Private insurance",
    "NHIF": "NHIF / SHA",
    "NSSF": "NSSF",
    "Pension_excluding_NSSF": "Private pension",
    "Investment_usage": "Investments",
}

# Almost everyone (89%) already has mobile money, and it is the rail the other products run on,
# so it is used as an input but never recommended or hidden in evaluation.
NOT_RECOMMENDED = ["Mobile money"]

# Who the person is (used by the hybrid model and for cold start). Sex is kept out of the model
# and only used to audit recommendations.
USER_COLUMNS = {
    "A07": "cluster", "indWeight": "weight", "filt": "adult",
    "county": "county", "A08": "urban_rural", "Sex": "sex", "A18": "age",
    "Education": "education", "Quintiles": "wealth_quintile", "livelihoodcat": "livelihood",
    "fl_score": "financial_literacy", "S1": "phone_ownership", "S2__2": "has_smartphone",
    "S3": "internet_frequency", "ID_card": "has_id",
}
USER_CATEGORICAL = ["county", "urban_rural", "education", "wealth_quintile", "livelihood",
                    "financial_literacy", "phone_ownership", "internet_frequency"]
USER_NUMERIC = ["age", "has_smartphone", "has_id"]

WEIGHT, CLUSTER = "weight", "cluster"
TRAIN_FRACTION, VALID_FRACTION = 0.70, 0.15
K = 3                 # recommendations shown to a customer
SVD_COMPONENTS = 4
MASKS_PER_USER = 2    # training examples per user for the ranker (each hides one held product)
RANDOM_STATE = 42
