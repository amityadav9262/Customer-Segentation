from pathlib import Path
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
EXPECTED_COLUMNS = [
    "CustomerID",
    "Age",
    "Gender",
    "AnnualIncome",
    "SpendingScore",
    "TenureMonths",
    "AvgTransactionValue",
    "LoyaltyScore",
    "Region",
]


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def get_data_path() -> Path:
    return get_project_root() / "data" / "customers.csv"


def ensure_data_folder() -> Path:
    data_path = get_data_path()
    data_path.parent.mkdir(parents=True, exist_ok=True)
    return data_path


def generate_sample_customers(num_customers: int = 900, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    ages = rng.integers(18, 71, size=num_customers)
    incomes = rng.normal(65000, 22000, size=num_customers).clip(12000, 150000).round(0)
    spending_scores = rng.normal(55, 20, size=num_customers).clip(5, 100).round(0)
    tenure_months = rng.integers(1, 120, size=num_customers)
    avg_transaction = rng.normal(120, 60, size=num_customers).clip(10, 400).round(2)
    loyalty_scores = rng.normal(62, 18, size=num_customers).clip(5, 100).round(0)
    genders = rng.choice(["Male", "Female", "Non-binary"], size=num_customers, p=[0.48, 0.48, 0.04])
    regions = rng.choice(["North", "South", "East", "West"], size=num_customers)
    customer_ids = np.arange(1000, 1000 + num_customers)

    return pd.DataFrame(
        {
            "CustomerID": customer_ids,
            "Age": ages,
            "Gender": genders,
            "AnnualIncome": incomes.astype(int),
            "SpendingScore": spending_scores.astype(int),
            "TenureMonths": tenure_months,
            "AvgTransactionValue": avg_transaction,
            "LoyaltyScore": loyalty_scores.astype(int),
            "Region": regions,
        }
    )


def load_customer_data() -> pd.DataFrame:
    data_path = ensure_data_folder()
    if data_path.exists():
        try:
            df = pd.read_csv(data_path)
            missing_columns = set(EXPECTED_COLUMNS) - set(df.columns)
            if missing_columns:
                logger.warning("Dataset is missing columns %s, regenerating sample data", missing_columns)
                raise ValueError("Dataset missing required columns")
        except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError) as exc:
            logger.warning("Invalid dataset file at %s: %s", data_path, exc)
            df = generate_sample_customers()
            df.to_csv(data_path, index=False)
            logger.info("Generated sample customer dataset at %s", data_path)
    else:
        df = generate_sample_customers()
        df.to_csv(data_path, index=False)
        logger.info("Generated sample customer dataset at %s", data_path)
    return df
