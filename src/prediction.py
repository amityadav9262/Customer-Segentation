import logging

import pandas as pd

from .modeling import FEATURE_COLUMNS, create_segment_map

logger = logging.getLogger(__name__)


def format_customer_input(
    age: int,
    annual_income: int,
    spending_score: int,
    tenure_months: int,
    avg_transaction_value: float,
    loyalty_score: int,
) -> pd.DataFrame:
    if not 18 <= age <= 100:
        raise ValueError("Age must be between 18 and 100.")
    if not 0 <= spending_score <= 100:
        raise ValueError("Spending Score must be between 0 and 100.")
    if not 0 <= loyalty_score <= 100:
        raise ValueError("Loyalty Score must be between 0 and 100.")
    if annual_income <= 0:
        raise ValueError("Annual income must be greater than zero.")
    if tenure_months <= 0:
        raise ValueError("Tenure months must be greater than zero.")
    if avg_transaction_value <= 0:
        raise ValueError("Avg. Transaction Value must be greater than zero.")

    input_data = pd.DataFrame(
        [
            {
                "Age": age,
                "AnnualIncome": annual_income,
                "SpendingScore": spending_score,
                "TenureMonths": tenure_months,
                "AvgTransactionValue": avg_transaction_value,
                "LoyaltyScore": loyalty_score,
            }
        ]
    )
    logger.debug("Formatted customer input: %s", input_data.to_dict(orient="records"))
    return input_data[FEATURE_COLUMNS]


def predict_segment(input_data: pd.DataFrame, model, scaler) -> str:
    scaled = scaler.transform(input_data)
    cluster = int(model.predict(scaled)[0])
    segment_map = create_segment_map(model)
    return segment_map.get(cluster, "Unknown Segment")
