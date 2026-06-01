import numpy as np
from typing import Dict, Any


INDUSTRY_MAP = {
    "marketing": 0,
    "saas": 1,
    "ecommerce": 2,
    "finance": 3,
    "healthcare": 4,
    "education": 5,
    "real_estate": 6,
    "logistics": 7,
    "other": 8
}

SOURCE_MAP = {
    "cold_email": 0,
    "linkedin": 1,
    "referral": 2,
    "organic": 3,
    "paid_ads": 4,
    "other": 5
}

BUDGET_MAP = {
    "under_5k": 0,
    "5k-10k": 1,
    "10k-50k": 2,
    "50k+": 3,
    None: -1
}

COUNTRY_TIER = {
    "United States": 3,
    "United Kingdom": 3,
    "Canada": 2,
    "Australia": 2,
    "Germany": 2,
    "France": 2,
    "Singapore": 2,
    "India": 1,
    "Brazil": 1,
}


def preprocess(lead: Dict[str, Any]) -> np.ndarray:
    """
    Converts raw lead dict into a feature vector for the ML model.
    """
    industry_encoded = INDUSTRY_MAP.get(
        lead.get("industry", "other").lower(), 8
    )

    source_encoded = SOURCE_MAP.get(
        lead.get("source", "other").lower(), 5
    )

    budget_encoded = BUDGET_MAP.get(
        lead.get("budget_range"), -1
    )

    country_tier = COUNTRY_TIER.get(
        lead.get("country", ""), 1
    )

    # Engagement score — normalized composite signal
    engagement_score = (
        (lead.get("email_opens", 0) * 2) +
        (lead.get("num_pages_visited", 0) * 1.5) +
        (min(lead.get("time_on_site_seconds", 0), 600) / 60) +
        (min(lead.get("website_visits", 0), 100) / 10)
    )

    features = np.array([
        min(lead.get("company_size", 1), 500),   # cap at 500
        industry_encoded,
        min(lead.get("website_visits", 0), 1000),
        min(lead.get("email_opens", 0), 50),
        min(lead.get("time_on_site_seconds", 0), 1800),
        min(lead.get("num_pages_visited", 0), 30),
        source_encoded,
        country_tier,
        int(lead.get("previous_demo", False)),
        budget_encoded,
        round(engagement_score, 2)
    ], dtype=float)

    return features.reshape(1, -1)
