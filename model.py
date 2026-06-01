import os
import numpy as np
import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score


MODEL_PATH = "model/lead_scorer.joblib"


def generate_training_data(n_samples: int = 5000):
    """
    Generates synthetic but realistic lead scoring training data.
    Replace this with your real CRM data for production use.
    """
    np.random.seed(42)

    company_size       = np.random.randint(1, 500, n_samples)
    industry           = np.random.randint(0, 9, n_samples)
    website_visits     = np.random.randint(0, 1000, n_samples)
    email_opens        = np.random.randint(0, 50, n_samples)
    time_on_site       = np.random.randint(0, 1800, n_samples)
    pages_visited      = np.random.randint(0, 30, n_samples)
    source             = np.random.randint(0, 6, n_samples)
    country_tier       = np.random.randint(1, 4, n_samples)
    previous_demo      = np.random.randint(0, 2, n_samples)
    budget             = np.random.randint(-1, 4, n_samples)
    engagement_score   = (
        email_opens * 2 +
        pages_visited * 1.5 +
        np.minimum(time_on_site, 600) / 60 +
        np.minimum(website_visits, 100) / 10
    )

    X = np.column_stack([
        company_size, industry, website_visits, email_opens,
        time_on_site, pages_visited, source, country_tier,
        previous_demo, budget, engagement_score
    ])

    
    score = (
        (email_opens / 50) * 0.25 +
        (pages_visited / 30) * 0.20 +
        (time_on_site / 1800) * 0.15 +
        (previous_demo) * 0.20 +
        (country_tier / 3) * 0.10 +
        (np.clip(budget, 0, 3) / 3) * 0.10
    )

    noise = np.random.normal(0, 0.05, n_samples)
    y = (score + noise >= 0.4).astype(int)

    return X, y


def train_model():
    """
    Trains the XGBoost lead scoring model and saves it to disk.
    """
    print("[*] Generating training data...")
    X, y = generate_training_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("[*] Training XGBoost model...")
    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n[+] Model Performance:")
    print(classification_report(y_test, y_pred))
    print(f"    ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")

    os.makedirs("model", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\n[+] Model saved to {MODEL_PATH}")

    return model


def load_model():
    """
    Loads the trained model from disk. Trains a new one if not found.
    """
    if os.path.exists(MODEL_PATH):
        print(f"[*] Loading model from {MODEL_PATH}")
        return joblib.load(MODEL_PATH)
    else:
        print("[!] No saved model found. Training new model...")
        return train_model()


def predict(model, features: np.ndarray):
    """
    Returns (conversion_probability, confidence).
    """
    probability = model.predict_proba(features)[0][1]
    confidence = max(probability, 1 - probability)
    return float(probability), float(confidence)


if __name__ == "__main__":
    train_model()
