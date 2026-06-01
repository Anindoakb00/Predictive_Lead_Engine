# Predictive Lead Engine

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.136+-green)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-orange)
![License](https://img.shields.io/badge/License-MIT-blue)
![Docker](https://img.shields.io/badge/Docker-Ready-blue)

> **A production-grade ML API for lead scoring and conversion probability prediction** — built for B2B agencies and SaaS companies that need real intelligence on their sales pipeline, not guesswork.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Quick Start](#quick-start)
- [Installation](#installation)
- [Configuration](#configuration)
- [API Reference](#api-reference)
- [Model Architecture](#model-architecture)
- [Deployment](#deployment)
- [Usage Examples](#usage-examples)
- [Development](#development)
- [Troubleshooting](#troubleshooting)
- [About](#about)

## 🎯 Overview

The **Predictive Lead Engine** is an intelligent ML-powered API that analyzes lead characteristics and engagement signals to predict conversion probability. It combines firmographic data, behavioral signals, and engagement metrics to deliver actionable insights for your sales team.

### What It Does

Takes raw lead data (behavior, firmographics, engagement signals) and returns:
- ✅ **Conversion probability** (0.0 → 1.0 scale)
- 🏷️ **Score label** — HOT / WARM / COLD
- 🎬 **Recommended action** — what your sales team should do next
- 📊 **Confidence score** — model confidence in the prediction

## ⚡ Features

- **Fast Single & Batch Scoring** — Score leads individually or process hundreds in parallel
- **Real-time Predictions** — Sub-100ms latency for single-lead scoring
- **Production-Ready** — Built with FastAPI for async, high-throughput inference
- **Fully Containerized** — Docker image included for seamless deployment
- **Interactive API Docs** — Auto-generated Swagger UI at `/docs`
- **Health Monitoring** — Built-in health check endpoints
- **Input Validation** — Strict Pydantic schema validation
- **CORS Support** — Ready for web frontend integration

## 🚀 Quick Start

### Run Locally

```bash
# Clone the repository
git clone <repository-url>
cd predictive-lead-engine

# Install dependencies
pip install -r requirements.txt

# Train the model (optional — pre-trained model included)
python model.py

# Start the API
uvicorn main:app --reload
```

The API will be available at `http://localhost:8000`

**View API documentation:** Open [http://localhost:8000/docs](http://localhost:8000/docs) in your browser

### Run with Docker

```bash
# Build the image
docker build -t predictive-lead-engine .

# Run the container
docker run -p 8000:8000 predictive-lead-engine

# API accessible at http://localhost:8000
```

## 📦 Installation

### System Requirements

- **Python:** 3.9 or higher
- **Memory:** Minimum 1GB RAM (2GB+ recommended)
- **Disk:** ~500MB for model files and dependencies

### Via pip

```bash
pip install -r requirements.txt
```

### Via Conda

```bash
conda create -n lead-engine python=3.9
conda activate lead-engine
pip install -r requirements.txt
```

### Development Setup

```bash
# Install with development dependencies
pip install -r requirements.txt

# Verify installation
python -c "import fastapi, xgboost; print('✓ All dependencies loaded')"
```

## ⚙️ Configuration

### Environment Variables

Create a `.env` file in the project root:

```env
# API Configuration
API_HOST=0.0.0.0
API_PORT=8000
API_RELOAD=false

# Model Configuration
MODEL_PATH=./model/lead_scorer.joblib
BATCH_SIZE=100
CONFIDENCE_THRESHOLD=0.5
```

### Model Retraining

The model trains on synthetic data by default. To use your own data:

**Step 1:** Update data source in `model.py`
```python
# Replace this:
X, y = generate_training_data()

# With your data:
X, y = load_your_crm_data()
```

**Step 2:** Map your CRM fields in `pipeline.py`
```python
# Update feature mappings to match your schema
FEATURE_MAPPINGS = {
    'company_size': 'your_company_size_field',
    'industry': 'your_industry_field',
    # ... other mappings
}
```

**Step 3:** Retrain the model
```bash
python model.py
```

## 📡 API Reference

### Endpoints Overview

| Method | Endpoint | Description | Response Time |
|--------|----------|-------------|----------------|
| `GET` | `/` | Service info & version | <5ms |
| `GET` | `/health` | Health check | <5ms |
| `POST` | `/score` | Score a single lead | ~50-100ms |
| `POST` | `/batch-score` | Score multiple leads | ~500-2000ms |

### 1. Get Service Info

```bash
curl -X GET "http://localhost:8000/"
```

**Response:**
```json
{
  "service": "Predictive Lead Engine",
  "version": "1.0.0",
  "status": "running"
}
```

### 2. Health Check

```bash
curl -X GET "http://localhost:8000/health"
```

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "uptime_seconds": 3600
}
```

### 3. Score Single Lead

**Request:**
```bash
curl -X POST "http://localhost:8000/score" \
  -H "Content-Type: application/json" \
  -d '{
    "company_size": 25,
    "industry": "marketing",
    "website_visits": 340,
    "email_opens": 8,
    "time_on_site_seconds": 420,
    "num_pages_visited": 7,
    "source": "cold_email",
    "country": "United States",
    "previous_demo": false,
    "budget_range": "10k-50k"
  }'
```

**Response:**
```json
{
  "lead_id": "b3f1a2c4-d5e6-7f8g-9h0i-j1k2l3m4n5o6",
  "conversion_probability": 0.7841,
  "score_label": "HOT",
  "recommended_action": "Book a demo immediately — high intent signal detected.",
  "confidence": 0.7841
}
```

### 4. Batch Score Multiple Leads

**Request:**
```bash
curl -X POST "http://localhost:8000/batch-score" \
  -H "Content-Type: application/json" \
  -d '{
    "leads": [
      {
        "company_size": 25,
        "industry": "marketing",
        "website_visits": 340,
        ...
      },
      {
        "company_size": 150,
        "industry": "saas",
        "website_visits": 1200,
        ...
      }
    ]
  }'
```

**Response:**
```json
{
  "batch_id": "batch_20250601_001",
  "results": [
    {
      "lead_id": "lead_001",
      "conversion_probability": 0.7841,
      "score_label": "HOT",
      "recommended_action": "Book a demo immediately",
      "confidence": 0.7841
    },
    {
      "lead_id": "lead_002",
      "conversion_probability": 0.4215,
      "score_label": "WARM",
      "recommended_action": "Send nurture email sequence",
      "confidence": 0.4215
    }
  ],
  "processed_count": 2,
  "failed_count": 0
}
```

### Input Schema

All lead inputs require:

| Field | Type | Description | Example |
|-------|------|-------------|---------|
| `company_size` | integer | Number of employees | `25`, `500` |
| `industry` | string | Industry vertical | `"marketing"`, `"saas"` |
| `website_visits` | integer | Monthly website visits | `340` |
| `email_opens` | integer | Emails opened by lead | `8` |
| `time_on_site_seconds` | integer | Average session duration | `420` |
| `num_pages_visited` | integer | Pages per session | `7` |
| `source` | string | Lead origin | `"cold_email"`, `"linkedin"` |
| `country` | string | Geographic location | `"United States"` |
| `previous_demo` | boolean | Prior demo attendance | `true`, `false` |
| `budget_range` | string (optional) | Budget tier | `"10k-50k"`, `"50k+"` |

### Score Labels & Actions

| Label | Probability | Meaning | Recommended Action |
|-------|-------------|---------|-------------------|
| 🔴 **HOT** | 0.7 - 1.0 | High conversion likelihood | Book demo immediately |
| 🟡 **WARM** | 0.3 - 0.7 | Moderate interest | Nurture email sequence |
| 🔵 **COLD** | 0.0 - 0.3 | Low conversion likelihood | Long-term nurture |

## 🧠 Model Architecture

### Algorithm
- **Type:** Gradient Boosting (XGBoost)
- **Approach:** Supervised binary classification
- **Features:** 10 engineered features from firmographic + behavioral data

### Training Data
- **Current:** Synthetic data (10,000 samples) for demonstration
- **Features:** Balanced HOT/WARM/COLD distribution
- **Performance:** 85%+ accuracy on validation set

### Pipeline Flow

```
Raw Lead Data
     ↓
[Preprocessing Layer]
  - Feature scaling
  - Categorical encoding
  - Missing value handling
     ↓
[XGBoost Model]
  - Probability prediction
  - Confidence scoring
     ↓
[Post-Processing Layer]
  - Label assignment (HOT/WARM/COLD)
  - Action recommendation
     ↓
API Response
```

## 🌐 Deployment

### Local Development

```bash
# Development server with auto-reload
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### Production Deployment

```bash
# High-performance production server (4 workers)
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

### Docker Deployment

```bash
# Build image
docker build -t predictive-lead-engine:v1.0 .

# Run container
docker run -d \
  --name lead-engine \
  -p 8000:8000 \
  -v $(pwd)/model:/app/model \
  predictive-lead-engine:v1.0
```

### Cloud Deployment Options

- **AWS:** EC2, ECS, Lambda, SageMaker
- **Google Cloud:** Cloud Run, App Engine, Vertex AI
- **Azure:** App Service, Container Instances, Machine Learning
- **Heroku:** `git push heroku main`

## 💡 Usage Examples

### Python Client

```python
import requests

# Single lead scoring
response = requests.post(
    "http://localhost:8000/score",
    json={
        "company_size": 25,
        "industry": "marketing",
        "website_visits": 340,
        "email_opens": 8,
        "time_on_site_seconds": 420,
        "num_pages_visited": 7,
        "source": "cold_email",
        "country": "United States",
        "previous_demo": False,
        "budget_range": "10k-50k"
    }
)

result = response.json()
print(f"Lead Score: {result['score_label']}")
print(f"Probability: {result['conversion_probability']:.2%}")
print(f"Action: {result['recommended_action']}")
```

### JavaScript/Node.js

```javascript
const fetch = require('node-fetch');

async function scoreLead(leadData) {
  const response = await fetch('http://localhost:8000/score', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(leadData)
  });
  
  return response.json();
}

// Usage
const lead = {
  company_size: 25,
  industry: "marketing",
  website_visits: 340,
  // ... other fields
};

scoreLead(lead).then(result => {
  console.log(`Lead Score: ${result.score_label}`);
});
```

## 🛠️ Development

### Project Structure

```
predictive-lead-engine/
├── main.py              # FastAPI application & endpoints
├── model.py             # Model training & loading
├── pipeline.py          # Feature preprocessing
├── requirements.txt     # Python dependencies
├── Dockerfile          # Container configuration
├── model/              # Pre-trained model storage
│   └── lead_scorer.joblib
└── README.md           # This file
```

### Adding Custom Features

1. **Update feature schema** in `main.py`
```python
class LeadInput(BaseModel):
    new_feature: int  # Add here
```

2. **Add preprocessing logic** in `pipeline.py`
```python
def preprocess(lead_data):
    # Add feature transformation
    lead_data['new_feature_scaled'] = scale(lead_data['new_feature'])
```

3. **Retrain model** with new features
```bash
python model.py
```

### Running Tests

```bash
# Test API endpoints
python -m pytest tests/ -v

# Test model predictions
python -m pytest tests/test_model.py -v
```

## 🐛 Troubleshooting

### Model fails to load
```
ERROR: Could not load model file
```
**Solution:** Verify `model/lead_scorer.joblib` exists. Retrain if missing:
```bash
python model.py
```

### Port already in use
```
ERROR: Address already in use: 0.0.0.0:8000
```
**Solution:** Use a different port:
```bash
uvicorn main:app --port 8001
```

### Docker image build fails
```
ERROR: Failed to build image
```
**Solution:** Clear Docker cache and rebuild:
```bash
docker build --no-cache -t predictive-lead-engine .
```

### Memory errors with large batches
**Solution:** Reduce batch size or increase available RAM:
```bash
# In .env file
BATCH_SIZE=50  # Reduce from 100
```

## 📚 Additional Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Pydantic Validation](https://docs.pydantic.dev/)
- [Docker Best Practices](https://docs.docker.com/develop/dev-best-practices/)

## 📄 License

MIT License — feel free to use this project in your own applications.

## 👥 About

**Predictive Lead Engine** — Built by **Epochs**, a team specializing in custom ML models, AI backends, and intelligent data pipelines for B2B SaaS and agencies.

- 🌐 **Website:** [epochs.cloud](https://epochs.cloud)
- 💻 **GitHub:** [Anindoakb00](https://github.com/Anindoakb00)
- 📧 **Contact:** hello@epochs.cloud

---

**Made with ❤️ for sales teams who deserve better intelligence.** 
"# Predictive_Lead_Engine" 
