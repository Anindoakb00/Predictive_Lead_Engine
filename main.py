from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uvicorn

from pipeline import preprocess
from model import load_model, predict

app = FastAPI(
    title="Predictive Lead Engine",
    description="Custom ML API for lead scoring and conversion probability prediction.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


model = load_model()


class LeadInput(BaseModel):
    company_size: int                  
    industry: str                      
    website_visits: int               
    email_opens: int                   
    time_on_site_seconds: int          
    num_pages_visited: int             
    source: str                       
    country: str                       
    previous_demo: bool                
    budget_range: Optional[str] = None 


class LeadScore(BaseModel):
    lead_id: str
    conversion_probability: float
    score_label: str                   
    recommended_action: str
    confidence: float


@app.get("/")
def root():
    return {
        "service": "Predictive Lead Engine",
        "version": "1.0.0",
        "author": "Epochs — epochs.cloud",
        "endpoints": ["/score", "/batch-score", "/health"]
    }


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None}


@app.post("/score", response_model=LeadScore)
def score_lead(lead: LeadInput):
    """
    Score a single lead and return conversion probability.
    """
    try:
        features = preprocess(lead.dict())
        probability, confidence = predict(model, features)

        if probability >= 0.7:
            label = "HOT"
            action = "Book a demo immediately — high intent signal detected."
        elif probability >= 0.4:
            label = "WARM"
            action = "Send personalized follow-up within 24 hours."
        else:
            label = "COLD"
            action = "Add to nurture sequence. Re-engage in 14 days."

        import uuid
        return LeadScore(
            lead_id=str(uuid.uuid4()),
            conversion_probability=round(probability, 4),
            score_label=label,
            recommended_action=action,
            confidence=round(confidence, 4)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/batch-score")
def batch_score(leads: list[LeadInput]):
    """
    Score multiple leads at once. Returns ranked list by conversion probability.
    """
    results = []
    for lead in leads:
        try:
            features = preprocess(lead.dict())
            probability, confidence = predict(model, features)

            if probability >= 0.7:
                label = "HOT"
                action = "Book a demo immediately."
            elif probability >= 0.4:
                label = "WARM"
                action = "Send personalized follow-up within 24 hours."
            else:
                label = "COLD"
                action = "Add to nurture sequence."

            import uuid
            results.append({
                "lead_id": str(uuid.uuid4()),
                "conversion_probability": round(probability, 4),
                "score_label": label,
                "recommended_action": action,
                "confidence": round(confidence, 4),
                "input": lead.dict()
            })
        except Exception as e:
            results.append({"error": str(e), "input": lead.dict()})

    
    results.sort(key=lambda x: x.get("conversion_probability", 0), reverse=True)
    return {"total": len(results), "ranked_leads": results}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
