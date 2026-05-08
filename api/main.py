from fastapi import FastAPI
import sys
import os
from pydantic import BaseModel
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.scorer import load_esg_reports, compute_tfidf_scores, compute_sentence_scores, compute_final_score

app = FastAPI(title="EcoScore API")

class ESGRequest(BaseModel):
    company: str

@app.get("/")
def root():
    return {"message": "EcoScore API"}

@app.post("/score")
def score(request: ESGRequest):
    reports = load_esg_reports()
    reports = compute_tfidf_scores(reports)
    reports = compute_sentence_scores(reports)
    reports = compute_final_score(reports)
    filtered = reports[reports['company'] == request.company]
    if filtered.empty:
        return {"error": "Company not found"}
    row = filtered.iloc[0]
    return {
        "company": row['company'],
        "final_esg_score": float(row['final_esg_score']),
        "tfidf_score": float(row['tfidf_score']),
        "st_score": float(row['st_score'])
    }
