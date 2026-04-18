from fastapi import FastAPI, HTTPException
from api.schemas import CreditRiskContextInput, AnalyzeResponse, CreditInsightOutput
from rag.retriever import retrieve_context
from llm.claude_client import generate_insights

app = FastAPI(
    title="AI Credit Risk Advisor API",
    description="RAG System to evaluate loan applicant risk profiles against historical case studies.",
    version="1.0.0"
)

@app.post("/analyze-credit-risk", response_model=AnalyzeResponse)
async def analyze_credit_risk(payload: CreditRiskContextInput):
    """
    Endpoint to analyze a new applicant's profile and return risk insights.
    """
    try:
        user_data = payload.model_dump()
        
        # 1. Prepare metadata filters
        filters = {
            "home": user_data["home"],
            "intent": user_data["intent"]
        }
        
        # We need a text representation of the applicant to do similarity search
        query_text = (
            f"Applicant Profile: {user_data['age']} years old, annual income of ${user_data['income']}. "
            f"They have an employment length of {user_data['emp_length']} years. "
            f"They {user_data['home']} their home. "
            f"They requested a loan amount of ${user_data['amount']} for {user_data['intent']} purposes."
        )

        # 2. Retrieve relevant historical case studies
        retrieved_docs = retrieve_context(
            query=query_text,
            filters=filters,
            top_k=5, 
            use_reranker=False
        )
        
        # 3. Connect Applicant Context + RAG Docs to LLM
        insights_raw = generate_insights(user_data, retrieved_docs)
        
        # 4. Format and Return Response
        return AnalyzeResponse(
            data=CreditInsightOutput(**insights_raw),
            retrieved_cases=len(retrieved_docs)
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
