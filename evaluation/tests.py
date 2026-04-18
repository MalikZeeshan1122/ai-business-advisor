from fastapi.testclient import TestClient
import pytest
from api.main import app
from unittest.mock import patch

client = TestClient(app)

def test_analyze_credit_risk_endpoint():
    """
    Basic structure test for the API endpoint.
    """
    payload = {
        "age": 22,
        "income": 59000,
        "home": "RENT",
        "emp_length": 3.0,
        "intent": "EDUCATION",
        "amount": 35000
    }

    mock_docs = [{"content": "Test case study applicant", "metadata": {"default": "Y"}}]
    mock_insights = {
        "summary": "This is a high risk applicant.",
        "insights": ["Based on historical data, high amount relative to income results in default.", "Renting adds risk."],
        "actions": ["Reject the full amount.", "Offer a 50% reduced amount at higher rate."]
    }

    with patch('api.main.retrieve_context', return_value=mock_docs) as mock_retriever:
        with patch('api.main.generate_insights', return_value=mock_insights) as mock_llm:
            
            response = client.post("/analyze-credit-risk", json=payload)
            
            assert response.status_code == 200
            data = response.json()
            assert "data" in data
            assert data["data"]["summary"] == "This is a high risk applicant."
            assert len(data["data"]["insights"]) == 2
            assert data["retrieved_cases"] == 1
            
            mock_retriever.assert_called_once()
            mock_llm.assert_called_once()
