from pydantic import BaseModel, Field
from typing import List

class CreditRiskContextInput(BaseModel):
    age: int = Field(..., description="Age of the applicant")
    income: float = Field(..., description="Annual income in USD")
    home: str = Field(..., description="Home ownership status (e.g., RENT, OWN, MORTGAGE)")
    emp_length: float = Field(..., description="Employment length in years")
    intent: str = Field(..., description="Loan intent (e.g., PERSONAL, EDUCATION, MEDICAL, VENTURE, HOMEIMPROVEMENT, DEBTCONSOLIDATION)")
    amount: float = Field(..., description="Requested loan amount in USD")

class CreditInsightOutput(BaseModel):
    summary: str
    insights: List[str]
    actions: List[str]
    
class AnalyzeResponse(BaseModel):
    data: CreditInsightOutput
    retrieved_cases: int = Field(..., description="Number of historical cases retrieved")
