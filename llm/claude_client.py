import os
import json
from anthropic import Anthropic
from llm.prompts import CREDIT_RISK_ANALYST_PROMPT, build_user_prompt
from dotenv import load_dotenv

load_dotenv()

# We specify tools to enforce a structured JSON response from Claude
OUTPUT_SCHEMA = {
    "name": "generate_credit_risk_analysis",
    "description": "Generate structured credit risk analysis with summary, insights, and actions.",
    "input_schema": {
        "type": "object",
        "properties": {
            "summary": {
                "type": "string",
                "description": "A brief summary of the applicant's risk profile."
            },
            "insights": {
                "type": "array",
                "items": {"type": "string"},
                "description": "2-3 key insights based on historically retrieved similar cases."
            },
            "actions": {
                "type": "array",
                "items": {"type": "string"},
                "description": "2-3 actionable recommendations regarding loan approval or modification."
            }
        },
        "required": ["summary", "insights", "actions"]
    }
}

def generate_insights(user_data: dict, retrieved_docs: list[dict]) -> dict:
    """
    Call Claude 3.5 Sonnet to generate insights.
    Uses Tool Use (structured outputs) to guarantee the return format.
    """
    anthropic_api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not anthropic_api_key:
        raise ValueError("ANTHROPIC_API_KEY must be set in the .env file")
        
    client = Anthropic(api_key=anthropic_api_key)
    user_prompt = build_user_prompt(user_data, retrieved_docs)

    response = client.messages.create(
        model="claude-3-5-sonnet-20240620", 
        max_tokens=1024,
        system=CREDIT_RISK_ANALYST_PROMPT,
        tools=[OUTPUT_SCHEMA],
        tool_choice={"type": "tool", "name": "generate_credit_risk_analysis"},
        messages=[
            {"role": "user", "content": user_prompt}
        ]
    )

    for block in response.content:
        if block.type == "tool_use" and block.name == "generate_credit_risk_analysis":
            return block.input
            
    return {
        "summary": "Error generating structured output.",
        "insights": [],
        "actions": []
    }
