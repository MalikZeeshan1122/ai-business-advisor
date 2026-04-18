import os
import json
import logging
from typing import Dict, List, Any
from anthropic import Anthropic
from llm.prompts import CREDIT_RISK_ANALYST_PROMPT, build_user_prompt
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

# We deliberately enforce an OUTPUT_SCHEMA to lock Claude's LLM generation 
# into a deterministic, parseable JSON dictionary for the API.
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

def generate_insights(user_data: Dict[str, Any], retrieved_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Connects to the Anthropic API to synthesize applicant data and retrieved historical records via Claude 3.5 Sonnet.
    
    Args:
        user_data (Dict[str, Any]): Validated Pydantic dictionary defining new candidate profile.
        retrieved_docs (List[Dict[str, Any]]): Context blocks retrieved from Supabase Vector inference.

    Returns:
        Dict[str, Any]: A serialized dictionary strictly mapping to ['summary', 'insights', 'actions'].
        
    Raises:
        ValueError: If Anthropic API key is absent from the host environment.
    """
    anthropic_api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not anthropic_api_key:
        logger.error("ANTHROPIC_API_KEY environment variable is missing!")
        raise ValueError("ANTHROPIC_API_KEY must be set in the .env file")
        
    client = Anthropic(api_key=anthropic_api_key)
    user_prompt = build_user_prompt(user_data, retrieved_docs)

    logger.info("Dispatching configured RAG prompt to Anthropic Claude 3.5 Sonnet.")
    try:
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
    except Exception as e:
        logger.error(f"Anthropic API execution failed: {str(e)}")
        raise

    logger.info("Successfully fetched response from LLM endpoints. Parsing JSON Tool Output.")
    for block in response.content:
        if getattr(block, "type", None) == "tool_use" and getattr(block, "name", None) == "generate_credit_risk_analysis":
            return getattr(block, "input", {})
            
    logger.warning("Agent failed to return correctly typed tool blob.")
    return {
        "summary": "Error generating structured output.",
        "insights": [],
        "actions": []
    }
