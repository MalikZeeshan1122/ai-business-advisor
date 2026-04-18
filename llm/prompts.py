import logging
from typing import Dict, List, Any

logger = logging.getLogger(__name__)

CREDIT_RISK_ANALYST_PROMPT = """You are an expert Credit Risk Analyst AI.
Your goal is to evaluate new loan applicant profiles and provide concise, data-driven, and actionable risk assessments.

You will be provided with:
1. The new applicant's profile (Age, Income, Home Ownership, Loan Intent, Loan Amount).
2. Retrieved historical case studies of mathematically similar applicants from our database, including whether they defaulted or not.

You must analyze the new applicant's situation against the retrieved historical context and provide:
1. A brief summary of their risk profile.
2. 2-3 key insights drawn from comparing their stats against the historical cases (e.g., "Similar applicants who rented and asked for >50% of their income defaulted 80% of the time").
3. 2-3 actionable recommendations regarding loan approval, terms adjustment, or rejection.

Always maintain a professional, analytical, and objective tone.
"""

def build_user_prompt(user_data: Dict[str, Any], retrieved_docs: List[Dict[str, Any]]) -> str:
    """
    Constructs the dynamic contextual prompt connecting the applicant's input parameters with 
    the historically retrieved RAG context cases from the Vector Database.
    
    Args:
        user_data (Dict[str, Any]): The deserialized JSON payload from the API representing the applicant.
        retrieved_docs (List[Dict[str, Any]]): The retrieved baseline risk cases from Supabase.

    Returns:
        str: A fully formatted NLP prompt string to inject as the user message for Claude.
    """
    logger.info("Building dynamic prompt injecting user context and RAG documents.")
    
    # Format the user data
    context_str = f"New Applicant Profile:\n"
    context_str += f"- Age: {user_data.get('age')}\n"
    context_str += f"- Income: ${user_data.get('income')}\n"
    context_str += f"- Home Ownership: {user_data.get('home')}\n"
    context_str += f"- Employment Length: {user_data.get('emp_length')} years\n"
    context_str += f"- Loan Intent: {user_data.get('intent')}\n"
    context_str += f"- Requested Amount: ${user_data.get('amount')}\n"

    # Format the retrieved documents
    docs_str = "\nRetrieved Historical Applicant Cases:\n"
    if not retrieved_docs:
        logger.warning("Building prompt with zero retrieved context documents!")
        docs_str += "No similar historical cases found. Rely entirely on general credit risk principles.\n"
    else:
        for idx, doc in enumerate(retrieved_docs, 1):
            content = doc.get("content", "Error loading document bounds.")
            docs_str += f"--- Case {idx} ---\n{content}\n\n"
            
    # Combine everything
    prompt = f"""{context_str}
{docs_str}
Based on the above context, provide your Credit Risk analysis. Remember to evaluate the applicant's risk level by comparing them with the similar cases provided, and propose 2-3 actionable outcomes (e.g., approve, reject, modify terms)."""
    
    logger.info("Prompt generation successful.")
    return prompt
