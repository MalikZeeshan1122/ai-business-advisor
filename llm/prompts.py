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

def build_user_prompt(user_data: dict, retrieved_docs: list[dict]) -> str:
    """
    Constructs the prompt connecting the applicant's context with retrieved RAG context.
    """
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
        docs_str += "No similar historical cases found.\n"
    else:
        for idx, doc in enumerate(retrieved_docs, 1):
            content = doc.get("content", "")
            docs_str += f"--- Case {idx} ---\n{content}\n\n"
            
    # Combine everything
    prompt = f"""{context_str}
{docs_str}
Based on the above context, provide your Credit Risk analysis. Remember to evaluate the applicant's risk level by comparing them with the similar cases provided, and propose 2-3 actionable outcomes (e.g., approve, reject, modify terms)."""
    return prompt
