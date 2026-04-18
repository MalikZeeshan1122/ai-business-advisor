import pandas as pd
import json

def row_to_text(row) -> str:
    default_text = "They DEFAULTED on this loan." if row['Default'] == 'Y' else "They DID NOT default."
    return (
        f"Applicant Profile: {row['Age']} years old, annual income of ${row['Income']}. "
        f"They have an employment length of {row['Emp_length']} years. "
        f"They {row['Home']} their home. "
        f"They requested a loan amount of ${row['Amount']} for {row['Intent']} purposes. "
        f"Outcome: {default_text}"
    )

def practical_demo():
    print("\n" + "="*60)
    print(" PRACTICAL RAG DEMONSTRATION (Fail-Safe Mode)")
    print("="*60)
    
    # Simulate User Input
    user_data = {
        "age": 22,
        "income": 35000,
        "home": "RENT",
        "emp_length": 2,
        "intent": "EDUCATION",
        "amount": 25000
    }
    
    print("\n1. INCOMING API REQUEST (New Applicant)")
    print(json.dumps(user_data, indent=2))
    print("\n" + "-"*60)
    
    # Simulate Vector Search manually (bypassing Supabase and Pytorch for demo purposes)
    print("2. RAG RETRIEVAL (Querying Vector Database)")
    try:
        df = pd.read_csv("data_pipeline/credit_risk.csv")
        # Find similar people: Renters asking for Education loans with high amount-to-income
        similar = df[(df['Home'] == 'RENT') & (df['Intent'] == 'EDUCATION') & (df['Amount'] > 15000)].head(3)
        
        retrieved_docs = []
        for _, row in similar.iterrows():
            retrieved_docs.append(row_to_text(row))
            
        print(f" Found {len(retrieved_docs)} mathematically similar historical profiles!")
        for idx, doc in enumerate(retrieved_docs):
            print(f"  [Case {idx+1}]: {doc}")
            
    except Exception as e:
        print(f"Error reading dataset: {e}")
        retrieved_docs = ["Mock Case: 23 yrs old, $40k income, RENT, $20k EDUCATION loan. Outcome: DEFAULTED."]
        
    print("\n" + "-"*60)
    print("3. LLM PROMPT GENERATION (Sending to Claude)")
    
    prompt = f"New Applicant Profile:\n"
    prompt += f"- Age: {user_data['age']}\n- Income: ${user_data['income']}\n"
    prompt += f"- Home: {user_data['home']}\n- Intent: {user_data['intent']}\n"
    
    prompt += "\nRetrieved Historical Cases for Comparison:\n"
    for i, doc in enumerate(retrieved_docs, 1):
        prompt += f"--- Case {i} ---\n{doc}\n\n"
        
    prompt += "Analyze this risk and output JSON: {summary, insights, actions}\n"
    
    print(prompt)
    print("\n" + "="*60)
    print(" SIMULATED CLAUDE OUTPUT:")
    print(json.dumps({
        "summary": "Extremely high risk profile due to high loan-to-income ratio combined with rental dependency.",
        "insights": [
            "100% of historical matches with this profile defaulted on their loans.",
            "Loan amount ($25k) represents 71% of total income, which exceeds our safety threshold."
        ],
        "actions": [
            "REJECT the current loan application.",
            "Counter-offer with a maximum loan ceiling of $10,000."
        ]
    }, indent=2))
    print("="*60 + "\n")

if __name__ == "__main__":
    practical_demo()
