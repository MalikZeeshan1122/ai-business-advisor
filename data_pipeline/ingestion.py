import os
import pandas as pd
from embeddings.vector_db import insert_documents
from embeddings.embedder import get_embedding

def load_data(filepath: str, limit: int = 1000) -> pd.DataFrame:
    """Load dataset from CSV file."""
    df = pd.read_csv(filepath)
    # Return a sample or the first N rows so embedding doesn't take forever on local machine
    return df.head(limit)

def row_to_text(row: pd.Series) -> str:
    """Convert tabular credit risk profile to semantic narrative text."""
    default_text = "They DEFAULTED on this loan." if row['Default'] == 'Y' else "They DID NOT default."
    
    narrative = (
        f"Applicant Profile: {row['Age']} years old, annual income of ${row['Income']}. "
        f"They have an employment length of {row['Emp_length']} years. "
        f"They {row['Home']} their home. "
        f"They requested a loan amount of ${row['Amount']} for {row['Intent']} purposes. "
        f"The loan amount represents {int(row['Percent_income'] * 100)}% of their total income. "
        f"Outcome: {default_text} "
        f"Historical Status Code: {row['Status']}."
    )
    return narrative

def run_ingestion():
    """Reads dataset, converts rows to text, generates embeddings, and inserts into Vector DB."""
    filepath = os.path.join(os.path.dirname(__file__), 'credit_risk.csv')
    df = load_data(filepath, limit=1000) # Processing 1,000 for the demo
    
    docs_to_insert = []
    
    print(f"Loaded {len(df)} documents from {filepath}.")
    print("Generating narrative and embeddings...")
    
    for idx, row in df.iterrows():
        text_content = row_to_text(row)
        embedding = get_embedding(text_content)
        
        docs_to_insert.append({
            "id": f"credit-case-{row['Id']}",
            "content": text_content,
            "metadata": {
                "age": int(row['Age']),
                "income": float(row['Income']),
                "home": str(row['Home']),
                "intent": str(row['Intent']),
                "default": str(row['Default'])
            },
            "embedding": embedding
        })
        
        # Simple progress tracking
        if (idx + 1) % 100 == 0:
            print(f"Processed {idx + 1}/1000 vectors..")
        
    print("Pushing to Vector DB...")
    insert_documents(docs_to_insert)
    print("Ingestion complete!")

if __name__ == "__main__":
    run_ingestion()
