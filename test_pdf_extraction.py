from src.data_loader import load_all_documents

# Load documents
docs = load_all_documents("data")

# Print first 500 characters of each document
for doc in docs:
    filename = doc.metadata.get("source", "unknown")
    print(f"\n{'='*60}")
    print(f"File: {filename}")
    print(f"{'='*60}")
    print(doc.page_content[:500])
    print("\n")
