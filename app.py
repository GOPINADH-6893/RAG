import os
import sys
from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore
from src.qa_system import CPUOptimizedQA
from src.summarizer import SmartSummarizer
import logging
import torch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def print_system_info():
    print("\n" + "="*60)
    print("⚙️  SYSTEM CONFIGURATION")
    print("="*60)
    print(f"CPU Threads: {torch.get_num_threads()}")
    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Device: CPU-only (no GPU)")
    print("="*60 + "\n")

def initialize_vectorstore(data_dir: str = "data", force_rebuild: bool = False):
    store = FaissVectorStore(
        persist_dir="faiss_store",
        embedding_model="all-MiniLM-L6-v2",
        chunk_size=800,
        chunk_overlap=150
    )
    faiss_path = os.path.join("faiss_store", "faiss.index")

    if force_rebuild or not os.path.exists(faiss_path):
        logger.info("📚 Loading documents...")
        docs = load_all_documents(data_dir)
        if not docs:
            logger.error("No documents found in 'data/' directory.")
            return None
        logger.info(f"Building vectorstore with {len(docs)} documents...")
        store.build_from_documents(docs)
        logger.info("Vectorstore created.")
    else:
        logger.info("Loading existing vectorstore...")
        store.load()
        logger.info("Vectorstore loaded.")

    return store

def summarize_documents_cli():
    docs = load_all_documents("data")
    summarizer = SmartSummarizer()
    summaries = summarizer.summarize_documents(docs)
    for filename, summary in summaries.items():
        print(f"\n{'='*60}\nSummary for: {filename}\n{'='*60}\n")
        print(summary[:3000])  # showing first 3000 chars for brevity

def interactive_qa(qa_system: CPUOptimizedQA):
    print("\n" + "="*40)
    print("🤖 Interactive Q&A System")
    print("Modes: docs (from documents), ollama (hybrid), web (DuckDuckGo)")
    print("Type 'quit' to exit, 'summarize' to summarize documents")
    print("="*40 + "\n")

    while True:
        try:
            mode = input("Select mode (docs/ollama/web/summarize): ").strip().lower()
            if mode == 'quit':
                print("Exiting.")
                break
            if mode == "summarize":
                summarize_documents_cli()
                continue
            if mode not in ['docs', 'ollama', 'web']:
                print("Invalid mode. Please enter docs, ollama, web, summarize, or quit.")
                continue
            query = input("Your question: ").strip()
            if query.lower() in ['quit', 'exit']:
                print("Exiting.")
                break
            if not query:
                continue

            result = qa_system.answer(query, mode)
            print(f"\nAnswer (source: {result['source']}):\n{result['answer']}\n{'-'*60}\n")
        except KeyboardInterrupt:
            print("\nExiting.")
            break
        except Exception as e:
            logger.error(f"Error: {e}")

def main():
    print_system_info()
    if not os.path.exists("data"):
        os.makedirs("data")
        print("Created 'data' folder. Place your PDF files there and rerun.")
        return

    vectorstore = initialize_vectorstore()
    if vectorstore is None:
        return

    qa_system = CPUOptimizedQA(vectorstore=vectorstore, ollama_model="gemma2:2b")
    interactive_qa(qa_system)

if __name__ == "__main__":
    main()
