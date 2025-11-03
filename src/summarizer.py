import re
import torch
import logging
import os
from typing import List, Dict
from transformers import pipeline
from langchain.text_splitter import RecursiveCharacterTextSplitter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def clean_text(text: str) -> str:
    """Clean text by normalizing whitespace and removing non-printable chars."""
    # Remove non-printable characters
    text = ''.join(ch for ch in text if ch.isprintable() or ch in ['\n', '\t'])
    # Normalize multiple spaces/newlines
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n\s*\n+', '\n\n', text)
    return text.strip()

class SmartSummarizer:
    """
    Improved DistilBART summarizer with robust chunking, 
    adaptive summarization, and safeguards against bad inputs.
    """

    def __init__(self, model_name="sshleifer/distilbart-cnn-12-6"):
        logger.info("🚀 Initializing Smart Summarizer...")
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        torch.set_num_threads(4)
        self.summarizer = pipeline("summarization", model=model_name, device=-1)
        logger.info("✅ Summarizer Ready.")

    def chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 150) -> List[str]:
        """Split text into overlapping chunks for better context preservation."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            separators=["\n\n", "\n", ". ", "! ", "? ", " "]
        )
        chunks = splitter.split_text(text)
        return [c.strip() for c in chunks if len(c.strip()) > 50]

    def summarize_chunk(self, chunk: str) -> str:
        """Summarize a single text chunk with adaptive length and safeguards."""
        words = len(chunk.split())
        
        # Skip summarization for very short chunks
        if words < 50:
            logger.info(f"Chunk too short ({words} words), returning as-is.")
            return chunk
        
        # Calculate adaptive lengths, ensuring min_len <= max_len
        max_len = min(200, max(50, int(words * 0.4)))
        min_len = min(30, int(words * 0.15))
        min_len = min(min_len, max_len - 10)  # Ensure min < max
        
        try:
            summary = self.summarizer(
                chunk,
                max_length=max_len,
                min_length=min_len,
                do_sample=False,
                truncation=True
            )[0]["summary_text"]
            return summary.strip()
        except Exception as e:
            logger.warning(f"Summarization failed for chunk: {e}")
            return chunk[:300]  # Return first 300 chars as fallback

    def summarize_document(self, text: str) -> str:
        """Full document summarization with detailed section-by-section output."""
        text = clean_text(text)
        if len(text.split()) < 30:
            logger.warning("Document too short to summarize meaningfully.")
            return text
        
        chunks = self.chunk_text(text)
        logger.info(f"Document split into {len(chunks)} chunks.")

        all_summaries = []
        for idx, chunk in enumerate(chunks):
            logger.info(f"Summarizing chunk {idx+1}/{len(chunks)} ({len(chunk.split())} words)...")
            summary = self.summarize_chunk(chunk)
            all_summaries.append(f"--- Section {idx+1} Summary ---\n{summary}\n")

        # Combine all section summaries
        combined_text = "\n".join(all_summaries)
        
        # Optional: Generate top-level summary if many chunks
        if len(chunks) > 3:
            logger.info("Generating overall document summary...")
            try:
                meta_summary = self.summarizer(
                    combined_text,
                    max_length=300,
                    min_length=80,
                    do_sample=False,
                    truncation=True
                )[0]["summary_text"]
                return f"{combined_text}\n\n=== Overall Document Summary ===\n{meta_summary}"
            except Exception as e:
                logger.warning(f"Meta-summarization failed: {e}")
                return combined_text
        
        return combined_text

    def summarize_documents(self, documents: List[Dict]) -> Dict[str, str]:
        """Summarize multiple documents, returning dict filename -> summary."""
        summaries = {}
        for doc in documents:
            filename = doc.metadata.get("source", "unknown")
            logger.info(f"\n{'='*60}\nSummarizing document: {filename}\n{'='*60}")
            try:
                summary = self.summarize_document(doc.page_content)
                summaries[filename] = summary
            except Exception as e:
                logger.error(f"Failed to summarize {filename}: {e}")
                summaries[filename] = f"Error summarizing document: {e}"
        return summaries
