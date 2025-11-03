import ollama
from src.vectorstore import FaissVectorStore
from src.web_search import WebSearchFallback
import logging
import os
from typing import Dict

logger = logging.getLogger(__name__)


class CPUOptimizedQA:
    def __init__(
        self,
        vectorstore: FaissVectorStore,
        ollama_model: str = "qwen2:1.5b",
        max_context_length: int = 1500
    ):
        self.vectorstore = vectorstore
        self.ollama_model = ollama_model
        self.web_search = WebSearchFallback()
        self.max_context_length = max_context_length

        logger.info(f"🚀 QA System initialized with Ollama model {ollama_model}")
        os.environ["OLLAMA_NUM_PARALLEL"] = "1"
        logger.info("✅ Ollama configured for CPU-only inference")

    def answer_from_documents(self, query: str, top_k: int = 6) -> str:
        documents = self.vectorstore.query(query, top_k=top_k)
        context_parts = []
        total_chars = 0
        
        for doc in documents:
            text = getattr(doc, "page_content", "") or doc.get("page_content", "")
            source = (
                doc.metadata.get("source", "unknown")
                if hasattr(doc, "metadata")
                else doc.get("metadata", {}).get("source", "unknown")
            )
            if len(text.strip()) < 10:
                continue
            if total_chars + len(text) > self.max_context_length:
                break
            context_parts.append(f"[From {source}]:\n{text[:1000]}")
            total_chars += len(text)

        context = "\n\n".join(context_parts)

        prompt = f"""
You are an expert assistant. Use the document context below to answer in detailed and precise manner.

---
Document Context:
{context}
---

Question:
{query}

Answer:
"""
        logger.info(f"Generating answer from documents for query: {query}")
        response = ollama.generate(
            model=self.ollama_model,
            prompt=prompt,
            options={"temperature": 0.25, "num_thread": 4, "num_ctx": self.max_context_length},
        )
        return response.get("response", "(No answer generated)")

    def answer_from_ollama(self, query: str, top_k: int = 10) -> str:
        """Hybrid Ollama answer using document context + general knowledge."""
        
        # Retrieve documents
        documents = self.vectorstore.query(query, top_k=top_k)
        
        context_parts = []
        total_chars = 0
        max_context = 4000  # Increased for better summarization
        
        for doc in documents:
            # Extract text content
            if hasattr(doc, 'page_content'):
                text = doc.page_content
            elif isinstance(doc, dict) and 'text' in doc:
                text = doc['text']
            elif isinstance(doc, dict) and 'page_content' in doc:
                text = doc['page_content']
            else:
                continue
            
            # Extract source
            if hasattr(doc, 'metadata'):
                source = doc.metadata.get('source', 'unknown')
            elif isinstance(doc, dict):
                source = doc.get('source', 'unknown')
            else:
                source = 'unknown'
            
            # Skip empty or very short chunks
            if not text or len(text.strip()) < 50:
                continue
            
            # Take substantial chunk
            chunk_text = text[:1500]
            
            if total_chars + len(chunk_text) > max_context:
                break
            
            context_parts.append(f"[Document: {source}]\n{chunk_text}\n")
            total_chars += len(chunk_text)
        
        # Build context
        if context_parts:
            context = "\n---\n".join(context_parts)
        else:
            context = "No relevant document content found in the knowledge base."
        
        # Enhanced prompt for summarization requests
        if any(word in query.lower() for word in ['summarize', 'summary', 'overview', 'main points', 'key topics']):
            prompt = f"""You are a helpful AI assistant. Based on the document excerpts below, provide a comprehensive summary that covers the main topics and key points.

=== DOCUMENT EXCERPTS ===
{context}
========================

Task: {query}

Provide a detailed, well-organized summary with clear sections and bullet points where appropriate:"""
        else:
            # Regular Q&A prompt
            prompt = f"""You are a helpful AI assistant. Answer the user's question using BOTH:
1. The document excerpts provided below (if relevant)
2. Your own general knowledge

If the documents don't contain the answer, rely on your general knowledge to provide a helpful response.

=== DOCUMENT EXCERPTS ===
{context}
========================

Question: {query}

Provide a detailed, well-structured answer:"""
        
        logger.info(f"Sending {len(context)} characters of context to Ollama...")
        
        try:
            response = ollama.generate(
                model=self.ollama_model,
                prompt=prompt,
                options={
                    "temperature": 0.5,
                    "num_thread": 4,
                    "num_ctx": 4096
                }
            )
            return response.get("response", "(No response generated)")
        except Exception as e:
            logger.error(f"Ollama error: {e}")
            return f"Error generating response: {e}"

    def summarize_documents(self, query: str = "summarize all documents") -> str:
        """Special method for comprehensive document summarization."""
        
        # Retrieve more chunks for comprehensive summary
        documents = self.vectorstore.query(query, top_k=20)
        
        # Group chunks by source
        by_source = {}
        for doc in documents:
            if hasattr(doc, 'page_content'):
                text = doc.page_content
                source = doc.metadata.get('source', 'unknown')
            elif isinstance(doc, dict):
                text = doc.get('text', '')
                source = doc.get('source', 'unknown')
            else:
                continue
            
            if source not in by_source:
                by_source[source] = []
            by_source[source].append(text[:1000])
        
        # Build document summaries
        summaries = []
        for source, chunks in by_source.items():
            combined = "\n\n".join(chunks[:5])  # First 5 chunks per doc
            summaries.append(f"Document: {source}\n{combined[:2000]}")
        
        context = "\n\n" + "="*60 + "\n\n".join(summaries)
        
        prompt = f"""You are a helpful AI assistant. Below are excerpts from multiple documents. Provide a comprehensive summary that:

1. Identifies the main topics covered across all documents
2. Highlights key concepts and important information
3. Organizes information by topic/theme
4. Uses clear headings and bullet points

=== DOCUMENT EXCERPTS ===
{context}
========================

Provide a detailed, well-organized summary of the main topics and key information:"""
        
        logger.info(f"Generating comprehensive summary with {len(context)} chars context...")
        
        response = ollama.generate(
            model=self.ollama_model,
            prompt=prompt,
            options={
                "temperature": 0.5,
                "num_thread": 4,
                "num_ctx": 4096
            }
        )
        
        return response.get("response", "(No response generated)")

    def answer_from_web(self, query: str) -> str:
        logger.info(f"Performing web search fallback for query: {query}")
        web_context = self.web_search.search(query)
        if len(web_context) > 2000:
            web_context = web_context[:2000] + "..."

        prompt = f"""
Answer the question below using the following summarized internet search results.
Be clear, factual, and direct.

---
WEB SEARCH RESULTS:
{web_context}
---

Question: {query}

Answer:
"""
        response = ollama.generate(
            model=self.ollama_model,
            prompt=prompt,
            options={"temperature": 0.3, "num_thread": 4},
        )
        return response.get("response", "(No web-based answer generated)")

    def answer(self, query: str, mode: str) -> Dict:
        mode = mode.lower()
        logger.info(f"Processing query: {query} in mode: {mode}")
        
        # Check if it's a summarization request
        is_summary = any(word in query.lower() for word in ['summarize', 'summary', 'overview'])
        
        if mode == "docs":
            res = self.answer_from_documents(query)
            source = "documents"
        elif mode == "ollama":
            if is_summary and len(query.split()) < 5:
                # Short summarize query - use special method
                res = self.summarize_documents(query)
            else:
                res = self.answer_from_ollama(query)
            source = "ollama (hybrid - docs + knowledge)"
        elif mode == "web":
            res = self.answer_from_web(query)
            source = "web_search"
        else:
            raise ValueError("Mode must be one of: docs, ollama, web")
        
        return {"answer": res, "source": source}
