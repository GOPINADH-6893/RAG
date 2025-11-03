# vectorstore.py
import os
from typing import List
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
from langchain.schema import Document
from src.embedding import EmbeddingPipeline


class FaissVectorStore:
    def __init__(self, persist_dir='faiss_store', embedding_model='all-MiniLM-L6-v2', chunk_size=800, chunk_overlap=150):
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)
        self.index = None
        self.metadata = []
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model = SentenceTransformer(embedding_model)

    def build_from_documents(self, documents: List[Document]):
        print(f"[INFO] Building FAISS index from {len(documents)} raw documents...")
        emb_pipe = EmbeddingPipeline(self.embedding_model, self.chunk_size, self.chunk_overlap)
        chunks = emb_pipe.chunk_documents(documents)
        embeddings = emb_pipe.embed_chunks(chunks)
        dim = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dim)
        self.index.add(np.array(embeddings, dtype=np.float32))

        self.metadata = [chunk.metadata for chunk in chunks]

        faiss.write_index(self.index, os.path.join(self.persist_dir, 'faiss.index'))
        with open(os.path.join(self.persist_dir, 'metadata.pkl'), 'wb') as f:
            pickle.dump(self.metadata, f)
        print("[INFO] FAISS index saved.")

    def load(self):
        """Load FAISS index - supports both local and Colab formats."""
        index_path = os.path.join(self.persist_dir, 'faiss.index')
        
        # Try local format first (metadata.pkl)
        meta_path_local = os.path.join(self.persist_dir, 'metadata.pkl')
        # Try Colab format (chunks.pkl)
        meta_path_colab = os.path.join(self.persist_dir, 'chunks.pkl')
        
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"FAISS index not found at: {index_path}")
        
        # Load index
        self.index = faiss.read_index(index_path)
        print("[INFO] FAISS index loaded.")
        
        # Load metadata (try local format first, then Colab format)
        if os.path.exists(meta_path_local):
            with open(meta_path_local, 'rb') as f:
                self.metadata = pickle.load(f)
            print("[INFO] Metadata loaded (local format).")
        elif os.path.exists(meta_path_colab):
            with open(meta_path_colab, 'rb') as f:
                chunks = pickle.load(f)
                # Convert Colab chunks format to local metadata format
                if isinstance(chunks, list) and len(chunks) > 0:
                    if isinstance(chunks[0], dict):
                        # Colab format: list of dicts with 'text' and 'source'
                        self.metadata = [{'text': c['text'], 'source': c['source']} for c in chunks]
                    else:
                        # Unknown format - use as-is
                        self.metadata = chunks
            print(f"[INFO] Metadata loaded (Colab format - {len(self.metadata)} chunks).")
        else:
            raise FileNotFoundError(
                f"Metadata not found. Checked:\n"
                f"  - {meta_path_local}\n"
                f"  - {meta_path_colab}"
            )

    def query(self, query_text: str, top_k=5):
        """Query vector store and return results with text content."""
        embedding = self.model.encode([query_text])
        D, I = self.index.search(np.array(embedding, dtype=np.float32), top_k)
        results = []
        
        for idx in I[0]:
            if idx < len(self.metadata):
                # Get metadata
                meta = self.metadata[idx]
                
                # Extract text content based on format
                if isinstance(meta, dict):
                    # Colab format: {'text': '...', 'source': '...'}
                    if 'text' in meta:
                        text_content = meta['text']
                        source = meta.get('source', 'unknown')
                    else:
                        # Local format with different structure
                        text_content = meta.get('page_content', str(meta))
                        source = meta.get('source', 'unknown')
                else:
                    # Fallback
                    text_content = str(meta)
                    source = 'unknown'
                
                # Create Document-like object
                result = type('Document', (), {
                    'page_content': text_content,
                    'metadata': {'source': source}
                })()
                
                results.append(result)
        
        return results
