"""
RAG System for Grounded Philosophical Responses
================================================
Retrieval-Augmented Generation using semantic search over source texts.
Provides grounding for philosophical responses to avoid hallucinations.
"""

import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import numpy as np


class PhilosophicalRAG:
    """
    Retrieval-Augmented Generation for philosophical grounding.
    
    Uses semantic search to find relevant passages from source texts,
    ensuring responses are grounded in actual philosophical writings.
    """
    
    def __init__(
        self,
        texts_dir: str = "data/raw",
        embeddings_dir: str = "data/embeddings",
        chunk_size: int = 500,
        chunk_overlap: int = 50
    ):
        """
        Initialize the RAG system.
        
        Args:
            texts_dir: Directory containing source text files
            embeddings_dir: Directory to cache embeddings
            chunk_size: Number of words per chunk
            chunk_overlap: Overlap between chunks
        """
        self.texts_dir = Path(texts_dir)
        self.embeddings_dir = Path(embeddings_dir)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        self.embedder = None
        self.index = None
        self.chunks: List[Dict] = []
        self._is_loaded = False
    
    def load(self, use_gpu: bool = False) -> bool:
        """
        Load the embedding model and build/load index.
        
        Args:
            use_gpu: Whether to use GPU for embeddings
            
        Returns:
            True if successful
        """
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            print("⚠️  sentence-transformers required: pip install sentence-transformers")
            return False
        
        print("🔍 Loading RAG embedding model...")
        
        # Use a lightweight but effective model
        device = "cuda" if use_gpu else "cpu"
        self.embedder = SentenceTransformer(
            'all-MiniLM-L6-v2',  # 384-dim, ~23M params, fast
            device=device
        )
        
        # Check for cached embeddings
        cache_file = self.embeddings_dir / "rag_index.npz"
        chunks_file = self.embeddings_dir / "rag_chunks.json"
        
        if cache_file.exists() and chunks_file.exists():
            print("📦 Loading cached embeddings...")
            self._load_cache(cache_file, chunks_file)
        else:
            print("📚 Building embeddings from source texts...")
            self._build_index()
            self._save_cache(cache_file, chunks_file)
        
        print(f"✅ RAG system ready with {len(self.chunks)} chunks")
        self._is_loaded = True
        return True
    
    def _load_cache(self, cache_file: Path, chunks_file: Path):
        """Load cached embeddings and chunks."""
        data = np.load(cache_file)
        self.embeddings = data['embeddings']
        
        with open(chunks_file, 'r', encoding='utf-8') as f:
            self.chunks = json.load(f)
    
    def _save_cache(self, cache_file: Path, chunks_file: Path):
        """Save embeddings and chunks to cache."""
        self.embeddings_dir.mkdir(parents=True, exist_ok=True)
        
        np.savez_compressed(cache_file, embeddings=self.embeddings)
        
        with open(chunks_file, 'w', encoding='utf-8') as f:
            json.dump(self.chunks, f, ensure_ascii=False)
    
    def _build_index(self):
        """Build embeddings index from source texts."""
        self.chunks = []
        
        # Load all source text files
        for txt_file in self.texts_dir.glob("*.txt"):
            persona_id = txt_file.stem.split("_")[0]
            
            with open(txt_file, 'r', encoding='utf-8') as f:
                text = f.read()
            
            # Split into chunks
            words = text.split()
            for i in range(0, len(words), self.chunk_size - self.chunk_overlap):
                chunk_words = words[i:i + self.chunk_size]
                if len(chunk_words) < 50:  # Skip tiny chunks
                    continue
                
                chunk_text = ' '.join(chunk_words)
                self.chunks.append({
                    'text': chunk_text,
                    'persona_id': persona_id,
                    'source': txt_file.stem,
                    'position': i
                })
        
        # Generate embeddings
        print(f"   Embedding {len(self.chunks)} chunks...")
        texts = [c['text'] for c in self.chunks]
        self.embeddings = self.embedder.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True
        )
    
    def retrieve(
        self,
        query: str,
        persona_id: Optional[str] = None,
        top_k: int = 5
    ) -> List[Dict]:
        """
        Retrieve relevant passages for a query.
        
        Args:
            query: Search query
            persona_id: Optional filter to specific persona's sources
            top_k: Number of results to return
            
        Returns:
            List of relevant chunks with scores
        """
        if not self._is_loaded:
            raise RuntimeError("RAG not loaded. Call load() first.")
        
        # Embed query
        query_embedding = self.embedder.encode([query], convert_to_numpy=True)
        
        # Calculate similarities
        similarities = np.dot(self.embeddings, query_embedding.T).flatten()
        
        # Filter by persona if specified
        if persona_id:
            mask = np.array([c['persona_id'] == persona_id for c in self.chunks])
            similarities = similarities * mask
        
        # Get top-k results
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if similarities[idx] > 0:  # Only include positive matches
                results.append({
                    **self.chunks[idx],
                    'score': float(similarities[idx])
                })
        
        return results
    
    def get_grounded_context(
        self,
        topic: str,
        persona_id: str,
        top_k: int = 3
    ) -> str:
        """
        Get grounded context for a debate response.
        
        Args:
            topic: Debate topic
            persona_id: Persona to ground for
            top_k: Number of passages to include
            
        Returns:
            Formatted context string with relevant quotes
        """
        if not self._is_loaded:
            return ""
        
        results = self.retrieve(topic, persona_id=persona_id, top_k=top_k)
        
        if not results:
            return ""
        
        context_parts = ["RELEVANT SOURCE QUOTES:"]
        for i, r in enumerate(results, 1):
            # Truncate to ~100 words
            words = r['text'].split()[:100]
            snippet = ' '.join(words)
            if len(words) == 100:
                snippet += "..."
            context_parts.append(f'[{i}] "{snippet}"')
        
        return "\n".join(context_parts)


class MockRAG:
    """Mock RAG for testing without embeddings."""
    
    def __init__(self):
        self._is_loaded = True
    
    def load(self, **kwargs):
        print("🔍 Using mock RAG (no grounding)")
        return True
    
    def retrieve(self, query: str, **kwargs) -> List[Dict]:
        return []
    
    def get_grounded_context(self, topic: str, persona_id: str, **kwargs) -> str:
        return ""


# Singleton instance
_rag_system: Optional[PhilosophicalRAG] = None


def get_rag_system(use_mock: bool = False) -> PhilosophicalRAG:
    """Get or create the RAG system instance."""
    global _rag_system
    
    if use_mock:
        return MockRAG()
    
    if _rag_system is None:
        _rag_system = PhilosophicalRAG()
        if not _rag_system.load():
            print("⚠️  Falling back to mock RAG")
            return MockRAG()
    
    return _rag_system
