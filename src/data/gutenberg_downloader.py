"""
Gutenberg Text Downloader and Cleaner
======================================
Downloads and preprocesses philosophical texts from Project Gutenberg.
"""

import re
import os
import time
import requests
from pathlib import Path
from typing import List, Optional
from tqdm import tqdm


class GutenbergDownloader:
    """Downloads and cleans texts from Project Gutenberg."""
    
    # Mirror URLs (fallback if primary fails)
    MIRRORS = [
        "https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",
        "https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt",
        "https://www.gutenberg.org/files/{book_id}/{book_id}.txt",
    ]
    
    def __init__(self, output_dir: str = "data/raw"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def download_text(self, book_id: int, retries: int = 3) -> Optional[str]:
        """
        Download a book from Project Gutenberg.
        
        Args:
            book_id: Gutenberg book ID
            retries: Number of retry attempts
            
        Returns:
            Raw text content or None if download fails
        """
        for mirror in self.MIRRORS:
            url = mirror.format(book_id=book_id)
            
            for attempt in range(retries):
                try:
                    response = requests.get(url, timeout=30)
                    if response.status_code == 200:
                        return response.text
                except requests.RequestException as e:
                    print(f"  Attempt {attempt + 1} failed: {e}")
                    time.sleep(1)
        
        print(f"❌ Failed to download book {book_id} from all mirrors")
        return None
    
    def clean_text(self, raw_text: str) -> str:
        """
        Remove Project Gutenberg headers, footers, and formatting.
        
        Args:
            raw_text: Raw downloaded text
            
        Returns:
            Cleaned text content
        """
        # Remove Gutenberg header (everything before START marker)
        start_patterns = [
            r"\*\*\* START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
            r"\*\*\*START OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*",
        ]
        for pattern in start_patterns:
            match = re.search(pattern, raw_text, re.IGNORECASE)
            if match:
                raw_text = raw_text[match.end():]
                break
        
        # Remove Gutenberg footer (everything after END marker)
        end_patterns = [
            r"\*\*\* END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*",
            r"\*\*\*END OF THE PROJECT GUTENBERG EBOOK.*",
            r"End of (the )?Project Gutenberg.*",
        ]
        for pattern in end_patterns:
            match = re.search(pattern, raw_text, re.IGNORECASE)
            if match:
                raw_text = raw_text[:match.start()]
                break
        
        # Remove any remaining *** markers
        raw_text = re.sub(r"\*\*\*.*?\*\*\*", "", raw_text, flags=re.DOTALL)
        
        # Normalize whitespace
        raw_text = re.sub(r"\r\n", "\n", raw_text)  # Windows line endings
        raw_text = re.sub(r"\n{3,}", "\n\n", raw_text)  # Multiple blank lines
        raw_text = re.sub(r"[ \t]+", " ", raw_text)  # Multiple spaces
        
        return raw_text.strip()
    
    def chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 100) -> List[str]:
        """
        Split text into overlapping chunks by word count.
        
        Args:
            text: Input text
            chunk_size: Target words per chunk
            overlap: Words to overlap between chunks
            
        Returns:
            List of text chunks
        """
        words = text.split()
        chunks = []
        
        i = 0
        while i < len(words):
            chunk_words = words[i:i + chunk_size]
            chunk = " ".join(chunk_words)
            
            # Only add if chunk has meaningful content
            if len(chunk) > 200:  # At least 200 chars
                chunks.append(chunk)
            
            i += chunk_size - overlap
        
        return chunks
    
    def download_and_process(
        self, 
        book_id: int, 
        persona_id: str,
        chunk_size: int = 1000
    ) -> List[str]:
        """
        Download, clean, and chunk a book.
        
        Args:
            book_id: Gutenberg book ID
            persona_id: Persona this book belongs to
            chunk_size: Words per chunk
            
        Returns:
            List of text chunks
        """
        print(f"📥 Downloading book {book_id}...")
        raw_text = self.download_text(book_id)
        
        if not raw_text:
            return []
        
        print(f"🧹 Cleaning text...")
        clean_text = self.clean_text(raw_text)
        
        print(f"✂️  Chunking text...")
        chunks = self.chunk_text(clean_text, chunk_size)
        
        # Save cleaned text for reference
        output_file = self.output_dir / f"{persona_id}_{book_id}.txt"
        output_file.write_text(clean_text, encoding="utf-8")
        
        print(f"✅ Processed book {book_id}: {len(chunks)} chunks, saved to {output_file}")
        
        return chunks


def download_all_persona_texts(output_dir: str = "data/raw") -> dict:
    """
    Download all texts for all personas.
    
    Returns:
        Dictionary mapping persona_id -> list of all chunks
    """
    from src.data.persona_configs import get_all_personas
    
    downloader = GutenbergDownloader(output_dir)
    all_chunks = {}
    
    for persona in tqdm(get_all_personas(), desc="Downloading persona texts"):
        print(f"\n{'='*60}")
        print(f"📚 Processing {persona.name}")
        print(f"{'='*60}")
        
        persona_chunks = []
        for book_id in persona.gutenberg_ids:
            chunks = downloader.download_and_process(
                book_id=book_id,
                persona_id=persona.id,
                chunk_size=1000
            )
            persona_chunks.extend(chunks)
            time.sleep(1)  # Be nice to Gutenberg servers
        
        all_chunks[persona.id] = persona_chunks
        print(f"📊 Total chunks for {persona.id}: {len(persona_chunks)}")
    
    return all_chunks


if __name__ == "__main__":
    # Test download
    download_all_persona_texts()
