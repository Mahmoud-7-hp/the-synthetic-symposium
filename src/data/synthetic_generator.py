"""
Synthetic Data Generator
========================
Uses Groq API to generate instruction-response pairs from philosophical texts.
"""

import os
import json
import time
import random
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass
from tqdm import tqdm

from groq import Groq
from dotenv import load_dotenv

from src.data.persona_configs import PersonaConfig, get_persona, get_all_personas


@dataclass
class TrainingExample:
    """A single instruction-response training example."""
    instruction: str
    output: str
    persona_id: str
    source_chunk_id: int


class SyntheticDataGenerator:
    """Generates synthetic training data using Groq API."""
    
    # Groq free tier limits
    REQUESTS_PER_MINUTE = 30
    TOKENS_PER_MINUTE = 14000
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the generator.
        
        Args:
            api_key: Groq API key (or set GROQ_API_KEY env var)
        """
        load_dotenv()
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        
        if not self.api_key:
            raise ValueError(
                "Groq API key required. Set GROQ_API_KEY in .env or pass to constructor."
            )
        
        self.client = Groq(api_key=self.api_key)
        self.model = "llama-3.3-70b-versatile"
        
        # Rate limiting
        self._request_times: List[float] = []
    
    def _rate_limit(self):
        """Ensure we don't exceed Groq rate limits."""
        now = time.time()
        
        # Remove requests older than 1 minute
        self._request_times = [t for t in self._request_times if now - t < 60]
        
        # If at limit, wait
        if len(self._request_times) >= self.REQUESTS_PER_MINUTE:
            wait_time = 60 - (now - self._request_times[0])
            if wait_time > 0:
                print(f"⏳ Rate limit reached, waiting {wait_time:.1f}s...")
                time.sleep(wait_time)
        
        self._request_times.append(time.time())
    
    def generate_training_pairs(
        self,
        text_chunk: str,
        persona: PersonaConfig,
        num_pairs: int = 5
    ) -> List[Dict[str, str]]:
        """
        Generate instruction-response pairs from a text chunk.
        
        Args:
            text_chunk: Source philosophical text
            persona: Persona configuration
            num_pairs: Number of pairs to generate
            
        Returns:
            List of {"instruction": ..., "output": ...} dictionaries
        """
        # Truncate chunk if too long (save tokens)
        max_chunk_chars = 2000
        if len(text_chunk) > max_chunk_chars:
            text_chunk = text_chunk[:max_chunk_chars]
        
        prompt = f"""You are a synthetic data generator for fine-tuning a philosophical AI agent.

PERSONA: {persona.name}
DESCRIPTION: {persona.description}
WRITING STYLE: {persona.writing_style}

SOURCE TEXT EXCERPT:
\"\"\"
{text_chunk}
\"\"\"

TASK: Generate {num_pairs} diverse instruction-response pairs where:
1. INSTRUCTION: A modern question (about technology, society, ethics, AI, existence, politics, relationships)
2. RESPONSE: An answer that {persona.name} would give, using vocabulary and themes from the SOURCE TEXT

REQUIREMENTS:
- Responses must be 50-150 words (2-3 sentences ideal)
- Use direct quotes or paraphrases from the source when possible
- Maintain philosophical consistency with the persona
- Cover different question types: ethical dilemmas, hypotheticals, opinions, advice
- Make questions feel like they're from a modern debate or interview

OUTPUT FORMAT (valid JSON array only, no markdown, no explanation):
[
  {{"instruction": "What is your view on artificial intelligence?", "output": "Response here..."}},
  {{"instruction": "Should we fear death?", "output": "Response here..."}}
]"""
        
        self._rate_limit()
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.8,  # Higher temp for diversity
                max_tokens=1500,
                response_format={"type": "json_object"}
            )
            
            content = response.choices[0].message.content
            
            # Parse JSON response
            try:
                # Handle both array and object with array property
                parsed = json.loads(content)
                if isinstance(parsed, list):
                    return parsed
                elif isinstance(parsed, dict):
                    # Look for an array in the response
                    for key in ["pairs", "examples", "data", "items"]:
                        if key in parsed and isinstance(parsed[key], list):
                            return parsed[key]
                    # If dict has instruction/output, wrap in list
                    if "instruction" in parsed and "output" in parsed:
                        return [parsed]
                return []
            except json.JSONDecodeError as e:
                print(f"⚠️  JSON decode error: {e}")
                return []
                
        except Exception as e:
            print(f"❌ API error: {e}")
            return []
    
    def generate_dataset(
        self,
        persona_id: str,
        text_chunks: List[str],
        output_path: str,
        max_chunks: Optional[int] = None,
        pairs_per_chunk: int = 5
    ) -> int:
        """
        Generate a full training dataset for a persona.
        
        Args:
            persona_id: Persona identifier
            text_chunks: List of source text chunks
            output_path: Path for output JSONL file
            max_chunks: Maximum chunks to process (None = all)
            pairs_per_chunk: Examples to generate per chunk
            
        Returns:
            Number of examples generated
        """
        persona = get_persona(persona_id)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Limit chunks if specified
        if max_chunks:
            text_chunks = text_chunks[:max_chunks]
        
        print(f"\n{'='*60}")
        print(f"🎯 Generating dataset for {persona.name}")
        print(f"📝 Processing {len(text_chunks)} chunks, {pairs_per_chunk} pairs each")
        print(f"📁 Output: {output_path}")
        print(f"{'='*60}\n")
        
        all_examples = []
        
        for i, chunk in enumerate(tqdm(text_chunks, desc=f"Generating {persona_id}")):
            pairs = self.generate_training_pairs(chunk, persona, pairs_per_chunk)
            
            for pair in pairs:
                if "instruction" in pair and "output" in pair:
                    all_examples.append({
                        "instruction": pair["instruction"],
                        "output": pair["output"],
                        "persona_id": persona_id,
                        "chunk_id": i
                    })
            
            # Progress update every 10 chunks
            if (i + 1) % 10 == 0:
                print(f"  📊 Generated {len(all_examples)} examples so far...")
        
        # Save as JSONL
        with open(output_path, "w", encoding="utf-8") as f:
            for example in all_examples:
                f.write(json.dumps(example, ensure_ascii=False) + "\n")
        
        print(f"\n✅ Saved {len(all_examples)} examples to {output_path}")
        
        return len(all_examples)


def generate_all_datasets(
    chunks_per_persona: dict,
    output_dir: str = "data/datasets",
    max_chunks_per_persona: int = 50
):
    """
    Generate training datasets for all personas.
    
    Args:
        chunks_per_persona: Dict mapping persona_id -> list of text chunks
        output_dir: Directory for output files
        max_chunks_per_persona: Max chunks to process per persona
    """
    generator = SyntheticDataGenerator()
    
    total_examples = 0
    
    for persona_id, chunks in chunks_per_persona.items():
        output_path = f"{output_dir}/{persona_id}_train.jsonl"
        
        num_examples = generator.generate_dataset(
            persona_id=persona_id,
            text_chunks=chunks,
            output_path=output_path,
            max_chunks=max_chunks_per_persona,
            pairs_per_chunk=5
        )
        
        total_examples += num_examples
    
    print(f"\n{'='*60}")
    print(f"🎉 COMPLETE! Generated {total_examples} total training examples")
    print(f"{'='*60}")


if __name__ == "__main__":
    # Example usage
    from src.data.gutenberg_downloader import download_all_persona_texts
    
    # Download texts
    chunks = download_all_persona_texts()
    
    # Generate datasets
    generate_all_datasets(chunks, max_chunks_per_persona=50)
