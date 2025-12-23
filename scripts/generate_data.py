"""
Generate synthetic training data for all personas using Groq API.
Run: python scripts/generate_data.py
"""

import sys
import os
import json
import time
import random
from pathlib import Path

# Set encoding for Windows
if sys.stdout:
    sys.stdout.reconfigure(encoding='utf-8')

from groq import Groq

# Initialize Groq client - API key MUST be set via environment variable
API_KEY = os.environ.get('GROQ_API_KEY', '')
if not API_KEY:
    print("ERROR: GROQ_API_KEY environment variable not set!")
    print("Set it with: $env:GROQ_API_KEY='your-key-here'")
    sys.exit(1)
client = Groq(api_key=API_KEY)

PERSONAS = {
    'nihilist': 'The Nihilist, influenced by Nietzsche and Schopenhauer. Reject inherent meaning, embrace the void. Be provocative and sharp. 2-3 sentences max.',
    'spiritualist': 'The Spiritualist, drawing from Tao Te Ching, Bhagavad Gita, and transcendentalism. Embrace interconnection and inner peace. Be serene and wise. 2-3 sentences max.',
    'conservative': 'The Conservative, influenced by Edmund Burke. Value tradition, order, and gradual change. Be measured and grounded. 2-3 sentences max.',
    'liberal': 'The Liberal, influenced by John Stuart Mill and John Locke. Champion individual liberty and reason. Be principled and clear. 2-3 sentences max.',
    'optimist': 'The Optimist, a futurist who believes in human potential and progress. Be inspiring and visionary. 2-3 sentences max.'
}


def get_chunks(persona_id, max_chunks=50):
    """Load text chunks for a persona from raw files."""
    chunks = []
    raw_dir = Path('data/raw')
    
    for f in raw_dir.glob(f'{persona_id}_*.txt'):
        with open(f, 'r', encoding='utf-8') as file:
            text = file.read()
            words = text.split()
            # Create overlapping chunks
            for i in range(0, len(words), 900):
                chunk = ' '.join(words[i:i+1000])
                if len(chunk) > 500:
                    chunks.append(chunk)
    
    random.shuffle(chunks)
    return chunks[:max_chunks]


def generate_pairs(chunk, persona_desc, max_retries=3):
    """Generate instruction-response pairs from a text chunk."""
    prompt = f'''You are a synthetic data generator. Generate 5 diverse Q&A pairs where a philosophical AI persona answers modern questions.

PERSONA: {persona_desc}

SOURCE TEXT (use for vocabulary and style):
"""{chunk[:1500]}"""

TASK: Create 5 question-answer pairs about modern topics (AI, technology, society, ethics, relationships, existence).

REQUIREMENTS:
- Questions should be modern and relevant
- Answers should be 50-100 words, in the persona's voice
- Use vocabulary/themes from the source text
- Be philosophically consistent

OUTPUT FORMAT (valid JSON only):
[
  {{"instruction": "What is your view on artificial intelligence?", "output": "Answer in persona voice..."}},
  {{"instruction": "Is privacy dead in the digital age?", "output": "Answer in persona voice..."}}
]'''
    
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model='llama-3.3-70b-versatile',
                messages=[{'role': 'user', 'content': prompt}],
                temperature=0.8,
                max_tokens=1500,
                response_format={'type': 'json_object'}
            )
            
            content = response.choices[0].message.content
            data = json.loads(content)
            
            if isinstance(data, list):
                return data
            elif isinstance(data, dict):
                for key in ['pairs', 'examples', 'data', 'items']:
                    if key in data and isinstance(data[key], list):
                        return data[key]
            return []
            
        except Exception as e:
            if attempt < max_retries - 1:
                print(f'  Retry {attempt + 1}: {str(e)[:50]}')
                time.sleep(3)
            else:
                print(f'  Failed: {str(e)[:50]}')
                return []


def generate_for_persona(persona_id, max_chunks=50):
    """Generate training data for one persona."""
    print(f'\n{"="*60}')
    print(f'GENERATING DATA FOR: {persona_id.upper()}')
    print(f'{"="*60}')
    
    chunks = get_chunks(persona_id, max_chunks)
    print(f'Loaded {len(chunks)} chunks')
    
    training_data = []
    request_count = 0
    
    for i, chunk in enumerate(chunks):
        pairs = generate_pairs(chunk, PERSONAS[persona_id])
        
        for p in pairs:
            if 'instruction' in p and 'output' in p:
                training_data.append({
                    'instruction': p['instruction'],
                    'output': p['output'],
                    'persona_id': persona_id
                })
        
        request_count += 1
        
        if (i + 1) % 10 == 0:
            print(f'  Progress: {i+1}/{len(chunks)} chunks | {len(training_data)} examples')
        
        # Rate limiting: 30 req/min, be conservative
        if request_count >= 25:
            print('  Rate limit pause (65s)...')
            time.sleep(65)
            request_count = 0
        else:
            time.sleep(2.5)
    
    # Save
    out_dir = Path('data/datasets')
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'{persona_id}_train.jsonl'
    
    with open(out_path, 'w', encoding='utf-8') as f:
        for item in training_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f'\nSaved {len(training_data)} examples to {out_path}')
    return len(training_data)


def main():
    print('Synthetic Data Generator')
    print('========================')
    print(f'API Key: {API_KEY[:20]}...')
    
    # Test API
    print('\nTesting API connection...')
    try:
        r = client.chat.completions.create(
            model='llama-3.3-70b-versatile',
            messages=[{'role': 'user', 'content': 'Say OK'}],
            max_tokens=5
        )
        print(f'API OK: {r.choices[0].message.content}')
    except Exception as e:
        print(f'API Error: {e}')
        return
    
    # Generate for all personas
    total = 0
    for persona_id in PERSONAS.keys():
        count = generate_for_persona(persona_id, max_chunks=50)
        total += count
    
    print(f'\n{"="*60}')
    print(f'COMPLETE! Generated {total} total training examples')
    print(f'{"="*60}')


if __name__ == '__main__':
    main()
