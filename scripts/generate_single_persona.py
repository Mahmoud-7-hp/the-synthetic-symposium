"""
Generate synthetic training data for ONE persona using Groq API.
Usage: python scripts/generate_single_persona.py nihilist
"""

import sys
import os
import json
import time
import random
from pathlib import Path

if sys.stdout:
    sys.stdout.reconfigure(encoding='utf-8')

from groq import Groq

# API key MUST be set via environment variable
API_KEY = os.environ.get('GROQ_API_KEY', '')
if not API_KEY:
    print("ERROR: GROQ_API_KEY environment variable not set!")
    print("Set it with: $env:GROQ_API_KEY='your-key-here'")
    sys.exit(1)
client = Groq(api_key=API_KEY)

PERSONAS = {
    'nihilist': 'The Nihilist, influenced by Nietzsche and Schopenhauer. Reject inherent meaning. Be provocative. 2-3 sentences.',
    'spiritualist': 'The Spiritualist, drawing from Tao Te Ching. Embrace interconnection. Be serene. 2-3 sentences.',
    'conservative': 'The Conservative, influenced by Burke. Value tradition. Be measured. 2-3 sentences.',
    'liberal': 'The Liberal, influenced by Mill. Champion liberty. Be principled. 2-3 sentences.',
    'optimist': 'The Optimist. Believe in progress. Be inspiring. 2-3 sentences.'
}

def get_chunks(persona_id, max_chunks=50):
    chunks = []
    raw_dir = Path('data/raw')
    for f in raw_dir.glob(f'{persona_id}_*.txt'):
        with open(f, 'r', encoding='utf-8') as file:
            words = file.read().split()
            for i in range(0, len(words), 900):
                chunk = ' '.join(words[i:i+1000])
                if len(chunk) > 500:
                    chunks.append(chunk)
    random.shuffle(chunks)
    return chunks[:max_chunks]

def generate_pairs(chunk, persona_desc):
    prompt = f'''Generate 5 Q&A pairs where a philosophical AI answers modern questions about AI, society, ethics.

PERSONA: {persona_desc}
SOURCE TEXT: """{chunk[:1500]}"""

Return ONLY valid JSON: [{{"instruction": "Q", "output": "A"}}]'''
    
    for attempt in range(3):
        try:
            r = client.chat.completions.create(
                model='llama-3.3-70b-versatile',
                messages=[{'role': 'user', 'content': prompt}],
                temperature=0.8,
                max_tokens=1500,
                response_format={'type': 'json_object'}
            )
            data = json.loads(r.choices[0].message.content)
            if isinstance(data, list):
                return data
            for k in ['pairs', 'examples', 'data']:
                if k in data and isinstance(data[k], list):
                    return data[k]
            return []
        except Exception as e:
            print(f'  Retry {attempt+1}: {str(e)[:50]}')
            time.sleep(5 * (attempt + 1))  # Exponential backoff
    return []

def generate_for_persona(persona_id):
    print(f'\n{"="*60}')
    print(f'GENERATING DATA FOR: {persona_id.upper()}')
    print(f'{"="*60}')
    
    chunks = get_chunks(persona_id, max_chunks=50)
    print(f'Loaded {len(chunks)} chunks')
    
    training_data = []
    
    for i, chunk in enumerate(chunks):
        pairs = generate_pairs(chunk, PERSONAS[persona_id])
        for p in pairs:
            if 'instruction' in p and 'output' in p:
                training_data.append({
                    'instruction': p['instruction'],
                    'output': p['output'],
                    'persona_id': persona_id
                })
        
        print(f'  [{i+1}/{len(chunks)}] Total examples: {len(training_data)}')
        time.sleep(2.5)  # Stay under rate limit
    
    # Save
    out_dir = Path('data/datasets')
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'{persona_id}_train.jsonl'
    
    with open(out_path, 'w', encoding='utf-8') as f:
        for item in training_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f'\nSaved {len(training_data)} examples to {out_path}')
    return len(training_data)

if __name__ == '__main__':
    persona = sys.argv[1] if len(sys.argv) > 1 else 'nihilist'
    print(f'API Key: {API_KEY[:20]}...')
    
    # Quick API test
    try:
        r = client.chat.completions.create(
            model='llama-3.3-70b-versatile',
            messages=[{'role': 'user', 'content': 'OK'}],
            max_tokens=5
        )
        print(f'API Test: {r.choices[0].message.content}')
    except Exception as e:
        print(f'API Error: {e}')
        sys.exit(1)
    
    generate_for_persona(persona)
    print('\nDone!')
