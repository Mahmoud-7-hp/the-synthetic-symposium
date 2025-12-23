"""
Append more synthetic data to existing persona dataset.
Usage: python scripts/append_data.py nihilist [max_examples]
Example: python scripts/append_data.py nihilist 185 (stops at 185 total)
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

# Load API key from environment variable
API_KEY = os.environ.get('GROQ_API_KEY', '')
if not API_KEY:
    print("ERROR: GROQ_API_KEY environment variable not set!")
    print("Set it with: $env:GROQ_API_KEY='your-key-here'")
    sys.exit(1)
client = Groq(api_key=API_KEY)

PERSONAS = {
    'nihilist': 'The Nihilist, influenced by Nietzsche. Reject inherent meaning. Be provocative. 2-3 sentences.',
    'spiritualist': 'The Spiritualist, drawing from Tao Te Ching. Embrace interconnection. Be serene. 2-3 sentences.',
    'conservative': 'The Conservative, influenced by Burke. Value tradition. Be measured. 2-3 sentences.',
    'liberal': 'The Liberal, influenced by Mill. Champion liberty. Be principled. 2-3 sentences.',
    'optimist': 'The Optimist. Believe in progress. Be inspiring. 2-3 sentences.'
}

def append_data(persona_id, max_examples=None):
    print(f'API Key: {API_KEY[:20]}...')
    if max_examples:
        print(f'Hard limit: {max_examples} examples')
    
    # Test API
    try:
        r = client.chat.completions.create(
            model='llama-3.3-70b-versatile',
            messages=[{'role': 'user', 'content': 'OK'}],
            max_tokens=5
        )
        print('API Test: OK')
    except Exception as e:
        print(f'API Error: {e}')
        return
    
    # Load existing data
    data_file = Path(f'data/datasets/{persona_id}_train.jsonl')
    existing = []
    if data_file.exists():
        with open(data_file, 'r', encoding='utf-8') as f:
            existing = [json.loads(line) for line in f]
    print(f'Existing examples: {len(existing)}')
    
    # Check if already at limit
    if max_examples and len(existing) >= max_examples:
        print(f'Already at limit ({len(existing)} >= {max_examples}). Nothing to do.')
        return
    
    # Get chunks
    chunks = []
    for f in Path('data/raw').glob(f'{persona_id}_*.txt'):
        with open(f, 'r', encoding='utf-8') as file:
            words = file.read().split()
            for i in range(0, len(words), 900):
                chunk = ' '.join(words[i:i+1000])
                if len(chunk) > 500:
                    chunks.append(chunk)
    
    random.shuffle(chunks)
    chunks = chunks[:50]
    print(f'Processing {len(chunks)} chunks')
    
    # Generate new data
    new_data = []
    persona_desc = PERSONAS.get(persona_id, 'A philosophical AI.')
    
    for i, chunk in enumerate(chunks):
        prompt = f'''Generate 5 Q&A pairs where a philosophical AI answers modern questions.
PERSONA: {persona_desc}
SOURCE: """{chunk[:1500]}"""
Return ONLY valid JSON: [{{"instruction": "Q", "output": "A"}}]'''
        
        try:
            r = client.chat.completions.create(
                model='llama-3.3-70b-versatile',
                messages=[{'role': 'user', 'content': prompt}],
                temperature=0.8,
                max_tokens=1500,
                response_format={'type': 'json_object'}
            )
            data = json.loads(r.choices[0].message.content)
            pairs = data if isinstance(data, list) else data.get('pairs', data.get('examples', []))
            for p in pairs:
                if 'instruction' in p and 'output' in p:
                    new_data.append({
                        'instruction': p['instruction'],
                        'output': p['output'],
                        'persona_id': persona_id
                    })
                    # Check hard limit
                    if max_examples and (len(existing) + len(new_data)) >= max_examples:
                        break
        except Exception as e:
            print(f'  [{i+1}] Error: {str(e)[:40]}')
        
        current_total = len(existing) + len(new_data)
        print(f'  [{i+1}/50] New: {len(new_data)} | Total: {current_total}')
        
        # Stop if limit reached
        if max_examples and current_total >= max_examples:
            print(f'\nReached limit of {max_examples}. Stopping.')
            break
        
        time.sleep(2.5)
    
    # Save combined data (respecting limit)
    all_data = existing + new_data
    if max_examples:
        all_data = all_data[:max_examples]  # Hard cap
    with open(data_file, 'w', encoding='utf-8') as f:
        for item in all_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f'\nSaved {len(all_data)} total examples ({len(new_data)} new)')


if __name__ == '__main__':
    persona = sys.argv[1] if len(sys.argv) > 1 else 'nihilist'
    max_ex = int(sys.argv[2]) if len(sys.argv) > 2 else None
    append_data(persona, max_ex)
