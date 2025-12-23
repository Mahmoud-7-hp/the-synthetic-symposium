"""
Data Cleanup Script
===================
Filters out short/low-quality examples while preserving good data.
"""
import sys
import json
import shutil
from pathlib import Path
from datetime import datetime

if sys.stdout:
    sys.stdout.reconfigure(encoding='utf-8')

# Minimum thresholds
MIN_INSTRUCTION_WORDS = 3
MIN_OUTPUT_WORDS = 10

def load_examples(path):
    """Load examples from JSONL file."""
    examples = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                examples.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                pass
    return examples

def save_examples(examples, path):
    """Save examples to JSONL file."""
    with open(path, 'w', encoding='utf-8') as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + '\n')

def is_valid_example(example):
    """Check if example meets quality thresholds."""
    instruction = example.get('instruction', '').strip()
    output = example.get('output', '').strip()
    
    # Check not empty
    if not instruction or not output:
        return False, "empty"
    
    # Check minimum length
    instr_words = len(instruction.split())
    output_words = len(output.split())
    
    if instr_words < MIN_INSTRUCTION_WORDS:
        return False, f"short_instruction ({instr_words} words)"
    
    if output_words < MIN_OUTPUT_WORDS:
        return False, f"short_output ({output_words} words)"
    
    return True, "ok"

def cleanup_persona(persona_id):
    """Clean up data for a single persona."""
    path = Path(f"data/datasets/{persona_id}_train.jsonl")
    
    if not path.exists():
        return None
    
    # Backup original
    backup_path = path.with_suffix('.jsonl.backup')
    shutil.copy(path, backup_path)
    
    # Load and filter
    examples = load_examples(path)
    original_count = len(examples)
    
    valid_examples = []
    removed = []
    
    for ex in examples:
        is_valid, reason = is_valid_example(ex)
        if is_valid:
            valid_examples.append(ex)
        else:
            removed.append((ex.get('instruction', '')[:50], reason))
    
    # Save cleaned data
    save_examples(valid_examples, path)
    
    return {
        'persona': persona_id,
        'original': original_count,
        'cleaned': len(valid_examples),
        'removed': len(removed),
        'removed_details': removed
    }

def main():
    print("="*60)
    print(" DATA CLEANUP")
    print("="*60)
    print(f"\nFiltering criteria:")
    print(f"  - Minimum instruction words: {MIN_INSTRUCTION_WORDS}")
    print(f"  - Minimum output words: {MIN_OUTPUT_WORDS}")
    print(f"  - Keeping duplicate instructions (varied responses)")
    
    personas = ['nihilist', 'liberal', 'spiritualist', 'conservative', 'optimist']
    
    results = []
    for persona_id in personas:
        result = cleanup_persona(persona_id)
        if result:
            results.append(result)
            print(f"\n{persona_id.upper()}:")
            print(f"  Original: {result['original']}")
            print(f"  Cleaned:  {result['cleaned']}")
            print(f"  Removed:  {result['removed']}")
            
            if result['removed_details']:
                print(f"  Removed examples:")
                for instr, reason in result['removed_details'][:5]:
                    print(f"    - \"{instr}...\" ({reason})")
                if len(result['removed_details']) > 5:
                    print(f"    ... and {len(result['removed_details']) - 5} more")
    
    # Summary
    print("\n" + "="*60)
    print(" SUMMARY")
    print("="*60)
    
    total_original = sum(r['original'] for r in results)
    total_cleaned = sum(r['cleaned'] for r in results)
    total_removed = sum(r['removed'] for r in results)
    
    print(f"\n  Total original: {total_original}")
    print(f"  Total cleaned:  {total_cleaned}")
    print(f"  Total removed:  {total_removed}")
    print(f"\n  Backups saved as *.jsonl.backup")
    
    print("\n  Final counts:")
    for r in results:
        bar = '█' * (r['cleaned'] // 10)
        print(f"    {r['persona']:15} {r['cleaned']:4} {bar}")


if __name__ == "__main__":
    main()
