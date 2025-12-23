"""
Data Quality Audit
==================
Checks training data for duplicates, gibberish, and quality issues.
"""
import sys
import json
import re
from pathlib import Path
from collections import Counter

if sys.stdout:
    sys.stdout.reconfigure(encoding='utf-8')

def section(title):
    print(f"\n{'='*60}")
    print(f" {title}")
    print('='*60)

def load_examples(persona_id):
    """Load examples for a persona."""
    path = Path(f"data/datasets/{persona_id}_train.jsonl")
    if not path.exists():
        return []
    
    examples = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                examples.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                pass
    return examples

def check_duplicates(examples):
    """Find exact and near duplicates."""
    instructions = [e.get('instruction', '') for e in examples]
    outputs = [e.get('output', '') for e in examples]
    
    # Exact duplicates
    instr_counts = Counter(instructions)
    output_counts = Counter(outputs)
    
    exact_instr_dups = sum(1 for v in instr_counts.values() if v > 1)
    exact_output_dups = sum(1 for v in output_counts.values() if v > 1)
    
    return exact_instr_dups, exact_output_dups

def check_gibberish(examples):
    """Detect potential gibberish or malformed content."""
    issues = []
    
    for i, ex in enumerate(examples):
        instruction = ex.get('instruction', '')
        output = ex.get('output', '')
        
        # Check for empty content
        if not instruction.strip():
            issues.append((i, "empty_instruction"))
        if not output.strip():
            issues.append((i, "empty_output"))
        
        # Check for very short content
        if len(instruction.split()) < 3:
            issues.append((i, "very_short_instruction"))
        if len(output.split()) < 5:
            issues.append((i, "very_short_output"))
        
        # Check for excessive special characters (possible encoding issues)
        special_ratio_instr = len(re.findall(r'[^\w\s\.,!?\'"()-]', instruction)) / max(len(instruction), 1)
        special_ratio_output = len(re.findall(r'[^\w\s\.,!?\'"()-]', output)) / max(len(output), 1)
        
        if special_ratio_instr > 0.1:
            issues.append((i, "high_special_chars_instruction"))
        if special_ratio_output > 0.1:
            issues.append((i, "high_special_chars_output"))
        
        # Check for repeated characters (gibberish indicator)
        if re.search(r'(.)\1{5,}', instruction):
            issues.append((i, "repeated_chars_instruction"))
        if re.search(r'(.)\1{5,}', output):
            issues.append((i, "repeated_chars_output"))
        
        # Check for non-English (excessive non-ASCII)
        non_ascii_instr = len([c for c in instruction if ord(c) > 127]) / max(len(instruction), 1)
        non_ascii_output = len([c for c in output if ord(c) > 127]) / max(len(output), 1)
        
        if non_ascii_instr > 0.3:
            issues.append((i, "high_non_ascii_instruction"))
        if non_ascii_output > 0.3:
            issues.append((i, "high_non_ascii_output"))
    
    return issues

def check_length_distribution(examples):
    """Analyze length distribution."""
    instr_lens = [len(e.get('instruction', '').split()) for e in examples]
    output_lens = [len(e.get('output', '').split()) for e in examples]
    
    return {
        'instruction': {
            'min': min(instr_lens) if instr_lens else 0,
            'max': max(instr_lens) if instr_lens else 0,
            'avg': sum(instr_lens) / len(instr_lens) if instr_lens else 0,
        },
        'output': {
            'min': min(output_lens) if output_lens else 0,
            'max': max(output_lens) if output_lens else 0,
            'avg': sum(output_lens) / len(output_lens) if output_lens else 0,
        }
    }

def sample_examples(examples, n=3):
    """Get random sample of examples."""
    import random
    if len(examples) <= n:
        return examples
    return random.sample(examples, n)

def run_audit():
    personas = ['nihilist', 'liberal', 'spiritualist', 'conservative', 'optimist']
    
    section("DATA QUALITY AUDIT")
    print(f"Checking {len(personas)} persona datasets...")
    
    total_issues = 0
    total_examples = 0
    
    for persona_id in personas:
        section(f"{persona_id.upper()}")
        
        examples = load_examples(persona_id)
        count = len(examples)
        total_examples += count
        
        if count == 0:
            print(f"  No data found")
            continue
        
        print(f"  Total examples: {count}")
        
        # Check duplicates
        instr_dups, output_dups = check_duplicates(examples)
        print(f"\n  Duplicates:")
        print(f"    Duplicate instructions: {instr_dups}")
        print(f"    Duplicate outputs: {output_dups}")
        
        if instr_dups > 0 or output_dups > 0:
            total_issues += instr_dups + output_dups
        
        # Check gibberish
        issues = check_gibberish(examples)
        issue_types = Counter([i[1] for i in issues])
        
        print(f"\n  Quality issues:")
        if issue_types:
            for issue_type, count in issue_types.items():
                print(f"    {issue_type}: {count}")
                total_issues += count
        else:
            print(f"    None found [OK]")
        
        # Length distribution
        lengths = check_length_distribution(examples)
        print(f"\n  Length (words):")
        print(f"    Instructions: min={lengths['instruction']['min']}, max={lengths['instruction']['max']}, avg={lengths['instruction']['avg']:.1f}")
        print(f"    Outputs: min={lengths['output']['min']}, max={lengths['output']['max']}, avg={lengths['output']['avg']:.1f}")
        
        # Sample examples
        print(f"\n  Sample examples:")
        samples = sample_examples(examples, 2)
        for j, s in enumerate(samples, 1):
            instr = s.get('instruction', '')[:60] + "..." if len(s.get('instruction', '')) > 60 else s.get('instruction', '')
            output = s.get('output', '')[:80] + "..." if len(s.get('output', '')) > 80 else s.get('output', '')
            print(f"    [{j}] Q: {instr}")
            print(f"        A: {output}")
    
    # Summary
    section("SUMMARY")
    print(f"\n  Total examples checked: {total_examples}")
    print(f"  Total issues found: {total_issues}")
    
    if total_issues == 0:
        print(f"\n  STATUS: ALL DATA CLEAN")
    elif total_issues < 10:
        print(f"\n  STATUS: MINOR ISSUES (acceptable)")
    else:
        print(f"\n  STATUS: NEEDS ATTENTION")
    
    # Balance check
    print(f"\n  Balance check:")
    for persona_id in personas:
        examples = load_examples(persona_id)
        count = len(examples)
        if count > 0:
            bar = '█' * (count // 10)
            print(f"    {persona_id:15} {count:4} {bar}")


if __name__ == "__main__":
    run_audit()
