"""
Performance audit script for The Synthetic Symposium
"""
import sys
import json
from pathlib import Path

if sys.stdout:
    sys.stdout.reconfigure(encoding='utf-8')

def run_audit():
    print("=" * 60)
    print("THE SYNTHETIC SYMPOSIUM - PERFORMANCE AUDIT")
    print("=" * 60)
    
    # 1. Raw Data Status
    print("\n[1] RAW SOURCE DATA")
    print("-" * 40)
    
    raw_dir = Path("data/raw")
    raw_files = list(raw_dir.glob("*.txt"))
    
    total_words = 0
    persona_stats = {}
    
    for f in raw_files:
        persona = f.stem.split("_")[0]
        with open(f, "r", encoding="utf-8") as file:
            words = len(file.read().split())
        total_words += words
        
        if persona not in persona_stats:
            persona_stats[persona] = {"files": 0, "words": 0}
        persona_stats[persona]["files"] += 1
        persona_stats[persona]["words"] += words
    
    print(f"Total files: {len(raw_files)}")
    print(f"Total words: {total_words:,}")
    print("\nPer Persona:")
    for p, s in sorted(persona_stats.items()):
        chunks = s["words"] // 900
        print(f"  {p:15} | {s['files']:2} books | {s['words']:7,} words | ~{chunks:3} chunks")
    
    # 2. Synthetic Data Status
    print("\n[2] SYNTHETIC TRAINING DATA")
    print("-" * 40)
    
    datasets_dir = Path("data/datasets")
    total_examples = 0
    
    if datasets_dir.exists():
        for f in sorted(datasets_dir.glob("*.jsonl")):
            lines = sum(1 for _ in open(f, "r", encoding="utf-8"))
            total_examples += lines
            status = "OK" if lines >= 200 else "INCOMPLETE"
            print(f"  {f.stem:25} | {lines:4} examples | {status}")
    else:
        print("  No datasets directory found")
    
    print(f"\nTotal examples: {total_examples}")
    print(f"Target: ~1,250 (250 per persona)")
    
    # 3. Sample Data Quality
    print("\n[3] DATA QUALITY SAMPLES")  
    print("-" * 40)
    
    if datasets_dir.exists():
        for f in sorted(datasets_dir.glob("*.jsonl")):
            try:
                with open(f, "r", encoding="utf-8") as file:
                    first_line = file.readline().strip()
                    if first_line:
                        example = json.loads(first_line)
                        instr = example.get("instruction", "")[:50]
                        out_words = len(example.get("output", "").split())
                        print(f"\n  {f.stem}:")
                        print(f"    Q: {instr}...")
                        print(f"    A: [{out_words} words]")
            except Exception as e:
                print(f"  {f.stem}: Error - {e}")
    
    # 4. Module Status
    print("\n[4] MODULE STATUS")
    print("-" * 40)
    
    modules = [
        ("src.data.persona_configs", "Persona Configs"),
        ("src.data.gutenberg_downloader", "Gutenberg Downloader"),  
        ("src.data.synthetic_generator", "Synthetic Generator"),
        ("src.engine.model_loader", "Model Loader"),
        ("src.engine.rag_system", "RAG System"),
        ("src.engine.debate_orchestrator", "Debate Orchestrator"),
    ]
    
    passed = 0
    for module, name in modules:
        try:
            __import__(module)
            print(f"  [PASS] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {str(e)[:30]}")
    
    print(f"\nModules: {passed}/{len(modules)} passing")
    
    # 5. Summary
    print("\n" + "=" * 60)
    print("AUDIT SUMMARY")
    print("=" * 60)
    
    issues = []
    if total_examples < 100:
        issues.append("Synthetic data generation incomplete")
    if passed < len(modules):
        issues.append("Some modules failing to import")
    
    if not issues:
        print("Status: READY FOR TRAINING (pending data generation)")
    else:
        print("Status: ISSUES FOUND")
        for issue in issues:
            print(f"  - {issue}")
    
    print("\nNext Steps:")
    print("  1. Complete synthetic data generation (~2.5 hrs)")
    print("  2. Upload to Colab for LoRA training")
    print("  3. Train adapters (2-3 hrs per persona)")


if __name__ == "__main__":
    run_audit()
