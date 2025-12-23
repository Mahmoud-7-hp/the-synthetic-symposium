"""
Comprehensive project health check.
Verifies all code, data, and configurations are in order.
"""
import sys
import json
from pathlib import Path
from datetime import datetime

if sys.stdout:
    sys.stdout.reconfigure(encoding='utf-8')

def section(title):
    print(f"\n{'='*60}")
    print(f" {title}")
    print('='*60)

def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    symbol = "[OK]" if condition else "[X]"
    print(f"  {symbol} {name}" + (f" - {detail}" if detail else ""))
    return condition

def run_checks():
    results = {"passed": 0, "failed": 0, "warnings": 0}
    
    section("1. PROJECT STRUCTURE")
    
    # Check essential directories
    dirs = [
        "src", "src/data", "src/engine", "src/training",
        "data", "data/raw", "data/datasets",
        "adapters", "scripts", "tests", "notebooks", "frontend"
    ]
    for d in dirs:
        exists = Path(d).exists()
        if check(f"Directory: {d}", exists):
            results["passed"] += 1
        else:
            results["failed"] += 1
    
    section("2. SOURCE CODE MODULES")
    
    # Test all imports
    modules = [
        ("src.data.persona_configs", "Persona Configs"),
        ("src.data.gutenberg_downloader", "Gutenberg Downloader"),
        ("src.data.synthetic_generator", "Synthetic Generator"),
        ("src.engine.model_loader", "Model Loader"),
        ("src.engine.rag_system", "RAG System"),
        ("src.engine.debate_orchestrator", "Debate Orchestrator"),
    ]
    
    for module, name in modules:
        try:
            __import__(module)
            if check(name, True):
                results["passed"] += 1
        except Exception as e:
            if check(name, False, str(e)[:40]):
                results["failed"] += 1
            else:
                results["failed"] += 1
    
    section("3. PERSONA CONFIGURATIONS")
    
    try:
        from src.data.persona_configs import get_all_personas, get_persona
        personas = get_all_personas()
        
        if check(f"Personas defined: {len(personas)}", len(personas) == 5):
            results["passed"] += 1
        else:
            results["failed"] += 1
        
        for p in personas:
            has_system = bool(p.system_prompt)
            has_books = len(p.gutenberg_ids) > 0
            if check(f"  {p.id}: system_prompt={has_system}, books={len(p.gutenberg_ids)}", 
                    has_system and has_books):
                results["passed"] += 1
            else:
                results["failed"] += 1
    except Exception as e:
        check("Persona configs", False, str(e))
        results["failed"] += 1
    
    section("4. RAW SOURCE DATA")
    
    raw_dir = Path("data/raw")
    raw_files = list(raw_dir.glob("*.txt"))
    
    if check(f"Raw text files: {len(raw_files)}", len(raw_files) >= 15):
        results["passed"] += 1
    else:
        results["warnings"] += 1
    
    # Check per persona
    persona_ids = ["nihilist", "spiritualist", "conservative", "liberal", "optimist"]
    total_words = 0
    
    for pid in persona_ids:
        files = list(raw_dir.glob(f"{pid}_*.txt"))
        words = 0
        for f in files:
            with open(f, 'r', encoding='utf-8') as file:
                words += len(file.read().split())
        total_words += words
        
        if check(f"  {pid}: {len(files)} files, {words:,} words", len(files) > 0 and words > 10000):
            results["passed"] += 1
        else:
            results["warnings"] += 1
    
    print(f"\n  Total raw data: {total_words:,} words")
    
    section("5. SYNTHETIC TRAINING DATA")
    
    datasets_dir = Path("data/datasets")
    
    for pid in persona_ids:
        jsonl_file = datasets_dir / f"{pid}_train.jsonl"
        if jsonl_file.exists():
            with open(jsonl_file, 'r', encoding='utf-8') as f:
                count = sum(1 for _ in f)
            
            status = "good" if count >= 100 else "low" if count > 0 else "empty"
            if check(f"  {pid}_train.jsonl: {count} examples ({status})", count > 0):
                results["passed"] += 1
            else:
                results["warnings"] += 1
        else:
            check(f"  {pid}_train.jsonl", False, "NOT FOUND")
            results["warnings"] += 1
    
    section("6. TRAINED ADAPTERS")
    
    adapters_dir = Path("adapters")
    
    for pid in persona_ids:
        adapter_path = adapters_dir / pid
        if adapter_path.exists():
            files = list(adapter_path.glob("*"))
            has_model = any("adapter_model" in f.name for f in files)
            has_config = any("adapter_config" in f.name for f in files)
            
            total_size = sum(f.stat().st_size for f in files if f.is_file()) / (1024*1024)
            
            if check(f"  {pid}: {len(files)} files, {total_size:.1f}MB", 
                    has_model and has_config):
                results["passed"] += 1
            else:
                results["warnings"] += 1
        else:
            check(f"  {pid}", False, "NOT TRAINED")
            results["warnings"] += 1
    
    section("7. COMPONENT FUNCTIONALITY")
    
    # Test RAG mock
    try:
        from src.engine.rag_system import MockRAG
        rag = MockRAG()
        context = rag.get_grounded_context("test", "nihilist")
        if check("MockRAG grounding", True):
            results["passed"] += 1
        else:
            results["failed"] += 1
    except Exception as e:
        check("MockRAG", False, str(e)[:40])
        results["failed"] += 1
    
    # Test debate orchestrator
    try:
        from src.engine.debate_orchestrator import MockDebateOrchestrator
        orch = MockDebateOrchestrator()
        
        # Standard debate
        result = orch.run_debate("Test topic", ["nihilist", "optimist"], num_rounds=1)
        if check("Standard debate", len(result.turns) == 2):
            results["passed"] += 1
        else:
            results["failed"] += 1
        
        # Cross-examination debate
        result = orch.run_debate("Test", ["nihilist", "optimist"], use_cross_examination=True)
        phases = set(t.phase for t in result.turns)
        if check("Cross-examination debate", len(phases) == 4):
            results["passed"] += 1
        else:
            results["failed"] += 1
    except Exception as e:
        check("DebateOrchestrator", False, str(e)[:40])
        results["failed"] += 1
    
    section("8. CONFIGURATION FILES")
    
    configs = [
        ("requirements.txt", True),
        (".gitignore", True),
        (".env.example", True),
        ("README.md", True),
    ]
    
    for filename, required in configs:
        exists = Path(filename).exists()
        if check(filename, exists or not required):
            results["passed"] += 1
        else:
            results["failed"] += 1
    
    # Check requirements for key dependencies
    req_file = Path("requirements.txt")
    if req_file.exists():
        content = req_file.read_text()
        deps = ["torch", "transformers", "streamlit", "sentence-transformers"]
        for dep in deps:
            if check(f"  Dep: {dep}", dep in content):
                results["passed"] += 1
            else:
                results["failed"] += 1
    
    section("9. SCRIPTS")
    
    scripts = [
        "scripts/generate_data.py",
        "scripts/append_data.py",
        "scripts/generate_single_persona.py",
        "scripts/audit.py",
        "scripts/health_check.py",
    ]
    
    for script in scripts:
        if check(script, Path(script).exists()):
            results["passed"] += 1
        else:
            results["warnings"] += 1
    
    section("SUMMARY")
    
    total = results["passed"] + results["failed"] + results["warnings"]
    print(f"\n  Passed:   {results['passed']}")
    print(f"  Failed:   {results['failed']}")
    print(f"  Warnings: {results['warnings']}")
    print(f"  Total:    {total}")
    
    if results["failed"] == 0:
        print("\n  STATUS: ALL CORE CHECKS PASSED")
    else:
        print(f"\n  STATUS: {results['failed']} FAILURES NEED ATTENTION")
    
    return results


if __name__ == "__main__":
    print(f"Project Health Check - {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    run_checks()
