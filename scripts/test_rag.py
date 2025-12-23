"""
RAG System Test - Semantic Search over Philosophical Corpus
============================================================
Tests the Retrieval-Augmented Generation system with the full
philosophical text corpus (1.7M words, 21 files).
"""
import sys
sys.path.insert(0, '.')

sys.stdout.reconfigure(encoding='utf-8')

print('='*60)
print(' RAG SYSTEM TEST')
print('='*60)

# Check raw data files
from pathlib import Path
raw_dir = Path('data/raw')
if not raw_dir.exists():
    print("ERROR: data/raw directory not found!")
    exit(1)

text_files = list(raw_dir.glob('*.txt'))
print(f"\nRaw text files: {len(text_files)}")

# Count by persona
personas = ['nihilist', 'spiritualist', 'conservative', 'liberal', 'optimist']
for p in personas:
    files = list(raw_dir.glob(f'{p}_*.txt'))
    total_words = 0
    for f in files:
        with open(f, 'r', encoding='utf-8') as file:
            total_words += len(file.read().split())
    print(f"  {p:15} {len(files):2} files, {total_words:,} words")

# Initialize RAG system
print("\n--- INITIALIZING RAG SYSTEM ---")
from src.engine.rag_system import PhilosophicalRAG

rag = PhilosophicalRAG(
    texts_dir='data/raw',
    embeddings_dir='data/embeddings',
    chunk_size=300,
    chunk_overlap=30
)

print("Loading embedding model (sentence-transformers)...")
print("This may take a moment on first run...")
success = rag.load(use_gpu=False)  # CPU mode, no GPU needed

if not success:
    print("ERROR: Failed to load RAG system!")
    exit(1)

print(f"RAG loaded! Total chunks: {len(rag.chunks)}")

# Test queries
print("\n--- TESTING RETRIEVAL ---")

test_queries = [
    ("What is the meaning of existence?", "nihilist"),
    ("How should society treat individual liberty?", "liberal"),
    ("What does tradition teach us?", "conservative"),
    ("How can we find inner peace?", "spiritualist"),
    ("Why should we have hope for the future?", "optimist"),
]

for query, persona in test_queries:
    print(f"\n[{persona.upper()}] Query: {query[:50]}...")
    results = rag.retrieve(query, persona_id=persona, top_k=2)
    
    for i, result in enumerate(results):
        score = result.get('score', 0)
        text = result.get('text', '')[:100]
        source = result.get('source', 'unknown')
        print(f"  [{i+1}] Score: {score:.3f} | {source}")
        print(f"      \"{text}...\"")

# Test grounded context
print("\n--- TESTING GROUNDED CONTEXT ---")

topic = "What is the purpose of human existence?"
for persona in ['nihilist', 'optimist']:
    print(f"\n[{persona.upper()}] Topic: {topic}")
    context = rag.get_grounded_context(topic, persona, top_k=2)
    print(f"Context length: {len(context)} chars")
    print(f"Preview: {context[:200]}...")

print("\n" + "="*60)
print(" RAG SYSTEM TEST COMPLETE!")
print("="*60)
