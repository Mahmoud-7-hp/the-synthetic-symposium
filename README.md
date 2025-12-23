# The Synthetic Symposium
## Eco-SOTA Multi-Agent Philosophical Debate System

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![GPU: T4](https://img.shields.io/badge/GPU-T4%20(16GB)-green.svg)](https://www.nvidia.com/en-us/data-center/tesla-t4/)

**Memory-optimized AI debate system with 5 distinct philosophical personas, RAG grounding, and LoRA adapter hot-swapping for Tesla T4 GPUs.**

---

## 🏗️ Architecture

```mermaid
flowchart TB
    subgraph Data["📚 Data Pipeline"]
        GT[Gutenberg Texts<br/>1.7M words] --> SG[Synthetic Generator<br/>Groq API]
        SG --> TD[Training Data<br/>935 examples]
    end
    
    subgraph Training["🎓 Training (Colab/Kaggle)"]
        TD --> LORA[LoRA Fine-tuning<br/>Unsloth + QLoRA]
        LORA --> AD[5 Adapters<br/>~176MB each]
    end
    
    subgraph RAG["🔍 RAG System"]
        GT --> EMB[Sentence Embeddings<br/>6,096 chunks]
        EMB --> RET[Semantic Retrieval]
    end
    
    subgraph Inference["🎭 Debate Engine"]
        BM[Base Model<br/>Llama 3.1 8B 4-bit] --> HS[Hot-Swap<br/>Adapters]
        AD --> HS
        RET --> CTX[Grounded Context]
        CTX --> HS
        HS --> RESP[Persona Response]
    end
    
    subgraph Output["📊 Output"]
        RESP --> UI[Streamlit UI]
        RESP --> JSON[Transcript JSON]
    end
```

---

## 📊 Results

### Debate Quality (Full RAG-Grounded 4-Phase Test)

| Metric | Score |
|--------|-------|
| **Overall Quality** | **97.5%** |
| Opening Statements | 100% (50/50) |
| Cross-Examination | 98% (49/50) |
| Rebuttals | 96% (48/50) |
| Closing Statements | 96% (48/50) |

### Performance Benchmarks

| Metric | Achieved | Target |
|--------|----------|--------|
| GPU Memory | **7.22 GB** | <12 GB ✅ |
| RAG Chunks | 6,096 | - |
| Adapter Swap | ~50ms | <100ms ✅ |
| Response Latency | ~3-4s | <5s ✅ |

### Persona Voice Distinctiveness

| Persona | Consistency | Key Vocabulary |
|---------|-------------|----------------|
| 🌑 Nihilist | 100% | meaningless, futility, indifferent |
| 🌿 Liberal | 100% | liberty, freedom, individual rights |
| 🧘 Spiritualist | 100% | harmony, interconnectedness, balance |
| 🏛️ Conservative | 85% | tradition, stability, established order |
| ☀️ Optimist | 100% | progress, hope, improvement |

---

## 🚀 Quick Start

### 1. Setup Environment
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# .\\venv\\Scripts\\Activate.ps1  # Windows

pip install -r requirements.txt
```

### 2. Configure API Keys
```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
# Get one free at: https://console.groq.com
```

### 3. Generate Training Data
```bash
python -m src.data.gutenberg_downloader
python -m src.data.synthetic_generator
```

### 4. Train LoRA Adapters
Upload `notebooks/train_adapter.ipynb` to Google Colab (T4 GPU).

### 5. Run a Debate
```bash
python -c "from src.engine import create_orchestrator; o = create_orchestrator(); o.run_debate('Is AI conscious?', ['nihilist', 'optimist'])"
```

### 6. Launch UI
```bash
streamlit run frontend/streamlit_app.py
```

---

## 📁 Project Structure

```
the-synthetic-symposium/
├── src/
│   ├── data/                 # Data pipeline
│   │   ├── persona_configs.py
│   │   ├── gutenberg_downloader.py
│   │   └── synthetic_generator.py
│   ├── training/             # LoRA training
│   │   └── train_lora.py
│   └── engine/               # Debate engine
│       ├── model_loader.py       # Adapter hot-swapping
│       ├── rag_system.py         # Semantic search
│       └── debate_orchestrator.py
├── frontend/
│   └── streamlit_app.py      # Playback UI
├── notebooks/                # Colab/Kaggle training
├── scripts/                  # Utility scripts
└── tests/                    # Unit tests
```

---

## 🎭 Personas

| Persona | Philosophy | Source Texts |
|---------|------------|--------------|
| 🌑 Nihilist | Nietzsche, Schopenhauer | Thus Spoke Zarathustra, Will to Power |
| 🧘 Spiritualist | Eastern Philosophy | Tao Te Ching, Bhagavad Gita, Upanishads |
| 🏛️ Conservative | Edmund Burke | Reflections on the Revolution in France |
| 🌿 Liberal | J.S. Mill, Locke | On Liberty, Two Treatises |
| ☀️ Optimist | H.G. Wells, Utopians | A Modern Utopia |

---

## 💾 Memory Budget

| Component | VRAM |
|-----------|------|
| Base model (4-bit quantized) | ~5.8 GB |
| Active LoRA adapter | ~100 MB |
| KV cache | ~1 GB |
| RAG embeddings | CPU |
| **Peak Total** | **~7.2 GB** |

---

## 🔧 Key Technologies

- **[Unsloth](https://github.com/unslothai/unsloth)** - 2x faster LoRA training
- **[Llama 3.1 8B](https://huggingface.co/meta-llama)** - Base model (4-bit quantized)
- **[Sentence Transformers](https://www.sbert.net/)** - RAG embeddings
- **[Groq API](https://console.groq.com)** - Synthetic data generation
- **[Streamlit](https://streamlit.io)** - Interactive UI

---

## 📜 License

MIT License - See [LICENSE](LICENSE) for details.
