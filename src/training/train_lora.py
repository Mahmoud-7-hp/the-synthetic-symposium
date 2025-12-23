"""
LoRA Training Pipeline
======================
Unsloth-based training script for philosophical persona adapters.
Optimized for Tesla T4 (16GB VRAM) with 4-bit quantization.
"""

import os
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

# Unsloth imports (install with: pip install unsloth)
try:
    from unsloth import FastLanguageModel, is_bfloat16_supported
    UNSLOTH_AVAILABLE = True
except ImportError:
    UNSLOTH_AVAILABLE = False
    print("⚠️  Unsloth not available. Install with: pip install unsloth")

from datasets import load_dataset
from transformers import TrainingArguments
from trl import SFTTrainer

from src.data.persona_configs import get_persona, PersonaConfig


@dataclass
class TrainingConfig:
    """Configuration for LoRA training."""
    # Model
    base_model: str = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
    max_seq_length: int = 2048
    load_in_4bit: bool = True
    
    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    )
    
    # Training
    batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    num_epochs: int = 3
    warmup_steps: int = 10
    
    # Paths
    output_dir: str = "adapters"
    checkpoint_dir: str = "checkpoints"
    
    # Checkpointing
    save_steps: int = 100
    save_total_limit: int = 3


def format_training_example(
    instruction: str,
    output: str,
    persona: PersonaConfig
) -> str:
    """
    Format a training example using Llama 3.1 Instruct template.
    
    Args:
        instruction: User question
        output: Persona response
        persona: Persona configuration
        
    Returns:
        Formatted prompt string
    """
    return f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

{persona.system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>

{instruction}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

{output}<|eot_id|>"""


def load_training_data(
    data_path: str,
    persona: PersonaConfig
) -> list:
    """
    Load and format training data.
    
    Args:
        data_path: Path to JSONL training file
        persona: Persona configuration
        
    Returns:
        List of formatted training examples
    """
    examples = []
    
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            formatted = format_training_example(
                instruction=item["instruction"],
                output=item["output"],
                persona=persona
            )
            examples.append({"text": formatted})
    
    return examples


def train_lora_adapter(
    persona_id: str,
    data_path: str,
    config: Optional[TrainingConfig] = None,
    resume_from_checkpoint: bool = False
):
    """
    Train a LoRA adapter for a specific persona.
    
    Args:
        persona_id: Persona identifier
        data_path: Path to training data JSONL
        config: Training configuration
        resume_from_checkpoint: Whether to resume from last checkpoint
    """
    if not UNSLOTH_AVAILABLE:
        raise ImportError("Unsloth required for training. Install with: pip install unsloth")
    
    config = config or TrainingConfig()
    persona = get_persona(persona_id)
    
    print(f"\n{'='*60}")
    print(f"🎯 Training LoRA adapter for: {persona.name}")
    print(f"📊 Base model: {config.base_model}")
    print(f"📁 Data: {data_path}")
    print(f"💾 Output: {config.output_dir}/{persona_id}")
    print(f"{'='*60}\n")
    
    # Load base model (4-bit quantized)
    print("📥 Loading base model...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config.base_model,
        max_seq_length=config.max_seq_length,
        load_in_4bit=config.load_in_4bit,
        dtype=None,  # Auto-detect
    )
    
    # Add LoRA adapters
    print("🔧 Adding LoRA adapters...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=list(config.target_modules),
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    
    # Load and format training data
    print("📚 Loading training data...")
    training_examples = load_training_data(data_path, persona)
    
    # Convert to HuggingFace dataset
    from datasets import Dataset
    dataset = Dataset.from_list(training_examples)
    
    print(f"📊 Training examples: {len(dataset)}")
    
    # Output directories
    output_dir = Path(config.output_dir) / persona_id
    checkpoint_dir = Path(config.checkpoint_dir) / persona_id
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        warmup_steps=config.warmup_steps,
        num_train_epochs=config.num_epochs,
        learning_rate=config.learning_rate,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=10,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=42,
        save_strategy="steps",
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
    )
    
    # Create trainer
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=config.max_seq_length,
        args=training_args,
    )
    
    # Train!
    print("\n🚀 Starting training...")
    if resume_from_checkpoint:
        print("📂 Resuming from last checkpoint...")
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    
    # Save final adapter
    print(f"\n💾 Saving adapter to {output_dir}...")
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    
    # Save training info
    info = {
        "persona_id": persona_id,
        "persona_name": persona.name,
        "base_model": config.base_model,
        "lora_r": config.lora_r,
        "lora_alpha": config.lora_alpha,
        "training_examples": len(dataset),
        "epochs": config.num_epochs,
    }
    with open(output_dir / "training_info.json", "w") as f:
        json.dump(info, f, indent=2)
    
    print(f"\n✅ Training complete! Adapter saved to {output_dir}")
    
    return model, tokenizer


def train_all_adapters(
    data_dir: str = "data/datasets",
    config: Optional[TrainingConfig] = None
):
    """
    Train LoRA adapters for all personas.
    
    Args:
        data_dir: Directory containing training JSONL files
        config: Training configuration
    """
    from src.data.persona_configs import get_persona_ids
    
    config = config or TrainingConfig()
    data_dir = Path(data_dir)
    
    for persona_id in get_persona_ids():
        data_path = data_dir / f"{persona_id}_train.jsonl"
        
        if not data_path.exists():
            print(f"⚠️  Skipping {persona_id}: no training data at {data_path}")
            continue
        
        train_lora_adapter(
            persona_id=persona_id,
            data_path=str(data_path),
            config=config
        )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train LoRA adapters")
    parser.add_argument("--persona", type=str, help="Persona ID to train (or 'all')")
    parser.add_argument("--data", type=str, default="data/datasets", help="Data directory")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    
    args = parser.parse_args()
    
    if args.persona == "all":
        train_all_adapters(args.data)
    elif args.persona:
        data_path = f"{args.data}/{args.persona}_train.jsonl"
        train_lora_adapter(args.persona, data_path, resume_from_checkpoint=args.resume)
    else:
        print("Usage: python -m src.training.train_lora --persona nihilist")
        print("       python -m src.training.train_lora --persona all")
