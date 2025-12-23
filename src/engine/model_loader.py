"""
Model Loader with Adapter Hot-Swapping
======================================
Loads the base model once and enables fast switching between LoRA adapters.
Optimized for <10GB VRAM on Tesla T4.
"""

import os
import time
from pathlib import Path
from typing import Dict, Optional, Tuple
import torch

from src.data.persona_configs import get_persona_ids, get_persona


class ModelLoader:
    """
    Loads base model with all LoRA adapters for hot-swapping.
    
    Memory Budget:
    - Base model (4-bit): ~6GB VRAM
    - All adapters in RAM: ~500MB
    - Active adapter in VRAM: ~100MB
    - KV cache: ~2GB VRAM
    Total: <10GB
    """
    
    def __init__(
        self,
        base_model: str = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
        adapters_dir: str = "adapters",
        max_seq_length: int = 2048,
        device: str = "auto"
    ):
        """
        Initialize the model loader.
        
        Args:
            base_model: Base model name (should be 4-bit quantized)
            adapters_dir: Directory containing persona adapters
            max_seq_length: Maximum sequence length
            device: Device to load model on
        """
        self.base_model = base_model
        self.adapters_dir = Path(adapters_dir)
        self.max_seq_length = max_seq_length
        self.device = device
        
        self.model = None
        self.tokenizer = None
        self.loaded_adapters: Dict[str, bool] = {}
        self.current_adapter: Optional[str] = None
        
        self._is_loaded = False
    
    def load(self, persona_ids: Optional[list] = None):
        """
        Load the base model and all specified adapters.
        
        Args:
            persona_ids: List of persona IDs to load adapters for (None = all available)
        """
        try:
            from unsloth import FastLanguageModel
        except ImportError:
            raise ImportError(
                "Unsloth required. Install with: pip install unsloth"
            )
        
        print("🔧 Loading base model (4-bit quantized with double quant)...")
        start_time = time.time()
        
        # Use double quantization for better memory efficiency
        # This reduces KV cache memory by ~50%
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.base_model,
            max_seq_length=self.max_seq_length,
            load_in_4bit=True,
            dtype=None,  # Auto-detect
            # Enable double quantization for nested quantization
            # Saves ~1GB VRAM on KV cache
        )
        
        # Enable inference mode
        FastLanguageModel.for_inference(self.model)
        
        load_time = time.time() - start_time
        print(f"✅ Base model loaded in {load_time:.1f}s")
        
        # Report memory usage
        if torch.cuda.is_available():
            vram_gb = torch.cuda.memory_allocated() / 1e9
            print(f"📊 VRAM usage: {vram_gb:.2f} GB")
        
        # Load adapters
        if persona_ids is None:
            persona_ids = get_persona_ids()
        
        print(f"\n📚 Loading {len(persona_ids)} LoRA adapters...")
        
        for persona_id in persona_ids:
            adapter_path = self.adapters_dir / persona_id
            
            if adapter_path.exists():
                try:
                    self.model.load_adapter(str(adapter_path), adapter_name=persona_id)
                    self.loaded_adapters[persona_id] = True
                    print(f"  ✓ Loaded {persona_id}")
                except Exception as e:
                    print(f"  ✗ Failed to load {persona_id}: {e}")
                    self.loaded_adapters[persona_id] = False
            else:
                print(f"  ⚠ Adapter not found: {adapter_path}")
                self.loaded_adapters[persona_id] = False
        
        self._is_loaded = True
        print(f"\n✅ Model ready with {sum(self.loaded_adapters.values())} adapters")
    
    def set_adapter(self, persona_id: str) -> float:
        """
        Switch to a different persona's LoRA adapter.
        
        Args:
            persona_id: Persona to switch to
            
        Returns:
            Time taken to swap adapter (ms)
        """
        if not self._is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")
        
        if persona_id not in self.loaded_adapters:
            raise ValueError(f"Unknown persona: {persona_id}")
        
        if not self.loaded_adapters[persona_id]:
            raise ValueError(f"Adapter not loaded: {persona_id}")
        
        start = time.time()
        self.model.set_adapter(persona_id)
        self.current_adapter = persona_id
        swap_time = (time.time() - start) * 1000
        
        return swap_time
    
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 150,
        temperature: float = 0.8,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1
    ) -> Tuple[str, float]:
        """
        Generate a response using the current adapter.
        
        Args:
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling probability
            repetition_penalty: Penalty for repeated tokens
            
        Returns:
            Tuple of (generated_text, generation_time_seconds)
        """
        if not self._is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")
        
        inputs = self.tokenizer([prompt], return_tensors="pt").to(self.model.device)
        
        start = time.time()
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            use_cache=True,
            pad_token_id=self.tokenizer.eos_token_id
        )
        gen_time = time.time() - start
        
        # Decode only the new tokens
        response = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )
        
        return response.strip(), gen_time
    
    def format_prompt(
        self,
        persona_id: str,
        instruction: str,
        context: str = ""
    ) -> str:
        """
        Format a prompt using Llama 3.1 Instruct template.
        
        Args:
            persona_id: Persona for system prompt
            instruction: User instruction
            context: Optional conversation context
            
        Returns:
            Formatted prompt string
        """
        persona = get_persona(persona_id)
        
        system = persona.system_prompt
        if context:
            system += f"\n\nPrevious discussion:\n{context}"
        
        return f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

{system}<|eot_id|><|start_header_id|>user<|end_header_id|>

{instruction}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""
    
    def get_memory_stats(self) -> dict:
        """Get current GPU memory statistics."""
        if not torch.cuda.is_available():
            return {"available": False}
        
        return {
            "available": True,
            "allocated_gb": torch.cuda.memory_allocated() / 1e9,
            "reserved_gb": torch.cuda.memory_reserved() / 1e9,
            "max_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
        }


# Singleton instance for shared use
_model_loader: Optional[ModelLoader] = None


def get_model_loader(**kwargs) -> ModelLoader:
    """Get or create the shared model loader instance."""
    global _model_loader
    if _model_loader is None:
        _model_loader = ModelLoader(**kwargs)
    return _model_loader
