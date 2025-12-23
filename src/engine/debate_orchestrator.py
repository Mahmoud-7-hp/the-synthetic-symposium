"""
Debate Orchestrator with Cross-Examination
===========================================
Coordinates multi-agent philosophical debates with 
adapter hot-swapping and structured debate phases.
"""

import json
import time
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional
from datetime import datetime
from enum import Enum

from src.data.persona_configs import get_persona, get_persona_ids


class DebatePhase(Enum):
    """Debate phases for structured discussion."""
    OPENING = "opening"
    CROSS_EXAMINATION = "cross_examination"
    REBUTTAL = "rebuttal"
    SYNTHESIS = "synthesis"
    CLOSING = "closing"


@dataclass
class DebateTurn:
    """A single turn in the debate."""
    round_num: int
    phase: str
    speaker: str
    text: str
    target: Optional[str] = None  # Who they're addressing (for cross-exam)
    generation_time: float = 0.0
    grounded_sources: List[str] = field(default_factory=list)


@dataclass 
class DebateTranscript:
    """Full debate transcript with metadata."""
    topic: str
    participants: List[str]
    num_rounds: int
    debate_mode: str = "standard"  # "standard" or "cross_examination"
    turns: List[DebateTurn] = field(default_factory=list)
    created_at: str = ""
    total_time: float = 0.0
    
    def __post_init__(self):
        if not self.created_at:
            self.created_at = datetime.now().isoformat()
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "topic": self.topic,
            "participants": self.participants,
            "num_rounds": self.num_rounds,
            "debate_mode": self.debate_mode,
            "created_at": self.created_at,
            "total_time": self.total_time,
            "turns": [asdict(t) for t in self.turns]
        }
    
    def save(self, output_path: str):
        """Save transcript to JSON file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)


class DebateOrchestrator:
    """
    Orchestrates philosophical debates with multiple AI agents.
    
    Features:
    - Adapter hot-swapping for fast persona switching
    - Cross-examination phases for real engagement
    - RAG grounding for accurate philosophical responses
    - Transcript management with full metadata
    """
    
    def __init__(
        self,
        model_loader=None,
        rag_system=None,
        output_dir: str = "outputs"
    ):
        """
        Initialize the orchestrator.
        
        Args:
            model_loader: Pre-loaded ModelLoader instance
            rag_system: Pre-loaded RAG system for grounding
            output_dir: Directory for output files
        """
        self.model_loader = model_loader
        self.rag_system = rag_system
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_response(
        self,
        persona_id: str,
        topic: str,
        chat_history: str,
        phase: DebatePhase = DebatePhase.OPENING,
        target_persona: Optional[str] = None,
        max_tokens: int = 150
    ) -> tuple:
        """
        Generate a response from a specific persona.
        
        Args:
            persona_id: Persona to respond as
            topic: Debate topic
            chat_history: Previous debate context
            phase: Current debate phase
            target_persona: For cross-examination, who to address
            max_tokens: Maximum response length
            
        Returns:
            Tuple of (text, gen_time, sources)
        """
        persona = get_persona(persona_id)
        
        # Get grounded context from RAG if available
        grounded_context = ""
        sources = []
        if self.rag_system:
            grounded_context = self.rag_system.get_grounded_context(
                topic=topic,
                persona_id=persona_id,
                top_k=3
            )
            if grounded_context:
                sources = [f"grounded_{persona_id}"]
        
        # Build phase-specific instruction
        if phase == DebatePhase.OPENING:
            instruction = f"Topic: {topic}\n\nGive your opening perspective on this topic."
        
        elif phase == DebatePhase.CROSS_EXAMINATION:
            target = get_persona(target_persona) if target_persona else None
            target_name = target.name if target else "the previous speaker"
            instruction = f"""Topic: {topic}

Debate so far:
{chat_history}

You are now cross-examining {target_name}. 
Challenge their specific claims. Ask pointed questions about their position's weaknesses.
Be respectful but rigorous in your critique."""
        
        elif phase == DebatePhase.REBUTTAL:
            instruction = f"""Topic: {topic}

Debate so far:
{chat_history}

Respond to the challenges made against your position. 
Defend your claims with specific arguments. Address each critique directly."""
        
        elif phase == DebatePhase.SYNTHESIS:
            instruction = f"""Topic: {topic}

Debate so far:
{chat_history}

Identify areas of agreement and disagreement between the positions.
What insights emerge from this exchange of perspectives?"""
        
        else:  # CLOSING
            instruction = f"""Topic: {topic}

Debate so far:
{chat_history}

Provide your closing statement. Summarize your key arguments.
What should the audience take away from your perspective?"""
        
        # Add grounded context
        if grounded_context:
            instruction = f"{grounded_context}\n\n{instruction}"
        
        prompt = self.model_loader.format_prompt(
            persona_id=persona_id,
            instruction=instruction,
            context=""
        )
        
        # Swap adapter
        swap_time = self.model_loader.set_adapter(persona_id)
        
        # Generate text
        response_text, gen_time = self.model_loader.generate(
            prompt=prompt,
            max_new_tokens=max_tokens,
            temperature=0.8,
            top_p=0.9,
            repetition_penalty=1.1
        )
        
        return response_text, gen_time, sources
    
    def run_debate(
        self,
        topic: str,
        participants: List[str],
        num_rounds: int = 3,
        max_tokens: int = 150,
        use_cross_examination: bool = False,
        verbose: bool = True
    ) -> DebateTranscript:
        """
        Run a philosophical debate.
        
        Args:
            topic: Debate topic
            participants: List of persona IDs
            num_rounds: Number of rounds
            max_tokens: Max tokens per response
            use_cross_examination: Use structured debate phases
            verbose: Print progress
            
        Returns:
            Complete debate transcript
        """
        mode = "cross_examination" if use_cross_examination else "standard"
        transcript = DebateTranscript(
            topic=topic,
            participants=participants,
            num_rounds=num_rounds,
            debate_mode=mode
        )
        
        start_time = time.time()
        debate_dir = self.output_dir / f"debate_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        debate_dir.mkdir(parents=True, exist_ok=True)
        
        chat_history = ""
        
        if use_cross_examination:
            self._run_cross_examination_debate(
                topic, participants, num_rounds, max_tokens,
                verbose, transcript, debate_dir, chat_history
            )
        else:
            self._run_standard_debate(
                topic, participants, num_rounds, max_tokens,
                verbose, transcript, debate_dir, chat_history
            )
        
        transcript.total_time = time.time() - start_time
        
        # Save transcript
        transcript_path = debate_dir / "transcript.json"
        transcript.save(str(transcript_path))
        
        if verbose:
            print(f"\n✅ Debate complete! Total time: {transcript.total_time:.1f}s")
            print(f"   Transcript saved: {transcript_path}")
        
        return transcript
    
    def _run_standard_debate(
        self, topic, participants, num_rounds, max_tokens,
        verbose, transcript, debate_dir, chat_history
    ):
        """Run a standard round-robin debate."""
        for round_num in range(1, num_rounds + 1):
            if verbose:
                print(f"\n{'='*60}")
                print(f" Round {round_num}")
                print('='*60)
            
            for persona_id in participants:
                persona = get_persona(persona_id)
                
                if verbose:
                    print(f"\n� {persona.name}")
                
                try:
                    response_text, gen_time, sources = self.generate_response(
                        persona_id=persona_id,
                        topic=topic,
                        chat_history=chat_history,
                        phase=DebatePhase.OPENING,
                        max_tokens=max_tokens
                    )
                    
                    # Update chat history
                    chat_history += f"\n{persona.name}: {response_text}\n"
                    
                    # Create turn record
                    turn = DebateTurn(
                        round_num=round_num,
                        phase="standard",
                        speaker=persona_id,
                        text=response_text,
                        generation_time=gen_time,
                        grounded_sources=sources
                    )
                    transcript.turns.append(turn)
                    
                    if verbose:
                        print(f"   {response_text}")
                        print(f"   ⏱️ Gen: {gen_time:.1f}s")
                
                except Exception as e:
                    if verbose:
                        print(f"   ❌ Error: {e}")
    
    def _run_cross_examination_debate(
        self, topic, participants, num_rounds, max_tokens,
        verbose, transcript, debate_dir, chat_history
    ):
        """Run a structured cross-examination debate."""
        
        # Phase 1: Opening statements
        if verbose:
            print(f"\n{'='*60}")
            print(" PHASE 1: OPENING STATEMENTS")
            print('='*60)
        
        for persona_id in participants:
            persona = get_persona(persona_id)
            if verbose:
                print(f"\n� {persona.name}")
            
            try:
                response_text, gen_time, sources = self.generate_response(
                    persona_id=persona_id,
                    topic=topic,
                    chat_history=chat_history,
                    phase=DebatePhase.OPENING,
                    max_tokens=max_tokens
                )
                
                chat_history += f"\n{persona.name}: {response_text}\n"
                
                turn = DebateTurn(
                    round_num=1,
                    phase="opening",
                    speaker=persona_id,
                    text=response_text,
                    generation_time=gen_time,
                    grounded_sources=sources
                )
                transcript.turns.append(turn)
                
                if verbose:
                    print(f"   {response_text}")
            
            except Exception as e:
                if verbose:
                    print(f"   ❌ Error: {e}")
        
        # Phase 2: Cross-examination
        if verbose:
            print(f"\n{'='*60}")
            print(" PHASE 2: CROSS-EXAMINATION")
            print('='*60)
        
        for i, questioner_id in enumerate(participants):
            target_id = participants[(i + 1) % len(participants)]
            questioner = get_persona(questioner_id)
            target = get_persona(target_id)
            
            if verbose:
                print(f"\n⚔️ {questioner.name} → {target.name}")
            
            try:
                response_text, gen_time, sources = self.generate_response(
                    persona_id=questioner_id,
                    topic=topic,
                    chat_history=chat_history,
                    phase=DebatePhase.CROSS_EXAMINATION,
                    target_persona=target_id,
                    max_tokens=max_tokens
                )
                
                chat_history += f"\n{questioner.name} to {target.name}: {response_text}\n"
                
                turn = DebateTurn(
                    round_num=2,
                    phase="cross_examination",
                    speaker=questioner_id,
                    target=target_id,
                    text=response_text,
                    generation_time=gen_time,
                    grounded_sources=sources
                )
                transcript.turns.append(turn)
                
                if verbose:
                    print(f"   {response_text}")
            
            except Exception as e:
                if verbose:
                    print(f"   ❌ Error: {e}")
        
        # Phase 3: Closing statements
        if verbose:
            print(f"\n{'='*60}")
            print(" PHASE 3: CLOSING STATEMENTS")
            print('='*60)
        
        for persona_id in participants:
            persona = get_persona(persona_id)
            if verbose:
                print(f"\n� {persona.name}")
            
            try:
                response_text, gen_time, sources = self.generate_response(
                    persona_id=persona_id,
                    topic=topic,
                    chat_history=chat_history,
                    phase=DebatePhase.CLOSING,
                    max_tokens=max_tokens
                )
                
                turn = DebateTurn(
                    round_num=3,
                    phase="closing",
                    speaker=persona_id,
                    text=response_text,
                    generation_time=gen_time,
                    grounded_sources=sources
                )
                transcript.turns.append(turn)
                
                if verbose:
                    print(f"   {response_text}")
            
            except Exception as e:
                if verbose:
                    print(f"   ❌ Error: {e}")


class MockDebateOrchestrator:
    """Mock orchestrator for testing without GPU."""
    
    def __init__(self, output_dir: str = "outputs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def run_debate(
        self,
        topic: str,
        participants: List[str],
        num_rounds: int = 3,
        use_cross_examination: bool = False,
        verbose: bool = True
    ) -> DebateTranscript:
        """Run a mock debate with placeholder responses."""
        
        mode = "cross_examination" if use_cross_examination else "standard"
        transcript = DebateTranscript(
            topic=topic,
            participants=participants,
            num_rounds=num_rounds,
            debate_mode=mode
        )
        
        # Mock responses for each persona
        mock_responses = {
            "nihilist": "The void stares back, and in it we find only the mirrors of our own illusions...",
            "liberal": "Every individual deserves the freedom to pursue their own path to flourishing...",
            "spiritualist": "Like water flowing downhill, the answer reveals itself to those who are patient...",
            "conservative": "History teaches us that hasty change often destroys what generations have built...",
            "optimist": "Tomorrow holds possibilities we cannot yet imagine - that is the beauty of progress...",
        }
        
        phases = ["opening", "cross_examination", "rebuttal", "closing"] if use_cross_examination else ["standard"] * num_rounds
        
        for round_num, phase in enumerate(phases, 1):
            for persona_id in participants:
                turn = DebateTurn(
                    round_num=round_num,
                    phase=phase,
                    speaker=persona_id,
                    text=mock_responses.get(persona_id, "Mock response..."),
                    generation_time=0.1,
                    grounded_sources=[]
                )
                transcript.turns.append(turn)
                
                if verbose:
                    persona = get_persona(persona_id)
                    print(f"  {persona.name.upper():15} {turn.text[:60]}...")
        
        return transcript


def create_orchestrator(use_mock: bool = False, **kwargs) -> DebateOrchestrator:
    """
    Factory function to create an orchestrator.
    
    Args:
        use_mock: If True, return a mock orchestrator for testing
        **kwargs: Arguments to pass to orchestrator
        
    Returns:
        DebateOrchestrator or MockDebateOrchestrator
    """
    if use_mock:
        return MockDebateOrchestrator(**kwargs)
    
    from src.engine.model_loader import get_model_loader
    from src.engine.rag_system import get_rag_system
    
    # Load components
    model_loader = get_model_loader()
    rag_system = get_rag_system()
    
    return DebateOrchestrator(
        model_loader=model_loader,
        rag_system=rag_system,
        **kwargs
    )
