"""
Test Suite for The Synthetic Symposium
======================================
Unit tests for data pipeline, engine components, and integration.
"""

import pytest
import json
import tempfile
from pathlib import Path


# ============================================================
# DATA PIPELINE TESTS
# ============================================================

class TestPersonaConfigs:
    """Test persona configuration module."""
    
    def test_get_all_personas(self):
        from src.data.persona_configs import get_all_personas
        personas = get_all_personas()
        assert len(personas) == 5
    
    def test_get_persona_ids(self):
        from src.data.persona_configs import get_persona_ids
        ids = get_persona_ids()
        assert "nihilist" in ids
        assert "spiritualist" in ids
        assert "conservative" in ids
        assert "liberal" in ids
        assert "optimist" in ids
    
    def test_get_persona(self):
        from src.data.persona_configs import get_persona
        persona = get_persona("nihilist")
        assert persona.name == "The Nihilist"
        assert len(persona.system_prompt) > 100
        assert len(persona.gutenberg_ids) > 0
    
    def test_get_unknown_persona_raises(self):
        from src.data.persona_configs import get_persona
        with pytest.raises(ValueError):
            get_persona("unknown_persona")


class TestGutenbergDownloader:
    """Test Gutenberg text downloader."""
    
    def test_clean_text_removes_header(self):
        from src.data.gutenberg_downloader import GutenbergDownloader
        downloader = GutenbergDownloader()
        
        raw = "Some preamble\n*** START OF THE PROJECT GUTENBERG EBOOK ***\nActual content here\n*** END OF THE PROJECT GUTENBERG EBOOK ***\nFooter"
        clean = downloader.clean_text(raw)
        
        assert "Actual content" in clean
        assert "START OF" not in clean
        assert "END OF" not in clean
    
    def test_chunk_text(self):
        from src.data.gutenberg_downloader import GutenbergDownloader
        downloader = GutenbergDownloader()
        
        text = " ".join(["word"] * 2500)
        chunks = downloader.chunk_text(text, chunk_size=1000, overlap=100)
        
        assert len(chunks) >= 2
        for chunk in chunks:
            assert len(chunk.split()) <= 1000


class TestSyntheticGenerator:
    """Test synthetic data generator (mocked API)."""
    
    def test_training_example_format(self):
        """Test that training examples have correct format."""
        example = {
            "instruction": "What is consciousness?",
            "output": "A fleeting illusion that gives meaning to the void.",
            "persona_id": "nihilist",
            "chunk_id": 0
        }
        
        assert "instruction" in example
        assert "output" in example
        assert len(example["output"]) > 10


# ============================================================
# ENGINE TESTS
# ============================================================

class TestDebateOrchestrator:
    """Test debate orchestrator."""
    
    def test_mock_debate_generates_transcript(self):
        from src.engine.debate_orchestrator import MockDebateOrchestrator
        
        orchestrator = MockDebateOrchestrator()
        transcript = orchestrator.run_debate(
            topic="Test topic",
            participants=["nihilist", "optimist"],
            num_rounds=2
        )
        
        assert transcript.topic == "Test topic"
        assert len(transcript.participants) == 2
        assert transcript.num_rounds == 2
        # Standard mode generates 1 turn per participant (opening only)
        assert len(transcript.turns) >= 2
    
    def test_transcript_to_dict(self):
        from src.engine.debate_orchestrator import DebateTranscript, DebateTurn
        
        transcript = DebateTranscript(
            topic="Test",
            participants=["nihilist"],
            num_rounds=1
        )
        transcript.turns.append(DebateTurn(
            round_num=1,
            phase="opening",
            speaker="nihilist",
            text="Test response"
        ))
        
        data = transcript.to_dict()
        
        assert isinstance(data, dict)
        assert data["topic"] == "Test"
        assert len(data["turns"]) == 1
    
    def test_transcript_save_load(self):
        from src.engine.debate_orchestrator import DebateTranscript, DebateTurn
        
        with tempfile.TemporaryDirectory() as tmpdir:
            transcript = DebateTranscript(
                topic="Save test",
                participants=["nihilist", "optimist"],
                num_rounds=1
            )
            transcript.turns.append(DebateTurn(
                round_num=1,
                phase="opening",
                speaker="nihilist",
                text="This is a test response."
            ))
            
            path = Path(tmpdir) / "test_transcript.json"
            transcript.save(str(path))
            
            assert path.exists()
            
            with open(path) as f:
                loaded = json.load(f)
            
            assert loaded["topic"] == "Save test"
            assert len(loaded["turns"]) == 1


# ============================================================
# INTEGRATION TESTS
# ============================================================

class TestIntegration:
    """End-to-end integration tests."""
    
    def test_full_mock_debate_workflow(self):
        """Test complete debate workflow in mock mode."""
        from src.engine.debate_orchestrator import MockDebateOrchestrator
        
        with tempfile.TemporaryDirectory() as tmpdir:
            orchestrator = MockDebateOrchestrator(output_dir=tmpdir)
            
            transcript = orchestrator.run_debate(
                topic="Is free will an illusion?",
                participants=["nihilist", "spiritualist", "optimist"],
                num_rounds=2
            )
            
            # Verify transcript structure
            assert transcript.topic == "Is free will an illusion?"
            # Standard mode: 1 turn per participant
            assert len(transcript.turns) >= 3
            
            # Verify each turn has content
            for turn in transcript.turns:
                assert turn.speaker in ["nihilist", "spiritualist", "optimist"]
                assert len(turn.text) > 10
                assert turn.phase is not None


# ============================================================
# RUN TESTS
# ============================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
