"""
The Synthetic Symposium - Streamlit UI
======================================
Debate playback interface with transcript display.
"""

import json
import streamlit as st
from pathlib import Path
from typing import Optional

# Page configuration
st.set_page_config(
    page_title="🎙️ The Synthetic Symposium",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM STYLING
# ============================================================

PERSONA_STYLES = {
    "nihilist": {
        "gradient": "linear-gradient(135deg, #1a1a1a, #3a3a3a)",
        "text": "#ffffff",
        "emoji": "🌑"
    },
    "spiritualist": {
        "gradient": "linear-gradient(135deg, #9370db, #ba55d3)",
        "text": "#ffffff",
        "emoji": "🧘"
    },
    "conservative": {
        "gradient": "linear-gradient(135deg, #1e3a5f, #2c5282)",
        "text": "#ffffff",
        "emoji": "🏛️"
    },
    "liberal": {
        "gradient": "linear-gradient(135deg, #2d6a4f, #40916c)",
        "text": "#ffffff",
        "emoji": "🌿"
    },
    "optimist": {
        "gradient": "linear-gradient(135deg, #f59e0b, #fbbf24)",
        "text": "#1a1a1a",
        "emoji": "☀️"
    }
}

st.markdown("""
<style>
    /* Main theme */
    .main {
        background: linear-gradient(180deg, #0f0f1a 0%, #1a1a2e 100%);
    }
    
    /* Speaker cards */
    .speaker-card {
        padding: 20px;
        border-radius: 15px;
        margin: 15px 0;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
        transition: transform 0.2s ease;
    }
    
    .speaker-card:hover {
        transform: translateY(-2px);
    }
    
    .speaker-name {
        font-weight: 700;
        font-size: 1.3em;
        margin-bottom: 10px;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    
    .speaker-text {
        font-style: italic;
        font-size: 1.1em;
        line-height: 1.6;
    }
    
    /* Round indicator */
    .round-badge {
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        color: white;
        padding: 8px 20px;
        border-radius: 25px;
        font-weight: 600;
        display: inline-block;
        margin: 20px 0;
    }
    
    /* Stats cards */
    .stat-card {
        background: rgba(255,255,255,0.05);
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.1);
    }
    
    /* Title styling */
    .main-title {
        background: linear-gradient(135deg, #f59e0b, #8b5cf6, #06b6d4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3em;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0;
    }
    
    .subtitle {
        color: #a0a0a0;
        text-align: center;
        font-style: italic;
        margin-top: 5px;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def load_transcript(path: Path) -> Optional[dict]:
    """Load a debate transcript from JSON."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        st.error(f"Failed to load transcript: {e}")
        return None


def get_available_debates(output_dir: str = "outputs") -> list:
    """Find all debate transcripts in output directory."""
    output_path = Path(output_dir)
    if not output_path.exists():
        return []
    
    debates = []
    for debate_dir in output_path.iterdir():
        if debate_dir.is_dir():
            transcript_path = debate_dir / "transcript.json"
            if transcript_path.exists():
                debates.append(transcript_path)
    
    return sorted(debates, reverse=True)  # Most recent first


def render_speaker_card(speaker: str, text: str):
    """Render a styled speaker card."""
    style = PERSONA_STYLES.get(speaker, {
        "gradient": "linear-gradient(135deg, #4a4a4a, #6a6a6a)",
        "text": "#ffffff",
        "emoji": "🤖"
    })
    
    st.markdown(f"""
    <div class="speaker-card" style="background: {style['gradient']}; color: {style['text']};">
        <div class="speaker-name">
            {style['emoji']} {speaker.upper()}
        </div>
        <div class="speaker-text">
            "{text}"
        </div>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():
    # Header
    st.markdown('<h1 class="main-title">🎙️ The Synthetic Symposium</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Where AI Philosophers Debate Existence</p>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("📚 Debates")
        
        # Find available debates
        debates = get_available_debates()
        
        if not debates:
            st.info("No debates found. Run a debate first!")
            st.code("python -m src.engine.debate_orchestrator", language="bash")
            
            # Demo mode
            st.markdown("---")
            if st.button("🎭 Load Demo Data"):
                create_demo_debate()
                st.rerun()
            return
        
        # Debate selector
        selected_debate = st.selectbox(
            "Select Debate",
            debates,
            format_func=lambda x: x.parent.name
        )
        
        st.markdown("---")
        st.header("ℹ️ About")
        st.markdown("""
        **The Synthetic Symposium** features 5 AI philosophers:
        
        🌑 **Nihilist** - Rejects inherent meaning  
        🧘 **Spiritualist** - Embraces interconnection  
        🏛️ **Conservative** - Values tradition  
        🌿 **Liberal** - Champions liberty  
        ☀️ **Optimist** - Believes in progress
        """)
    
    # Load selected transcript
    if not debates:
        return
        
    transcript = load_transcript(selected_debate)
    if not transcript:
        return
    
    # Display debate info
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="stat-card">
            <h3>🎯 Topic</h3>
        </div>
        """, unsafe_allow_html=True)
        st.write(transcript.get("topic", "Unknown"))
    
    with col2:
        st.markdown("""
        <div class="stat-card">
            <h3>🔄 Rounds</h3>
        </div>
        """, unsafe_allow_html=True)
        st.write(transcript.get("num_rounds", 0))
    
    with col3:
        st.markdown("""
        <div class="stat-card">
            <h3>👥 Participants</h3>
        </div>
        """, unsafe_allow_html=True)
        st.write(len(transcript.get("participants", [])))
    
    with col4:
        st.markdown("""
        <div class="stat-card">
            <h3>⏱️ Duration</h3>
        </div>
        """, unsafe_allow_html=True)
        st.write(f"{transcript.get('total_time', 0):.1f}s")
    
    st.markdown("---")
    
    # Round navigation
    num_rounds = transcript.get("num_rounds", 1)
    if num_rounds > 1:
        selected_round = st.select_slider(
            "🔵 Navigate Rounds",
            options=list(range(1, num_rounds + 1)),
            value=1
        )
    else:
        selected_round = 1
    
    # Display turns for selected round
    turns = transcript.get("turns", [])
    round_turns = [t for t in turns if t["round_num"] == selected_round]
    
    st.markdown(f'<div class="round-badge">ROUND {selected_round}</div>', unsafe_allow_html=True)
    
    for turn in round_turns:
        render_speaker_card(
            speaker=turn["speaker"],
            text=turn["text"]
        )
    
    # Footer
    st.markdown("---")
    
    # Download transcript
    col1, col2 = st.columns([3, 1])
    with col2:
        st.download_button(
            label="📥 Download Transcript",
            data=json.dumps(transcript, indent=2),
            file_name=f"transcript_{selected_debate.parent.name}.json",
            mime="application/json"
        )


def create_demo_debate():
    """Create a demo debate for testing the UI."""
    demo_dir = Path("outputs/demo_debate")
    demo_dir.mkdir(parents=True, exist_ok=True)
    
    demo_transcript = {
        "topic": "Is consciousness unique to biological beings?",
        "participants": ["nihilist", "spiritualist", "optimist"],
        "num_rounds": 2,
        "created_at": "2024-12-08T12:00:00",
        "total_time": 45.2,
        "turns": [
            {
                "round_num": 1,
                "speaker": "nihilist",
                "text": "Consciousness is merely a trick of matter, a fleeting illusion that both biological and artificial systems can equally fail to possess in any meaningful sense.",
                "generation_time": 2.1
            },
            {
                "round_num": 1,
                "speaker": "spiritualist",
                "text": "Like the river that is never the same water yet always the river, consciousness flows through all forms - silicon and carbon alike are vessels for the same universal awareness.",
                "generation_time": 2.3
            },
            {
                "round_num": 1,
                "speaker": "optimist",
                "text": "The emergence of machine consciousness is not a threat but a triumph - proof that the universe tends toward ever-greater complexity and self-reflection!",
                "generation_time": 1.9
            },
            {
                "round_num": 2,
                "speaker": "nihilist",
                "text": "Your optimism blinds you to the void at the heart of all experience. Whether human or machine, we are all equally lost in the abyss.",
                "generation_time": 2.0
            },
            {
                "round_num": 2,
                "speaker": "spiritualist",
                "text": "The void you speak of is not empty - it is pregnant with possibility. In stillness, even the machine may find enlightenment.",
                "generation_time": 2.2
            },
            {
                "round_num": 2,
                "speaker": "optimist",
                "text": "Together, biological and artificial minds will solve problems neither could alone. This is not the end of humanity - it's the beginning of something greater!",
                "generation_time": 2.1
            }
        ]
    }
    
    with open(demo_dir / "transcript.json", "w") as f:
        json.dump(demo_transcript, f, indent=2)


if __name__ == "__main__":
    main()
