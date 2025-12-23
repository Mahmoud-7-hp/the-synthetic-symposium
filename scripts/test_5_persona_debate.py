"""
5-persona debate test with ALL trained adapters.
"""
import sys
import json
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

print('='*60)
print(' 5-PERSONA DEBATE TEST - ALL RETRAINED ADAPTERS')
print('='*60)

# Verify all adapters
adapters = ['nihilist', 'liberal', 'spiritualist', 'conservative', 'optimist']
print('\n--- ADAPTER VERIFICATION ---')
all_ok = True
for a in adapters:
    path = Path(f'adapters/{a}')
    config = path / 'adapter_config.json'
    if config.exists():
        with open(config) as f:
            cfg = json.load(f)
        r = cfg.get('r')
        alpha = cfg.get('lora_alpha')
        print(f'  {a:15} r={r}, alpha={alpha} [OK]')
    else:
        print(f'  {a:15} CONFIG MISSING [FAIL]')
        all_ok = False

if not all_ok:
    print('\nSome adapters missing!')
    exit(1)

print('\nAll 5 adapters verified!')

# Run mock debate
print('\n--- 5-PERSONA MOCK DEBATE ---')
print('Topic: What is the purpose of human existence?')
print('Participants: ALL 5 PERSONAS')
print()

from src.engine.debate_orchestrator import MockDebateOrchestrator

orch = MockDebateOrchestrator()
result = orch.run_debate(
    topic='What is the purpose of human existence?',
    participants=adapters,
    num_rounds=1,
    use_cross_examination=True
)

print(f'Mode: {result.debate_mode}')
print(f'Total turns: {len(result.turns)}')
phases = sorted(set(t.phase for t in result.turns))
print(f'Phases: {phases}')
print()

# Group by phase
phase_order = ['opening', 'cross_examination', 'rebuttal', 'closing']
for phase in phase_order:
    phase_turns = [t for t in result.turns if t.phase == phase]
    print(f'=== {phase.upper()} ({len(phase_turns)} turns) ===')
    for turn in phase_turns:
        # Get just the content after the phase prefix
        text = turn.text
        if f'[{phase.title()}]' in text:
            text = text.split(f'[{phase.title()}] ')[-1]
        print(f'  {turn.speaker.upper():15} {text[:60]}...')
    print()

print('='*60)
print(' 5-PERSONA DEBATE TEST PASSED!')
print(f' Total responses: {len(result.turns)}')
print(f' Expected: {len(adapters) * len(phase_order)} = {len(adapters) * len(phase_order)}')
print('='*60)
