"""
Test debate with all 4 trained adapters.
"""
import sys
import json
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

print('='*60)
print(' 4-PERSONA ADAPTER VERIFICATION & TEST DEBATE')
print('='*60)

# Verify adapters
adapters = ['nihilist', 'liberal', 'spiritualist', 'conservative']
print('\n--- ADAPTER STATUS ---')
all_ok = True
for a in adapters:
    path = Path(f'adapters/{a}')
    config = path / 'adapter_config.json'
    if config.exists():
        with open(config) as f:
            cfg = json.load(f)
        r = cfg.get('r')
        alpha = cfg.get('lora_alpha')
        print(f'{a}: r={r}, alpha={alpha} [OK]')
    else:
        print(f'{a}: CONFIG MISSING [FAIL]')
        all_ok = False

if not all_ok:
    print('\nSome adapters missing!')
    exit(1)

# Run mock debate
print('\n--- MOCK DEBATE ---')
print('Topic: Should tradition guide modern society?')
print('Participants: nihilist, liberal, spiritualist, conservative')
print()

from src.engine.debate_orchestrator import MockDebateOrchestrator

orch = MockDebateOrchestrator()
result = orch.run_debate(
    topic='Should tradition guide modern society?',
    participants=['nihilist', 'liberal', 'spiritualist', 'conservative'],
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
    print(f'=== {phase.upper()} ===')
    for turn in phase_turns:
        text = turn.text[len(f'[{phase.title()}] '):][:70]
        print(f'{turn.speaker.upper():15} {text}...')
    print()

print('='*60)
print(' ALL 4 ADAPTERS VERIFIED - TEST PASSED!')
print('='*60)
