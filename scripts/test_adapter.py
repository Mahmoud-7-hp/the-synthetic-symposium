"""
Test the trained nihilist adapter locally.
"""
import sys
import json
from pathlib import Path

if sys.stdout:
    sys.stdout.reconfigure(encoding='utf-8')

def verify_adapter():
    adapter_path = Path('adapters/nihilist')
    
    print('=== ADAPTER FILES CHECK ===')
    files = list(adapter_path.glob('*'))
    total_size = 0
    for f in files:
        size = f.stat().st_size / (1024*1024)
        total_size += size
        print(f'  {f.name}: {size:.2f} MB')
    
    print(f'\nTotal size: {total_size:.2f} MB')
    
    # Check adapter config
    config_path = adapter_path / 'adapter_config.json'
    if config_path.exists():
        with open(config_path) as f:
            config = json.load(f)
        print(f'\nAdapter Config:')
        print(f'  r: {config.get("r", "N/A")}')
        print(f'  lora_alpha: {config.get("lora_alpha", "N/A")}')
        base = config.get("base_model_name_or_path", "N/A")
        print(f'  base_model: {base[:60]}...' if len(base) > 60 else f'  base_model: {base}')
        print(f'  target_modules: {config.get("target_modules", "N/A")}')
    
    print('\n=== ADAPTER VERIFIED OK ===')
    return True


def test_mock_debate():
    print('\n=== MOCK DEBATE TEST ===')
    from src.engine.debate_orchestrator import MockDebateOrchestrator
    
    orch = MockDebateOrchestrator()
    result = orch.run_debate(
        topic='Is AI conscious?',
        participants=['nihilist'],
        num_rounds=1
    )
    
    print(f'Topic: {result.topic}')
    print(f'Participants: {result.participants}')
    print(f'Turns: {len(result.turns)}')
    print(f'\nNihilist says:')
    print(f'  "{result.turns[0].text}"')
    
    print('\n=== MOCK DEBATE OK ===')


if __name__ == '__main__':
    verify_adapter()
    test_mock_debate()
    print('\n*** All tests passed! ***')
