"""Public benchmark loaders (GSM8K, SVAMP) and deterministic offline smoke exercises."""
import random

def load_gsm8k(split, limit=None, seed=42):
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise RuntimeError('Install requirements-llm.txt for dataset downloads') from e
    ds = load_dataset('openai/gsm8k', 'main', split='train' if split in ('controller', 'calibration', 'dev') else 'test')
    indices = list(range(len(ds)))
    random.Random(2026).shuffle(indices)
    n = len(indices)
    partitions = {
        'calibration': indices[:int(n * .10)],
        'controller': indices[int(n * .10):int(n * .80)],
        'dev': indices[int(n * .80):]
    }
    if split in partitions:
        indices = partitions[split]
    if limit is not None:
        indices = indices[:limit]
    for i in indices:
        row = ds[i]
        yield {'id': f'gsm8k/{split}/{i}', 'question': row['question'], 'gold': row['answer'].split('####')[-1].strip()}

def load_svamp(split='test', limit=None, seed=42):
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise RuntimeError('Install requirements-llm.txt for dataset downloads') from e
    ds = load_dataset('ChilleD/SVAMP', split='test' if split in ('test', 'dev') else 'train')
    indices = list(range(len(ds)))
    random.Random(seed).shuffle(indices)
    if limit is not None:
        indices = indices[:limit]
    for i in indices:
        row = ds[i]
        q = f"{row['Body'].strip()} {row['Question'].strip()}".strip()
        yield {'id': f'svamp/{split}/{i}', 'question': q, 'gold': str(row['Answer']).strip()}

def mock_items(limit=12):
    """Deterministic arithmetic smoke exercises. Not a real NLP benchmark."""
    for i in range(limit):
        a, b = i + 2, (i * 2) + 3
        yield {'id': f'smoke-{i}', 'question': f'Calculate {a} + {b}.', 'gold': str(a + b)}