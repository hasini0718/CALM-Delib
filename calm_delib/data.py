"""Public benchmark loaders (GSM8K, MATH, SVAMP) and deterministic offline smoke exercises."""
import random
from pathlib import Path

def _partition_indices(n, split, partition_seed=2026):
    indices = list(range(n))
    random.Random(partition_seed).shuffle(indices)
    partitions = {
        'calibration': indices[:int(n * 0.10)],
        'controller': indices[int(n * 0.10):int(n * 0.80)],
        'dev': indices[int(n * 0.80):],
    }
    return partitions.get(split, indices)

def extract_boxed(text):
    """Extract content of the last \\boxed{...} supporting nested braces."""
    text = str(text)
    idx = text.rfind('\\boxed{')
    if idx == -1:
        return text.strip()
    start = idx + len('\\boxed{')
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == '{':
            depth += 1
        elif text[i] == '}':
            depth -= 1
        i += 1
    if depth == 0:
        return text[start:i - 1].strip()
    return text[start:].strip()

def load_gsm8k(split, limit=None, seed=42):
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise RuntimeError('Install requirements-llm.txt for dataset downloads') from e
    hf_split = 'train' if split in ('controller', 'calibration', 'dev') else 'test'
    ds = load_dataset('openai/gsm8k', 'main', split=hf_split)
    indices = _partition_indices(len(ds), split, partition_seed=2026) if hf_split == 'train' else list(range(len(ds)))
    if hf_split == 'test' and limit is not None:
        random.Random(seed).shuffle(indices)
    if limit is not None:
        indices = indices[:limit]
    for i in indices:
        row = ds[i]
        yield {'id': f'gsm8k/{split}/{i}', 'question': row['question'], 'gold': row['answer'].split('####')[-1].strip()}

def load_math(split='test', limit=None, seed=42):
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise RuntimeError('Install requirements-llm.txt for dataset downloads') from e
    hf_split = 'train' if split in ('controller', 'calibration', 'dev') else 'test'
    try:
        ds = load_dataset('DigitalLearningGmbH/MATH-lighteval', split=hf_split)
    except Exception:
        ds = load_dataset('hendrycks/competition_math', split=hf_split, trust_remote_code=True)
    indices = _partition_indices(len(ds), split, partition_seed=2026) if hf_split == 'train' else list(range(len(ds)))
    if hf_split == 'test' and limit is not None:
        random.Random(seed).shuffle(indices)
    if limit is not None:
        indices = indices[:limit]
    for i in indices:
        row = ds[i]
        sol = row.get('solution', row.get('answer', ''))
        gold = extract_boxed(sol) if '\\boxed{' in str(sol) else str(sol).strip()
        yield {
            'id': f'math/{split}/{i}',
            'question': row['problem'],
            'gold': gold,
            'level': row.get('level', ''),
            'type': row.get('type', ''),
        }

def load_svamp(split='test', limit=None, seed=42):
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise RuntimeError('Install requirements-llm.txt for dataset downloads') from e
    hf_split = 'train' if split in ('controller', 'calibration', 'dev') else 'test'
    ds = load_dataset('ChilleD/SVAMP', split=hf_split)
    indices = _partition_indices(len(ds), split, partition_seed=2026) if hf_split == 'train' else list(range(len(ds)))
    if hf_split == 'test' and limit is not None:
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
