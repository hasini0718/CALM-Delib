"""GSM8K public benchmark loader with train-derived independent partitions."""
import random

def load_gsm8k(split,limit=None,seed=42):
    try:from datasets import load_dataset
    except ImportError as e:raise RuntimeError('Install requirements-llm.txt for dataset downloads') from e
    ds=load_dataset('openai/gsm8k','main',split='train' if split in ('controller','calibration','dev') else 'test')
    indices=list(range(len(ds)))
    random.Random(2026).shuffle(indices)
    n=len(indices)
    # Mutually exclusive train-derived calibration, controller and dev sets.
    partitions={'calibration':indices[:int(n*.10)],'controller':indices[int(n*.10):int(n*.80)],'dev':indices[int(n*.80):]}
    if split in partitions:indices=partitions[split]
    if limit is not None:indices=indices[:limit]
    for i in indices:
        row=ds[i]
        yield {'id':f'gsm8k/{split}/{i}','question':row['question'],'gold':row['answer'].split('####')[-1].strip()}

def mock_items(limit=12):
    # Software exercises. These are not GSM8K samples and must not support empirical claims.
    for i in range(limit):yield {'id':f'smoke-{i}','question':f'Calculate {i+2} + {i+3}.','gold':str(2*i+5)}
