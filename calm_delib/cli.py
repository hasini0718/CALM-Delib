import sys
from .core import Candidate, MockBackend, HFBackend, consensus, step_deliberation, run_item, correct
import sys
import argparse, json, random, os
from pathlib import Path
import numpy as np
import yaml
from .core import MockBackend, HFBackend, run_item, correct
from .data import load_gsm8k, load_svamp, mock_items
from .learning import TemperatureCalibrator, Controller, ece, brier

def items(args):
    if args.backend == 'mock' or args.dataset == 'mock':
        return list(mock_items(args.limit))
    if args.dataset == 'svamp':
        return list(load_svamp(args.split, args.limit, args.seed))
    return list(load_gsm8k(args.split, args.limit, args.seed))

def backend(args):
    if args.backend == 'mock':
        return MockBackend()
    return HFBackend(args.model, args.max_new_tokens, args.temperature, args.top_p)

def write_jsonl(path, records):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')

def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(s) for s in f if s.strip()]

def evaluate(rows):
    if not rows:
        return {}
    labels = [int(x['correct']) for x in rows]
    conf = [x['confidence'] for x in rows]
    return {
        'items': len(rows),
        'accuracy': float(np.mean(labels)),
        'avg_tokens': float(np.mean([x['tokens'] for x in rows])),
        'avg_rounds': float(np.mean([x['rounds'] for x in rows])),
        'avg_verify_calls': float(np.mean([x['verify_calls'] for x in rows])),
        'avg_latency_sec': float(np.mean([x['latency_sec'] for x in rows])),
        'ece': ece(conf, labels),
        'brier': brier(conf, labels)
    }

def main():
    p = argparse.ArgumentParser(description='CALM-Delib research prototype')
    p.add_argument('command', choices=['run', 'calibrate', 'collect', 'train', 'analyze'])
    p.add_argument('--config', default=None)
    p.add_argument('--backend', choices=['mock', 'hf'], default='mock')
    p.add_argument('--dataset', choices=['mock', 'gsm8k', 'svamp'], default='gsm8k')
    p.add_argument('--model', default='Qwen/Qwen2.5-3B-Instruct')
    p.add_argument('--split', choices=['controller', 'calibration', 'dev', 'test'], default='dev')
    p.add_argument('--mode', choices=['single', 'fixed', 'heuristic', 'learned'], default='heuristic')
    p.add_argument('--ablate', choices=['none', 'no_conf', 'no_disagree', 'no_budget', 'no_verify'], default='none')
    p.add_argument('--limit', type=int, default=12)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--agents', type=int, default=3)
    p.add_argument('--max-rounds', type=int, default=3)
    p.add_argument('--budget', type=int, default=12000)
    p.add_argument('--max-new-tokens', type=int, default=240)
    p.add_argument('--temperature', type=float, default=.7)
    p.add_argument('--top-p', type=float, default=.9)
    p.add_argument('--calibration', default='outputs/calibrator.json')
    p.add_argument('--checkpoint', default='outputs/controller.pkl')
    p.add_argument('--input', default='outputs/predictions.jsonl')
    p.add_argument('--output', default='outputs/predictions.jsonl')
    p.add_argument('--cost-weight', type=float, default=.015)
    args = p.parse_args()

    settings = {}
    if args.config and os.path.exists(args.config):
        with open(args.config, encoding='utf-8') as f:
            settings = yaml.safe_load(f) or {}

    random.seed(args.seed)
    np.random.seed(args.seed)

    if args.command == 'analyze':
        rows = read_jsonl(args.input)
        print(json.dumps({'source': args.input, **evaluate(rows)}, indent=2))
        return

    if args.command == 'train':
        rows = read_jsonl(args.input)
        X = [r['features'] for r in rows]
        R = [r['rewards'] for r in rows]
        policy = Controller(args.seed).fit(X, R)
        Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
        policy.save(args.checkpoint)
        print('Saved policy:', args.checkpoint, 'states:', len(X))
        return

    llm = backend(args)
    cal = TemperatureCalibrator.load(args.calibration) if os.path.exists(args.calibration) and args.command != 'calibrate' else None
    policy = Controller.load(args.checkpoint) if args.mode == 'learned' else None
    data = items(args)
    records = []

    for index, item in enumerate(data):
        seed = args.seed + index * 10000
        mode = 'fixed' if args.command in ('calibrate', 'collect') else args.mode
        agents = 1 if mode == 'single' else args.agents
        res = run_item(item['question'], llm, mode, args.budget, args.max_rounds, agents, seed, cal, policy, settings=settings, ablate=args.ablate)
        rec = {
            'id': item['id'],
            'dataset': 'mock' if args.backend == 'mock' else args.dataset,
            'split': args.split,
            'backend': llm.name,
            'mode': mode,
            'ablate': args.ablate,
            'seed': seed,
            'gold': item['gold'],
            'correct': correct(res['prediction'], item['gold']),
            **res
        }
        records.append(rec)

    if args.command == 'calibrate':
        if args.backend != 'mock' and args.split != 'calibration':
            raise ValueError('Calibration MUST use --split calibration')
        confidence, labels = [], []
        for rec in records:
            for c in rec['history'][0]['candidates']:
                confidence.append(c['raw_conf'])
                labels.append(int(correct(c['answer'], rec['gold'])))
        calib = TemperatureCalibrator().fit(confidence, labels)
        Path(args.calibration).parent.mkdir(parents=True, exist_ok=True)
        calib.save(args.calibration)
        print('Calibration fitted; T=', calib.T)
    elif args.command == 'collect':
        if args.backend != 'mock' and args.split != 'controller':
            raise ValueError('Controller training MUST use --split controller')
        offline = []
        for rec in records:
            hist = rec['history']
            for j, step in enumerate(hist):
                if j == len(hist) - 1:
                    continue
                stop = int(correct(step['consensus'], rec['gold']))
                nxt = hist[j + 1]
                future = int(correct(nxt['consensus'], rec['gold']))
                extra = max(0, nxt['tokens'] - step['tokens']) / max(1, args.budget)
                cont = future - args.cost_weight * extra
                ver = cont - .003 if step['control'] == 'VERIFY' else stop - .003
                offline.append({
                    'features': step['features'],
                    'rewards': [float(stop), float(cont), float(ver)],
                    'item_id': rec['id'],
                    'note': 'cached trajectory proxy, not true action counterfactuals'
                })
        write_jsonl(args.output, offline)
        print('Saved offline training samples:', len(offline), args.output)
        return

    write_jsonl(args.output, records)
    print(json.dumps({
        'dataset': 'mock' if args.backend == 'mock' else args.dataset,
        'split': args.split,
        'backend': llm.name,
        'mode': args.mode,
        'ablate': args.ablate,
        'output': args.output,
        'metrics': evaluate(records)
    }, indent=2))

if __name__ == '__main__':
    main()
def _apply_yaml_defaults(args, settings, raw_argv):
    alias = {"token_budget": "budget", "max_items": "limit"}
    for k, v in settings.items():
        dest = alias.get(k, k)
        flag = "--" + dest.replace("_", "-")
        if hasattr(args, dest) and flag not in raw_argv:
            setattr(args, dest, v)

def main(argv=None):
    raw_argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(description='CALM-Delib research prototype')
    p.add_argument('command', choices=['run', 'calibrate', 'collect', 'train', 'analyze'])
    p.add_argument('--config', default=None)
    p.add_argument('--backend', choices=['mock', 'hf'], default='mock')
    p.add_argument('--dataset', choices=['mock', 'gsm8k', 'math', 'svamp'], default='gsm8k')
    p.add_argument('--model', default='Qwen/Qwen2.5-3B-Instruct')
    p.add_argument('--split', choices=['controller', 'calibration', 'dev', 'test'], default='dev')
    p.add_argument('--mode', choices=['single', 'fixed', 'heuristic', 'learned'], default='heuristic')
    p.add_argument('--ablate', choices=['none', 'no_conf', 'no_disagree', 'no_budget', 'no_verify'], default='none')
    p.add_argument('--limit', type=int, default=12)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--agents', type=int, default=3)
    p.add_argument('--max-rounds', type=int, default=3)
    p.add_argument('--budget', type=int, default=12000)
    p.add_argument('--max-new-tokens', type=int, default=240)
    p.add_argument('--temperature', type=float, default=.7)
    p.add_argument('--top-p', type=float, default=.9)
    p.add_argument('--calibration', default='outputs/calibrator.json')
    p.add_argument('--checkpoint', default='outputs/controller.pkl')
    p.add_argument('--input', default='outputs/predictions.jsonl')
    p.add_argument('--output', default='outputs/predictions.jsonl')
    p.add_argument('--cost-weight', type=float, default=.015)
    args = p.parse_args(raw_argv)

    settings = {}
    if args.config and os.path.exists(args.config):
        with open(args.config, encoding='utf-8') as f:
            settings = yaml.safe_load(f) or {}
        _apply_yaml_defaults(args, settings, raw_argv)

    random.seed(args.seed)
    np.random.seed(args.seed)

    if args.command == 'analyze':
        rows = read_jsonl(args.input)
        print(json.dumps({'source': args.input, **evaluate(rows)}, indent=2))
        return

    if args.command == 'train':
        rows = read_jsonl(args.input)
        X = [r['features'] for r in rows]
        R = [r['rewards'] for r in rows]
        policy = Controller(args.seed).fit(X, R)
        Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
        policy.save(args.checkpoint)
        print('Saved policy:', args.checkpoint, 'states:', len(X))
        return

    llm = backend(args)
    cal = TemperatureCalibrator.load(args.calibration) if os.path.exists(args.calibration) and args.command != 'calibrate' else None
    policy = Controller.load(args.checkpoint) if args.mode == 'learned' else None
    data = items(args)
    records = []

    for index, item in enumerate(data):
        seed = args.seed + index * 10000
        mode = 'fixed' if args.command in ('calibrate', 'collect') else args.mode
        agents = 1 if mode == 'single' else args.agents
        res = run_item(item['question'], llm, mode, args.budget, args.max_rounds, agents, seed, cal, policy, settings=settings, ablate=args.ablate)
        rec = {
            'id': item['id'],
            'dataset': 'mock' if args.backend == 'mock' else args.dataset,
            'split': args.split,
            'backend': llm.name,
            'mode': mode,
            'ablate': args.ablate,
            'seed': seed,
            'gold': item['gold'],
            'correct': correct(res['prediction'], item['gold']),
            'question': item['question'],
            **res,
        }
        records.append(rec)

    if args.command == 'calibrate':
        if args.backend != 'mock' and args.split != 'calibration':
            raise ValueError('Calibration MUST use --split calibration')
        confidence, labels = [], []
        for rec in records:
            for c in rec['history'][0]['candidates']:
                confidence.append(c['raw_conf'])
                labels.append(int(correct(c['answer'], rec['gold'])))
        calib = TemperatureCalibrator().fit(confidence, labels)
        Path(args.calibration).parent.mkdir(parents=True, exist_ok=True)
        calib.save(args.calibration)
        print('Calibration fitted; T=', calib.T)
    elif args.command == 'collect':
        if args.backend != 'mock' and args.split != 'controller':
            raise ValueError('Controller training MUST use --split controller')
        offline = []
        for rec in records:
            hist = rec['history']
            for j, step in enumerate(hist):
                if j == len(hist) - 1:
                    continue
                cs_t = [Candidate(**c) for c in step['candidates']]
                stop = float(int(correct(step['consensus'], rec['gold'])))
                cs_cont, tok_cont = step_deliberation(rec['question'], cs_t, llm, step['round'], rec['seed'] + 5000 + j, cal, step['tokens'], args.budget, use_verify=False)
                cont = float(int(correct(consensus(cs_cont, cal), rec['gold']))) - args.cost_weight * (tok_cont / max(1, args.budget))
                cs_ver, tok_ver = step_deliberation(rec['question'], cs_t, llm, step['round'], rec['seed'] + 7000 + j, cal, step['tokens'], args.budget, use_verify=True)
                ver = float(int(correct(consensus(cs_ver, cal), rec['gold']))) - args.cost_weight * (tok_ver / max(1, args.budget))
                offline.append({
                    'features': step['features'],
                    'rewards': [stop, cont, ver],
                    'item_id': rec['id'],
                    'round': step['round'],
                })
        write_jsonl(args.output, offline)
        print('Saved counterfactual training samples:', len(offline), args.output)
        return

    write_jsonl(args.output, records)
    print(json.dumps({
        'dataset': 'mock' if args.backend == 'mock' else args.dataset,
        'split': args.split,
        'backend': llm.name,
        'mode': args.mode,
        'ablate': args.ablate,
        'output': args.output,
        'metrics': evaluate(records),
    }, indent=2))

if __name__ == '__main__':
    main()

def _apply_yaml_defaults(args, settings, raw_argv):
    alias = {"token_budget": "budget", "max_items": "limit"}
    for k, v in settings.items():
        dest = alias.get(k, k)
        flag = "--" + dest.replace("_", "-")
        if hasattr(args, dest) and flag not in raw_argv:
            setattr(args, dest, v)

def main(argv=None):
    raw_argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(description='CALM-Delib research prototype')
    p.add_argument('command', choices=['run', 'calibrate', 'collect', 'train', 'analyze'])
    p.add_argument('--config', default=None)
    p.add_argument('--backend', choices=['mock', 'hf'], default='mock')
    p.add_argument('--dataset', choices=['mock', 'gsm8k', 'math', 'svamp'], default='gsm8k')
    p.add_argument('--model', default='Qwen/Qwen2.5-3B-Instruct')
    p.add_argument('--split', choices=['controller', 'calibration', 'dev', 'test'], default='dev')
    p.add_argument('--mode', choices=['single', 'fixed', 'heuristic', 'learned'], default='heuristic')
    p.add_argument('--ablate', choices=['none', 'no_conf', 'no_disagree', 'no_budget', 'no_verify'], default='none')
    p.add_argument('--limit', type=int, default=12)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--agents', type=int, default=3)
    p.add_argument('--max-rounds', type=int, default=3)
    p.add_argument('--budget', type=int, default=12000)
    p.add_argument('--max-new-tokens', type=int, default=240)
    p.add_argument('--temperature', type=float, default=.7)
    p.add_argument('--top-p', type=float, default=.9)
    p.add_argument('--calibration', default='outputs/calibrator.json')
    p.add_argument('--checkpoint', default='outputs/controller.pkl')
    p.add_argument('--input', default='outputs/predictions.jsonl')
    p.add_argument('--output', default='outputs/predictions.jsonl')
    p.add_argument('--cost-weight', type=float, default=.015)
    args = p.parse_args(raw_argv)

    settings = {}
    if args.config and os.path.exists(args.config):
        with open(args.config, encoding='utf-8') as f:
            settings = yaml.safe_load(f) or {}
        _apply_yaml_defaults(args, settings, raw_argv)

    random.seed(args.seed)
    np.random.seed(args.seed)

    if args.command == 'analyze':
        rows = read_jsonl(args.input)
        print(json.dumps({'source': args.input, **evaluate(rows)}, indent=2))
        return

    if args.command == 'train':
        rows = read_jsonl(args.input)
        X = [r['features'] for r in rows]
        R = [r['rewards'] for r in rows]
        policy = Controller(args.seed).fit(X, R)
        Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
        policy.save(args.checkpoint)
        print('Saved policy:', args.checkpoint, 'states:', len(X))
        return

    llm = backend(args)
    cal = TemperatureCalibrator.load(args.calibration) if os.path.exists(args.calibration) and args.command != 'calibrate' else None
    policy = Controller.load(args.checkpoint) if args.mode == 'learned' else None
    data = items(args)
    records = []

    for index, item in enumerate(data):
        seed = args.seed + index * 10000
        mode = 'fixed' if args.command in ('calibrate', 'collect') else args.mode
        agents = 1 if mode == 'single' else args.agents
        res = run_item(item['question'], llm, mode, args.budget, args.max_rounds, agents, seed, cal, policy, settings=settings, ablate=args.ablate)
        rec = {
            'id': item['id'],
            'dataset': 'mock' if args.backend == 'mock' else args.dataset,
            'split': args.split,
            'backend': llm.name,
            'mode': mode,
            'ablate': args.ablate,
            'seed': seed,
            'gold': item['gold'],
            'correct': correct(res['prediction'], item['gold']),
            'question': item['question'],
            **res,
        }
        records.append(rec)

    if args.command == 'calibrate':
        if args.backend != 'mock' and args.split != 'calibration':
            raise ValueError('Calibration MUST use --split calibration')
        confidence, labels = [], []
        for rec in records:
            for c in rec['history'][0]['candidates']:
                confidence.append(c['raw_conf'])
                labels.append(int(correct(c['answer'], rec['gold'])))
        calib = TemperatureCalibrator().fit(confidence, labels)
        Path(args.calibration).parent.mkdir(parents=True, exist_ok=True)
        calib.save(args.calibration)
        print('Calibration fitted; T=', calib.T)
    elif args.command == 'collect':
        if args.backend != 'mock' and args.split != 'controller':
            raise ValueError('Controller training MUST use --split controller')
        offline = []
        for rec in records:
            hist = rec['history']
            for j, step in enumerate(hist):
                if j == len(hist) - 1:
                    continue
                cs_t = [Candidate(**c) for c in step['candidates']]
                stop = float(int(correct(step['consensus'], rec['gold'])))
                cs_cont, tok_cont = step_deliberation(rec['question'], cs_t, llm, step['round'], rec['seed'] + 5000 + j, cal, step['tokens'], args.budget, use_verify=False)
                cont = float(int(correct(consensus(cs_cont, cal), rec['gold']))) - args.cost_weight * (tok_cont / max(1, args.budget))
                cs_ver, tok_ver = step_deliberation(rec['question'], cs_t, llm, step['round'], rec['seed'] + 7000 + j, cal, step['tokens'], args.budget, use_verify=True)
                ver = float(int(correct(consensus(cs_ver, cal), rec['gold']))) - args.cost_weight * (tok_ver / max(1, args.budget))
                offline.append({
                    'features': step['features'],
                    'rewards': [stop, cont, ver],
                    'item_id': rec['id'],
                    'round': step['round'],
                })
        write_jsonl(args.output, offline)
        print('Saved counterfactual training samples:', len(offline), args.output)
        return

    write_jsonl(args.output, records)
    print(json.dumps({
        'dataset': 'mock' if args.backend == 'mock' else args.dataset,
        'split': args.split,
        'backend': llm.name,
        'mode': args.mode,
        'ablate': args.ablate,
        'output': args.output,
        'metrics': evaluate(records),
    }, indent=2))

if __name__ == '__main__':
    main()
