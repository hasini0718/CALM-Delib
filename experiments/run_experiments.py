import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse, csv, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

def run_cmd(cmd, log_file):
    print(f"\n[EXEC] {' '.join(cmd)}")
    start = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.perf_counter() - start
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(f"=== CMD ({elapsed:.2f}s): {' '.join(cmd)} ===\n{res.stdout}\n")
        if res.stderr:
            f.write("[STDERR]\n" + res.stderr + "\n")
    if res.returncode != 0:
        print(f"[ERROR] Command failed! Check {log_file}")
        print(res.stderr[-800:])
        sys.exit(res.returncode)
    return res.stdout, elapsed

def load_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]

def summarize_rows(rows):
    from calm_delib.learning import ece, brier
    labels = [int(r['correct']) for r in rows]
    confs = [float(r['confidence']) for r in rows]
    return {
        'n': len(rows),
        'accuracy': float(np.mean(labels)),
        'avg_tokens': float(np.mean([r['tokens'] for r in rows])),
        'avg_rounds': float(np.mean([r['rounds'] for r in rows])),
        'avg_verify': float(np.mean([r['verify_calls'] for r in rows])),
        'avg_latency': float(np.mean([r['latency_sec'] for r in rows])),
        'ece': ece(confs, labels),
        'brier': brier(confs, labels),
    }

def main():
    p = argparse.ArgumentParser(description='Run CALM-Delib multi-seed experiments')
    p.add_argument('--backend', choices=['mock', 'hf'], default='hf')
    p.add_argument('--model', default='Qwen/Qwen2.5-3B-Instruct')
    p.add_argument('--cal-limit', type=int, default=60)
    p.add_argument('--train-limit', type=int, default=120)
    p.add_argument('--eval-limit', type=int, default=150)
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    p.add_argument('--datasets', nargs='+', default=['gsm8k', 'math'])
    p.add_argument('--config', default='configs/calm_delib.yaml')
    p.add_argument('--tag', default='', help='Optional suffix tag for output files')
    args = p.parse_args()
    suffix = f"{args.backend}_{args.tag}" if args.tag else args.backend

    Path('outputs/raw').mkdir(parents=True, exist_ok=True)
    Path('outputs/summaries').mkdir(parents=True, exist_ok=True)
    Path('outputs/logs').mkdir(parents=True, exist_ok=True)
    log_file = f"outputs/logs/experiments_{suffix}.log"
    if os.path.exists(log_file):
        os.remove(log_file)

    py = sys.executable
    cal_path = f"outputs/summaries/calibrator_{suffix}.json"
    traj_path = f"outputs/raw/controller_traj_{suffix}.jsonl"
    ckpt_path = f"outputs/summaries/controller_{suffix}.pkl"

    cal_preds_path = f"outputs/raw/cal_preds_{suffix}.jsonl"
    if os.path.exists(cal_path) and os.path.exists(cal_preds_path) and len(load_jsonl(cal_preds_path)) >= args.cal_limit:
        print(f"\n[SKIP] Reusing existing calibration {cal_path}", flush=True)
    else:
        cal_preds_path = f"outputs/raw/cal_preds_{suffix}.jsonl"
        if os.path.exists(cal_path) and os.path.exists(cal_preds_path) and len(load_jsonl(cal_preds_path)) >= args.cal_limit:
            print("\n[SKIP] Reusing calibration", cal_path, flush=True)
        else:
            run_cmd([py, '-m', 'calm_delib.cli', 'calibrate', '--config', args.config, '--backend', args.backend, '--model', args.model, '--dataset', 'gsm8k', '--split', 'calibration', '--limit', str(args.cal_limit), '--seed', '42', '--calibration', cal_path, '--output', cal_preds_path], log_file)
    if os.path.exists(ckpt_path) and os.path.exists(traj_path) and len(load_jsonl(traj_path)) > 0:
        print(f"\n[SKIP] Reusing existing controller {ckpt_path}", flush=True)
    else:
        if os.path.exists(ckpt_path) and os.path.exists(traj_path) and len(load_jsonl(traj_path)) > 0:
            print("\n[SKIP] Reusing controller", ckpt_path, flush=True)
        else:
            run_cmd([py, '-m', 'calm_delib.cli', 'collect', '--config', args.config, '--backend', args.backend, '--model', args.model, '--dataset', 'gsm8k', '--split', 'controller', '--limit', str(args.train_limit), '--seed', '42', '--calibration', cal_path, '--output', traj_path], log_file)
            run_cmd([py, '-m', 'calm_delib.cli', 'train', '--input', traj_path, '--checkpoint', ckpt_path, '--seed', '42'], log_file)

    modes = ['single', 'fixed', 'heuristic', 'learned']
    datasets = ['mock'] if args.backend == 'mock' else args.datasets
    per_run_records = []

    for ds in datasets:
        for mode in modes:
            for seed in args.seeds:
                out_file = f"outputs/raw/{suffix}_{ds}_{mode}_seed{seed}.jsonl"
                cmd = [py, '-m', 'calm_delib.cli', 'run', '--config', args.config, '--backend', args.backend, '--model', args.model, '--dataset', ds, '--split', 'test', '--mode', mode, '--limit', str(args.eval_limit), '--seed', str(seed), '--calibration', cal_path, '--checkpoint', ckpt_path, '--output', out_file]
                if os.path.exists(out_file) and len(load_jsonl(out_file)) >= args.eval_limit:
                    print(f"\n[SKIP] Reusing existing {out_file}", flush=True)
                    wall_sec = 0.0
                else:
                    if os.path.exists(out_file) and len(load_jsonl(out_file)) >= args.eval_limit:
                        print("\n[SKIP] Reusing", out_file, flush=True)
                        wall_sec = 0.0
                    else:
                        _, wall_sec = run_cmd(cmd, log_file)
                rows = load_jsonl(out_file)
                if not rows:
                    raise RuntimeError(f'No evaluation rows produced: {out_file}')
                stats = summarize_rows(rows)
                per_run_records.append({'backend': args.backend, 'model': 'mock' if args.backend == 'mock' else args.model, 'dataset': ds, 'mode': mode, 'seed': seed, 'wall_sec': round(wall_sec, 2), **stats})

    if not per_run_records:
        raise RuntimeError('No experiment runs completed; refusing to write empty summaries.')
    
    per_seed_csv = f"outputs/summaries/main_per_seed_{suffix}.csv"
    with open(per_seed_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(per_run_records[0].keys()))
        writer.writeheader(); writer.writerows(per_run_records)

    aggregated = []
    for ds in datasets:
        for mode in modes:
            sub = [r for r in per_run_records if r['dataset'] == ds and r['mode'] == mode]
            agg = {'backend': args.backend, 'model': 'mock' if args.backend == 'mock' else args.model, 'dataset': ds, 'mode': mode, 'seeds': len(sub), 'items_per_seed': sub[0]['n']}
            for k in ['accuracy', 'avg_tokens', 'avg_rounds', 'avg_verify', 'avg_latency', 'ece', 'brier']:
                vals = [r[k] for r in sub]
                agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
                agg[f"{k}_std"] = round(float(np.std(vals)), 4)
            aggregated.append(agg)

    agg_csv = f"outputs/summaries/main_aggregated_{suffix}.csv"
    with open(agg_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(aggregated[0].keys()))
        writer.writeheader(); writer.writerows(aggregated)
    with open(f"outputs/summaries/main_aggregated_{suffix}.json", 'w', encoding='utf-8') as f:
        json.dump(aggregated, f, indent=2)
    print(f"\n[DONE] Saved summaries to {agg_csv} and {per_seed_csv}")

if __name__ == '__main__':
    main()
