import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse, csv, json, os, subprocess
import numpy as np

def run_cmd(cmd, log_file):
    print(f"\n[ABLATION] {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True)
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(f"=== CMD: {' '.join(cmd)} ===\n{res.stdout}\n")
        if res.stderr:
            f.write(f"[STDERR]\n{res.stderr}\n")
    if res.returncode != 0:
        print(res.stderr[-800:])
        sys.exit(res.returncode)

def load_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]

def main():
    p = argparse.ArgumentParser(description='Run CALM-Delib component ablations')
    p.add_argument('--backend', choices=['mock', 'hf'], default='hf')
    p.add_argument('--model', default='Qwen/Qwen2.5-3B-Instruct')
    p.add_argument('--dataset', default='gsm8k')
    p.add_argument('--eval-limit', type=int, default=150)
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    p.add_argument('--config', default='configs/calm_delib.yaml')
    p.add_argument('--tag', default='', help='Optional suffix tag for isolated output files')
    args = p.parse_args()

    suffix = f"{args.backend}_{args.tag}" if args.tag else args.backend
    Path('outputs/raw').mkdir(parents=True, exist_ok=True)
    Path('outputs/summaries').mkdir(parents=True, exist_ok=True)
    Path('outputs/logs').mkdir(parents=True, exist_ok=True)
    log_file = f"outputs/logs/ablations_{suffix}.log"
    if os.path.exists(log_file):
        os.remove(log_file)

    py = sys.executable
    cal_path = f"outputs/summaries/calibrator_{suffix}.json"
    if not os.path.exists(cal_path):
        cal_path = f"outputs/summaries/calibrator_{args.backend}.json"
    ckpt_path = f"outputs/summaries/controller_{suffix}.pkl"
    if not os.path.exists(ckpt_path):
        ckpt_path = f"outputs/summaries/controller_{args.backend}.pkl"

    ds = 'mock' if args.backend == 'mock' else args.dataset

    variants = [
        ('Full CALM-Delib (Heuristic)', 'heuristic', 'none', cal_path),
        ('Full CALM-Delib (Learned)', 'learned', 'none', cal_path),
        ('Heuristic w/o Calibration (Raw Conf)', 'heuristic', 'none', 'outputs/no_cal.json'),
        ('Heuristic w/o Disagreement Feature', 'heuristic', 'no_disagree', cal_path),
        ('Heuristic w/o Budget State Feature', 'heuristic', 'no_budget', cal_path),
        ('Heuristic w/o VERIFY Action', 'heuristic', 'no_verify', cal_path),
        ('Heuristic w/o Confidence Feature', 'heuristic', 'no_conf', cal_path),
        ('Learned w/o Calibration (Raw Conf)', 'learned', 'none', 'outputs/no_cal.json'),
        ('Learned w/o Disagreement Feature', 'learned', 'no_disagree', cal_path),
        ('Learned w/o Budget State Feature', 'learned', 'no_budget', cal_path),
        ('Learned w/o VERIFY Action', 'learned', 'no_verify', cal_path),
        ('Learned w/o Confidence Feature', 'learned', 'no_conf', cal_path),
    ]

    from calm_delib.learning import ece, brier
    summary_rows = []

    for label, mode, ablate, cpath in variants:
        if mode == 'learned' and not os.path.exists(ckpt_path):
            print(f"[SKIP] {label} because {ckpt_path} not found.", flush=True)
            continue
        accs, toks, rnds, vers, eces, briers, counts = [], [], [], [], [], [], []
        for seed in args.seeds:
            vtag = label.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('/', '')
            out_file = f"outputs/raw/ablation_{suffix}_{vtag}_s{seed}.jsonl"
            main_equiv = f"outputs/raw/{suffix}_{ds}_{mode}_seed{seed}.jsonl"
            cmd = [
                py, '-m', 'calm_delib.cli', 'run',
                '--config', args.config,
                '--backend', args.backend,
                '--model', args.model,
                '--dataset', ds,
                '--split', 'test',
                '--mode', mode,
                '--ablate', ablate,
                '--limit', str(args.eval_limit),
                '--seed', str(seed),
                '--calibration', cpath,
                '--checkpoint', ckpt_path,
                '--output', out_file,
            ]
            if os.path.exists(out_file) and len(load_jsonl(out_file)) >= args.eval_limit:
                print(f"\n[SKIP] Reusing existing {out_file}", flush=True)
            elif ablate == 'none' and cpath == cal_path and os.path.exists(main_equiv) and len(load_jsonl(main_equiv)) >= args.eval_limit:
                print(f"\n[REUSE] Using {main_equiv}", flush=True)
                out_file = main_equiv
            else:
                run_cmd(cmd, log_file)

            rows = load_jsonl(out_file)[:args.eval_limit]
            if not rows:
                raise RuntimeError(f'No ablation rows produced: {out_file}')
            y = [int(r['correct']) for r in rows]
            c = [float(r['confidence']) for r in rows]
            counts.append(len(rows))
            accs.append(np.mean(y))
            toks.append(np.mean([r['tokens'] for r in rows]))
            rnds.append(np.mean([r['rounds'] for r in rows]))
            vers.append(np.mean([r['verify_calls'] for r in rows]))
            eces.append(ece(c, y))
            briers.append(brier(c, y))

        summary_rows.append({
            'variant': label,
            'mode': mode,
            'ablate': ablate,
            'dataset': ds,
            'seeds': len(args.seeds),
            'items_per_seed': counts[0] if counts else 0,
            'accuracy_mean': round(float(np.mean(accs)), 4),
            'accuracy_std': round(float(np.std(accs)), 4),
            'tokens_mean': round(float(np.mean(toks)), 1),
            'tokens_std': round(float(np.std(toks)), 1),
            'rounds_mean': round(float(np.mean(rnds)), 2),
            'verify_mean': round(float(np.mean(vers)), 2),
            'ece_mean': round(float(np.mean(eces)), 4),
            'brier_mean': round(float(np.mean(briers)), 4),
        })

    if not summary_rows:
        raise RuntimeError('No ablation results were produced; refusing to write empty summaries.')

    out_csv = f"outputs/summaries/ablations_{suffix}.csv"
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    with open(f"outputs/summaries/ablations_{suffix}.json", 'w', encoding='utf-8') as f:
        json.dump(summary_rows, f, indent=2)
    print(f"\n[DONE] Saved ablation table to {out_csv}", flush=True)

if __name__ == '__main__':
    main()
