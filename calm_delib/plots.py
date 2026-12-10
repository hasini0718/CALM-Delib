import argparse, csv, json, glob
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

plt.rcParams.update({'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 11})

def draw_architecture(out_dir):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.5)
    ax.axis('off')

    def box(x, y, w, h, text, color='#E8F1FA', edge='#2B5B84'):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12", fc=color, ec=edge, lw=1.6)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=9.5, fontweight='bold', color='#111111')

    box(0.3, 2.2, 1.6, 1.1, "Input Query\n(GSM8K / SVAMP)", '#F4F6F8', '#4A5568')
    box(2.5, 3.8, 1.8, 0.85, "Agent 1 (Frozen LLM)\nPERSIST/REFINE/CONCEDE", '#E6F4EA', '#1E7E34')
    box(2.5, 2.35, 1.8, 0.85, "Agent 2 (Frozen LLM)\nPERSIST/REFINE/CONCEDE", '#E6F4EA', '#1E7E34')
    box(2.5, 0.9, 1.8, 0.85, "Agent 3 (Frozen LLM)\nPERSIST/REFINE/CONCEDE", '#E6F4EA', '#1E7E34')

    box(5.0, 2.9, 2.1, 1.2, "Temperature Calibrator\nc_cal = sigmoid(logit(c)/T)\n(Train-Derived Split)", '#FFF4E5', '#B76E00')
    box(5.0, 1.1, 2.1, 1.3, "Meta-State Extractor\n[c_cal, Disagreement d_t,\nDelta_consensus, Budget b_t]", '#FFF4E5', '#B76E00')

    box(7.8, 2.0, 2.6, 1.6, "Budget-Aware Controller\n(Heuristic / SoftRankPO Proxy)\nDecides: CONTINUE / VERIFY / STOP", '#F3E8FD', '#6B21A8')
    box(8.1, 0.35, 2.0, 0.9, "Weighted Consensus\nFinal Answer y_hat", '#E8F1FA', '#1D4ED8')

    arrow_kw = dict(arrowstyle='->', lw=1.5, color='#334155')
    for y_a in [4.2, 2.75, 1.3]:
        ax.annotate('', xy=(2.4, y_a), xytext=(2.0, 2.75), arrowprops=arrow_kw)
        ax.annotate('', xy=(4.9, 3.4), xytext=(4.4, y_a), arrowprops=arrow_kw)
        ax.annotate('', xy=(4.9, 1.8), xytext=(4.4, y_a), arrowprops=arrow_kw)
    ax.annotate('', xy=(7.7, 3.0), xytext=(7.2, 3.5), arrowprops=arrow_kw)
    ax.annotate('', xy=(7.7, 2.5), xytext=(7.2, 1.8), arrowprops=arrow_kw)
    ax.annotate('', xy=(9.1, 1.35), xytext=(9.1, 1.9), arrowprops=arrow_kw)
    ax.annotate('CONTINUE / VERIFY Loop', xy=(3.4, 4.75), xytext=(9.1, 3.75),
                arrowprops=dict(arrowstyle='->', lw=1.4, ls='--', color='#B91C1C', connectionstyle="arc3,rad=-0.22"),
                fontsize=9, fontweight='bold', color='#B91C1C', ha='center')

    ax.set_title("CALM-Delib: Calibrated Budget-Aware Adaptive Deliberation Architecture", fontsize=13, fontweight='bold', pad=10)
    plt.savefig(Path(out_dir) / 'fig1_architecture.png', dpi=220, bbox_inches='tight')
    plt.close()

def plot_main_results(summary_json, out_dir):
    if not Path(summary_json).exists():
        return
    data = json.load(open(summary_json, encoding='utf-8'))
    datasets = sorted(list({d['dataset'] for d in data}))
    modes = ['single', 'fixed', 'heuristic', 'learned']
    labels = ['Single-Agent', 'Fixed (3-Rd)', 'CALM (Heur.)', 'CALM (Learned)']
    colors = ['#64748B', '#2563EB', '#16A34A', '#9333EA']

    # Fig 2: Dataset-wise Accuracy Comparison
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(datasets))
    w = 0.19
    for idx, (m, lbl, col) in enumerate(zip(modes, labels, colors)):
        means, stds = [], []
        for ds in datasets:
            row = next((r for r in data if r['dataset'] == ds and r['mode'] == m), None)
            means.append(row['accuracy_mean'] * 100 if row else 0)
            stds.append(row['accuracy_std'] * 100 if row else 0)
        ax.bar(x + (idx - 1.5) * w, means, w, yerr=stds, capsize=3, label=lbl, color=col, edgecolor='black', linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([d.upper() for d in datasets])
    ax.set_ylabel('Solve Rate / Accuracy (%)')
    ax.set_title('Dataset-Wise Accuracy Across Deliberation Strategies (Mean ± Std)')
    ax.set_ylim(0, 105)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.legend()
    plt.savefig(Path(out_dir) / 'fig2_dataset_accuracy.png', dpi=200, bbox_inches='tight')
    plt.close()

    # Fig 3 & 4: Token Usage & Deliberation Rounds Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for idx, (m, lbl, col) in enumerate(zip(modes, labels, colors)):
        toks = [next((r['avg_tokens_mean'] for r in data if r['dataset'] == ds and r['mode'] == m), 0) for ds in datasets]
        rnds = [next((r['avg_rounds_mean'] for r in data if r['dataset'] == ds and r['mode'] == m), 0) for ds in datasets]
        ax1.bar(x + (idx - 1.5) * w, toks, w, label=lbl, color=col, edgecolor='black', linewidth=0.6)
        ax2.bar(x + (idx - 1.5) * w, rnds, w, label=lbl, color=col, edgecolor='black', linewidth=0.6)
    ax1.set_xticks(x); ax1.set_xticklabels([d.upper() for d in datasets])
    ax1.set_ylabel('Mean Tokens per Problem'); ax1.set_title('Token Consumption Comparison'); ax1.grid(axis='y', ls='--', alpha=0.4)
    ax2.set_xticks(x); ax2.set_xticklabels([d.upper() for d in datasets])
    ax2.set_ylabel('Mean Deliberation Rounds'); ax2.set_title('Adaptive Stopping Depth (Rounds)'); ax2.grid(axis='y', ls='--', alpha=0.4)
    ax2.legend(loc='upper right')
    plt.savefig(Path(out_dir) / 'fig3_tokens_and_rounds.png', dpi=200, bbox_inches='tight')
    plt.close()

    # Fig 4: Accuracy vs Token Pareto Frontier
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    markers = ['s', 'o', '^', 'D']
    for ds in datasets:
        for (m, lbl, col), mk in zip(zip(modes, labels, colors), markers):
            row = next((r for r in data if r['dataset'] == ds and r['mode'] == m), None)
            if row:
                ax.scatter(row['avg_tokens_mean'], row['accuracy_mean'] * 100, s=110, color=col, marker=mk, label=f"{ds.upper()} - {lbl}")
    ax.set_xlabel('Mean Tokens per Instance')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Accuracy vs. Inference Cost Trade-off')
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(fontsize=8.5, ncol=2)
    plt.savefig(Path(out_dir) / 'fig4_accuracy_vs_tokens.png', dpi=200, bbox_inches='tight')
    plt.close()

def plot_ablations(ablation_json, out_dir):
    if not Path(ablation_json).exists():
        return
    rows = json.load(open(ablation_json, encoding='utf-8'))
    names = [r['variant'] for r in rows]
    accs = [r['accuracy_mean'] * 100 for r in rows]
    toks = [r['tokens_mean'] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    y_pos = np.arange(len(names))
    ax1.barh(y_pos, accs, color='#2563EB', edgecolor='black', height=0.6)
    ax1.set_yticks(y_pos); ax1.set_yticklabels(names); ax1.invert_yaxis()
    ax1.set_xlabel('Accuracy (%)'); ax1.set_title('Ablation: Impact on Solve Rate'); ax1.grid(axis='x', ls='--', alpha=0.4)

    ax2.barh(y_pos, toks, color='#16A34A', edgecolor='black', height=0.6)
    ax2.set_yticks(y_pos); ax2.set_yticklabels([''] * len(names)); ax2.invert_yaxis()
    ax2.set_xlabel('Mean Tokens'); ax2.set_title('Ablation: Impact on Token Cost'); ax2.grid(axis='x', ls='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(Path(out_dir) / 'fig5_ablation_study.png', dpi=200, bbox_inches='tight')
    plt.close()

def plot_reliability(raw_glob, out_dir):
    files = sorted(glob.glob(raw_glob))
    if not files:
        return
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    ax.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration')
    bins = np.linspace(0, 1, 11)
    for fpath in files[:6]:
        rows = [json.loads(s) for s in open(fpath, encoding='utf-8') if s.strip()]
        if not rows:
            continue
        xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            sub = [r for r in rows if lo <= r['confidence'] < (hi if hi < 1 else 1.0001)]
            if sub:
                xs.append(np.mean([r['confidence'] for r in sub]))
                ys.append(np.mean([r['correct'] for r in sub]))
        if xs:
            ax.plot(xs, ys, 'o-', label=Path(fpath).stem)
    ax.set_xlabel('Predicted Confidence')
    ax.set_ylabel('Observed Empirical Accuracy')
    ax.set_title('Reliability Diagram (Confidence Calibration)')
    ax.grid(True, ls='--', alpha=0.4)
    ax.legend(fontsize=8)
    plt.savefig(Path(out_dir) / 'fig6_reliability_diagram.png', dpi=200, bbox_inches='tight')
    plt.close()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--backend', default='hf')
    p.add_argument('--output', default='figures')
    p.add_argument('--tag', default='')
    args = p.parse_args()
    suffix = f"{args.backend}_{args.tag}" if args.tag else args.backend
    Path(args.output).mkdir(parents=True, exist_ok=True)
    draw_architecture(args.output)
    plot_main_results(f"outputs/summaries/main_aggregated_{suffix}.json", args.output)
    plot_ablations(f"outputs/summaries/ablations_{suffix}.json", args.output)
    plot_reliability(f"outputs/raw/{suffix}_*_seed42.jsonl", args.output)
    print(f"[DONE] Generated publication figures in {args.output}/")

if __name__ == '__main__':
    main()