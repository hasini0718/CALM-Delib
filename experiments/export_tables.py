import json
from pathlib import Path

START_MARKER = "<!-- RESULTS_START -->"
END_MARKER = "<!-- RESULTS_END -->"

def fmt_pm(mean, std, is_pct=False, dec=2):
    if is_pct:
        return f"{mean*100:.{dec}f}% ± {std*100:.{dec}f}%"
    return f"{mean:.{dec}f} ± {std:.{dec}f}"

def fmt_mean(mean, is_pct=False, dec=2):
    return f"{mean*100:.{dec}f}%" if is_pct else f"{mean:.{dec}f}"

def load_rows(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return data.get("results", list(data.values()))
    return []

def inject_results_into_readme(results_md, path=Path("README.md")):
    path = Path(path)
    if not path.exists():
        return False

    content = path.read_text(encoding="utf-8")
    start = content.find(START_MARKER)
    end = content.find(END_MARKER)

    if start == -1 or end == -1 or end <= start:
        return False

    inner_start = start + len(START_MARKER)
    updated = content[:inner_start] + "\n" + results_md.strip() + "\n" + content[end:]

    if updated != content:
        path.write_text(updated, encoding="utf-8")

    return True


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv if argv is not None else [])
    suffix = f"hf_{args.tag}" if args.tag else "hf"
    main_path = Path(f"outputs/summaries/main_aggregated_{suffix}.json")
    abl_path = Path(f"outputs/summaries/ablations_{suffix}.json")
    cal_path = Path(f"outputs/summaries/calibrator_{suffix}.json")

    lines = ["# PARAM RUDRA GPU Benchmark Results (Qwen2.5-3B-Instruct)\n"]

    if cal_path.exists():
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        t = cal.get("temperature", cal.get("T"))
        if isinstance(t, (int, float)):
            lines.append(f"- **Temperature Scaling Parameter ($T$):** `{t:.4f}`\n")

    if main_path.exists():
        rows = load_rows(main_path)
        lines.append("## 1. Main Multi-Seed Benchmark")
        n_seeds = rows[0].get("seeds", 3) if rows else 3
        n_items = rows[0].get("items_per_seed", "N/A") if rows else "N/A"
        total = n_seeds * n_items if isinstance(n_items, int) else "N/A"
        lines.append(f"{n_seeds} seeds; {n_items} evaluation items per seed ({total} items per dataset and mode).\n")
        lines.append("| Dataset | Mode | Accuracy | Avg Tokens | Avg Rounds | Verify Calls | ECE | Brier |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in rows:
            dataset = r.get("dataset", "unknown")
            mode = r.get("mode", r.get("name", "unknown"))
            acc = fmt_pm(r["accuracy_mean"], r.get("accuracy_std", 0), True)
            tok = fmt_pm(r["avg_tokens_mean"], r.get("avg_tokens_std", 0), dec=1)
            rnd = fmt_pm(r["avg_rounds_mean"], r.get("avg_rounds_std", 0))
            ver = fmt_pm(r.get("avg_verify_mean", r.get("avg_verify_calls_mean", 0)),
                         r.get("avg_verify_std", r.get("avg_verify_calls_std", 0)))
            ece = fmt_pm(r["ece_mean"], r.get("ece_std", 0), dec=4)
            bri = fmt_pm(r["brier_mean"], r.get("brier_std", 0), dec=4) if isinstance(r.get("brier_mean"), (int, float)) else "N/A"
            lines.append(f"| {dataset} | {mode} | {acc} | {tok} | {rnd} | {ver} | {ece} | {bri} |")
        lines.append("")

    if abl_path.exists():
        rows = load_rows(abl_path)
        lines.append("## 2. Controller Feature and Action Ablations")
        n_seeds = rows[0].get("seeds", 3) if rows else 3
        n_items = rows[0].get("items_per_seed", "N/A") if rows else "N/A"
        ds_name = rows[0].get("dataset", "unknown").upper() if rows else "UNKNOWN"
        total = n_seeds * n_items if isinstance(n_items, int) else "N/A"
        lines.append(f"{n_seeds} seeds; {n_items} evaluation items per seed ({total} items per ablation variant on {ds_name}).")
        lines.append("Accuracy and token values are mean ± standard deviation; other columns show means only.\n")
        lines.append("| Ablation | Accuracy | Avg Tokens | Avg Rounds | Verify Calls | ECE | Brier |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in rows:
            label = r.get("variant", r.get("ablate", r.get("name", "unknown")))
            acc = fmt_pm(r["accuracy_mean"], r.get("accuracy_std", 0), True)
            tok = fmt_pm(r.get("tokens_mean", r.get("avg_tokens_mean", 0)),
                         r.get("tokens_std", r.get("avg_tokens_std", 0)), dec=1)
            rnd = fmt_mean(r.get("rounds_mean", r.get("avg_rounds_mean", 0)))
            ver = fmt_mean(r.get("verify_mean", r.get("avg_verify_mean", 0)))
            ece = fmt_mean(r["ece_mean"], dec=4)
            bri = fmt_mean(r["brier_mean"], dec=4) if isinstance(r.get("brier_mean"), (int, float)) else "N/A"
            lines.append(f"| {label} | {acc} | {tok} | {rnd} | {ver} | {ece} | {bri} |")
        lines.append("")

    rendered = "\n".join(lines)
    out = Path(f"outputs/summaries/tables_{suffix}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(rendered, encoding="utf-8")
    if not args.tag:
        inject_results_into_readme(rendered)
    print(rendered)

if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
