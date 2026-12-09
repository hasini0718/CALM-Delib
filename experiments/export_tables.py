import json
from pathlib import Path

def fmt_pm(mean, std, is_pct=False, dec=2):
    if is_pct:
        return f"{mean*100:.{dec}f}% ± {std*100:.{dec}f}%"
    return f"{mean:.{dec}f} ± {std:.{dec}f}"

START_MARKER = "<!-- RESULTS_START -->"
END_MARKER = "<!-- RESULTS_END -->"


def inject_results_into_readme(results_md: str, readme_path: Path = Path("README.md")) -> bool:
    if not readme_path.exists():
        return False
    content = readme_path.read_text(encoding="utf-8")
    start_idx = content.find(START_MARKER)
    end_idx = content.find(END_MARKER)
    if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
        return False
    inner_start = start_idx + len(START_MARKER)
    replacement = f"\n{results_md.strip()}\n"
    updated = content[:inner_start] + replacement + content[end_idx:]
    if updated != content:
        readme_path.write_text(updated, encoding="utf-8")
    return True


def main():
    main_path = Path("outputs/summaries/main_aggregated_hf.json")
    abl_path = Path("outputs/summaries/ablations_hf.json")
    cal_path = Path("outputs/summaries/calibrator_hf.json")

    lines = ["# PARAM RUDRA GPU Benchmark Results (Qwen2.5-3B-Instruct on GSM8K)\n"]
    if cal_path.exists():
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        lines.append(f"- **Temperature Scaling Parameter ($T$):** `{cal.get('T', 'N/A'):.4f}`\n")

    if main_path.exists():
        data = json.loads(main_path.read_text(encoding="utf-8"))
        rows = data if isinstance(data, list) else data.get("results", list(data.values()))
        lines.append("## 1. Main Multi-Seed Benchmark (3 Seeds, 200 Eval Items/Seed)\n")
        lines.append("| Mode | Accuracy | Avg Tokens | Avg Rounds | Verify Calls | ECE | Brier |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in rows:
            mode = r.get("mode", r.get("name", "unknown"))
            acc = fmt_pm(r["accuracy_mean"], r.get("accuracy_std", 0.0), is_pct=True)
            tok = fmt_pm(r["avg_tokens_mean"], r.get("avg_tokens_std", 0.0), dec=1)
            rnd = fmt_pm(r["avg_rounds_mean"], r.get("avg_rounds_std", 0.0), dec=2)
            ver = fmt_pm(r.get("avg_verify_calls_mean", 0.0), r.get("avg_verify_calls_std", 0.0), dec=2)
            ece = fmt_pm(r["ece_mean"], r.get("ece_std", 0.0), dec=4)
            bri = fmt_pm(r["brier_mean"], r.get("brier_std", 0.0), dec=4)
            lines.append(f"| {mode} | {acc} | {tok} | {rnd} | {ver} | {ece} | {bri} |")
        lines.append("")

    if abl_path.exists():
        adata = json.loads(abl_path.read_text(encoding="utf-8"))
        arows = adata if isinstance(adata, list) else adata.get("results", list(adata.values()))
        lines.append("## 2. Controller Feature & Action Ablations (3 Seeds, 200 Eval Items/Seed)\n")
        lines.append("| Ablation | Accuracy | Avg Tokens | Avg Rounds | Verify Calls | ECE |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for r in arows:
            abl = r.get("ablate", r.get("name", "unknown"))
            acc = fmt_pm(r["accuracy_mean"], r.get("accuracy_std", 0.0), is_pct=True)
            tok = fmt_pm(r["avg_tokens_mean"], r.get("avg_tokens_std", 0.0), dec=1)
            rnd = fmt_pm(r["avg_rounds_mean"], r.get("avg_rounds_std", 0.0), dec=2)
            ver = fmt_pm(r.get("avg_verify_calls_mean", 0.0), r.get("avg_verify_calls_std", 0.0), dec=2)
            ece = fmt_pm(r["ece_mean"], r.get("ece_std", 0.0), dec=4)
            lines.append(f"| {abl} | {acc} | {tok} | {rnd} | {ver} | {ece} |")
        lines.append("")

    out = Path("outputs/summaries/tables_hf.md")
    rendered = "\n".join(lines)
    out.write_text(rendered, encoding="utf-8")
    inject_results_into_readme(rendered)
    print(out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
