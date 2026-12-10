import json, zipfile
from pathlib import Path

def main():
    tables_md = Path("outputs/summaries/tables_hf_extended.md")
    main_json = Path("outputs/summaries/main_aggregated_hf_extended.json")
    abl_json = Path("outputs/summaries/ablations_hf_extended.json")
    report_path = Path("PROJECT_REPORT.md")

    if not tables_md.exists() or not main_json.exists():
        raise FileNotFoundError(
            "Extended benchmark outputs not found yet. Wait for Slurm job 125071 to finish first."
        )

    table_content = tables_md.read_text(encoding="utf-8").strip()
    report = report_path.read_text(encoding="utf-8")

    marker_start = "<!-- EXTENDED_RESULTS_START -->"
    marker_end = "<!-- EXTENDED_RESULTS_END -->"

    section_15 = (
        f"\n## 15. Extended Multi-Dataset & Ablation Results (`hf_extended`)\n\n"
        f"{marker_start}\n{table_content}\n{marker_end}\n"
    )

    if marker_start in report and marker_end in report:
        s_idx = report.index(marker_start) + len(marker_start)
        e_idx = report.index(marker_end)
        report = report[:s_idx] + "\n" + table_content + "\n" + report[e_idx:]
    else:
        report = report.rstrip() + "\n" + section_15

    report = report.replace(
        "- **Queued extended multi-dataset run (`hf_extended` tag, Slurm Job `125071`):**",
        "- **Completed extended multi-dataset run (`hf_extended` tag, Slurm Job `125071`):**"
    ).replace(
        "  - Results for SVAMP, AIME 2024, AMC, and the extended ablations remain\n"
        "    **pending** until Slurm Job `125071` completes and must not be reported\n"
        "    as zero or estimated beforehand.",
        "  - Completed and recorded in Section 15 and `outputs/summaries/tables_hf_extended.md`."
    )

    report_path.write_text(report, encoding="utf-8")
    print("Updated PROJECT_REPORT.md with extended benchmark results.")

    writeup_path = Path("TWO_PAGE_WRITEUP.md")
    if writeup_path.exists():
        w = writeup_path.read_text(encoding="utf-8")
        w_start = "<!-- EXTENDED_WRITEUP_START -->"
        w_end = "<!-- EXTENDED_WRITEUP_END -->"
        if w_start in w and w_end in w:
            ws = w.index(w_start) + len(w_start)
            we = w.index(w_end)
            w = w[:ws] + "\n" + table_content + "\n" + w[we:]
            writeup_path.write_text(w, encoding="utf-8")
            print("Updated TWO_PAGE_WRITEUP.md with extended benchmark results.")

    # Rebuild clean submission zip excluding raw cache/git artifacts
    zip_path = Path("CALM-Delib_Submission.zip")
    include_dirs = ["calm_delib", "configs", "experiments", "tests", "figures", "figures_extended", "outputs/summaries"]
    include_files = ["README.md", "PROJECT_REPORT.md", "TWO_PAGE_WRITEUP.md", "run_eod_fast.sh", "run_extended_benchmarks.sh", "requirements.txt", "requirements-llm.txt"]

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in include_files:
            p = Path(fname)
            if p.exists():
                zf.write(p, p.as_posix())
        for dname in include_dirs:
            d = Path(dname)
            if d.exists():
                for f in sorted(d.rglob("*")):
                    if f.is_file() and "__pycache__" not in f.parts:
                        zf.write(f, f.as_posix())

    print(f"Rebuilt {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB).")

if __name__ == "__main__":
    main()
