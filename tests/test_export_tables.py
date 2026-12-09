import json
import os
import tempfile
import unittest
from pathlib import Path

from experiments import export_tables


class TestExportTables(unittest.TestCase):
    def test_fmt_pm(self):
        self.assertEqual(export_tables.fmt_pm(0.5, 0.05, is_pct=True, dec=1), "50.0% ± 5.0%")
        self.assertEqual(export_tables.fmt_pm(12.345, 0.123, is_pct=False, dec=2), "12.35 ± 0.12")

    def test_main_exports_tables_hf_md(self):
        repo_root = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            summaries = tmp_path / "outputs" / "summaries"
            summaries.mkdir(parents=True, exist_ok=True)

            (summaries / "calibrator_hf.json").write_text(json.dumps({"T": 1.25}), encoding="utf-8")
            (summaries / "main_aggregated_hf.json").write_text(
                json.dumps([
                    {
                        "mode": "heuristic",
                        "accuracy_mean": 0.65,
                        "accuracy_std": 0.02,
                        "avg_tokens_mean": 120.0,
                        "avg_tokens_std": 4.5,
                        "avg_rounds_mean": 2.0,
                        "avg_rounds_std": 0.1,
                        "avg_verify_calls_mean": 0.5,
                        "avg_verify_calls_std": 0.05,
                        "ece_mean": 0.04,
                        "ece_std": 0.01,
                        "brier_mean": 0.18,
                        "brier_std": 0.02,
                    }
                ]),
                encoding="utf-8",
            )
            (summaries / "ablations_hf.json").write_text(
                json.dumps({
                    "results": [
                        {
                            "ablate": "no_verify",
                            "accuracy_mean": 0.60,
                            "accuracy_std": 0.03,
                            "avg_tokens_mean": 100.0,
                            "avg_tokens_std": 2.0,
                            "avg_rounds_mean": 1.8,
                            "avg_rounds_std": 0.1,
                            "avg_verify_calls_mean": 0.0,
                            "avg_verify_calls_std": 0.0,
                            "ece_mean": 0.05,
                            "ece_std": 0.01,
                        }
                    ]
                }),
                encoding="utf-8",
            )

            try:
                os.chdir(tmp_path)
                export_tables.main()
            finally:
                os.chdir(repo_root)

            out_md = summaries / "tables_hf.md"
            self.assertTrue(out_md.exists())
            content = out_md.read_text(encoding="utf-8")
            self.assertIn("1.2500", content)
            self.assertIn("heuristic", content)
            self.assertIn("65.00% ± 2.00%", content)
            self.assertIn("no_verify", content)


if __name__ == "__main__":
    unittest.main()


class TestReadmeInjection(unittest.TestCase):
    def test_idempotent_injection(self):
        with tempfile.TemporaryDirectory() as tmp:
            readme = Path(tmp) / "README.md"
            readme.write_text(
                "# CALM-Delib\n\n<!-- RESULTS_START -->\nold\n<!-- RESULTS_END -->\n",
                encoding="utf-8",
            )
            block = "## 1. Main Multi-Seed Benchmark\n\n| Mode | Acc |\n| :--- | :---: |\n| heuristic | 70.00% |\n"
            self.assertTrue(export_tables.inject_results_into_readme(block, readme))
            first = readme.read_text(encoding="utf-8")
            self.assertIn("heuristic | 70.00%", first)
            self.assertNotIn("old", first)

            self.assertTrue(export_tables.inject_results_into_readme(block, readme))
            second = readme.read_text(encoding="utf-8")
            self.assertEqual(first, second)


class TestReadmeInjection(unittest.TestCase):
    def test_idempotent_injection(self):
        with tempfile.TemporaryDirectory() as tmp:
            readme = Path(tmp) / "README.md"
            readme.write_text(
                "# CALM-Delib\n\n<!-- RESULTS_START -->\nold\n<!-- RESULTS_END -->\n",
                encoding="utf-8",
            )
            block = "## 1. Main Multi-Seed Benchmark\n\n| Mode | Acc |\n| :--- | :---: |\n| heuristic | 70.00% |\n"
            self.assertTrue(export_tables.inject_results_into_readme(block, readme))
            first = readme.read_text(encoding="utf-8")
            self.assertIn("heuristic | 70.00%", first)
            self.assertNotIn("old", first)

            self.assertTrue(export_tables.inject_results_into_readme(block, readme))
            second = readme.read_text(encoding="utf-8")
            self.assertEqual(first, second)
