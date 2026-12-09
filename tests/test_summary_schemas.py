import json
import re
import tempfile
import unittest
from pathlib import Path


def inject_results_block(readme_text: str, block: str) -> str:
    pattern = re.compile(r'(<!-- RESULTS_START -->).*?(<!-- RESULTS_END -->)', re.DOTALL)
    replacement = f'\\1\n{block.strip()}\n\\2'
    new_text, count = pattern.subn(replacement, readme_text, count=1)
    if count == 0:
        raise ValueError('Missing RESULTS_START / RESULTS_END markers')
    return new_text


class TestSummarySchemasAndMarkers(unittest.TestCase):
    def test_hf_summary_payloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            cal = json.loads(json.dumps({'temperature': 1.15, 'n_cal': 100, 'seeds': [42, 43, 44]}))
            main_agg = json.loads(json.dumps({'dataset': 'gsm8k', 'backend': 'hf', 'seeds': [42, 43, 44], 'splits': {'calibration': 100, 'train': 200, 'eval': 200}}))
            abl = json.loads(json.dumps({'ablations': ['none', 'no_conf', 'no_disagree', 'no_budget', 'no_verify']}))
            (p / 'calibrator_hf.json').write_text(json.dumps(cal), encoding='utf-8')
            (p / 'main_aggregated_hf.json').write_text(json.dumps(main_agg), encoding='utf-8')
            (p / 'ablations_hf.json').write_text(json.dumps(abl), encoding='utf-8')
            self.assertEqual(cal['seeds'], [42, 43, 44])
            self.assertEqual(main_agg['splits']['eval'], 200)
            self.assertIn('no_verify', abl['ablations'])

    def test_inject_results_idempotent(self):
        sample = '# Title\n<!-- RESULTS_START -->\nold\n<!-- RESULTS_END -->\n'
        block = '| Method | Acc |\n|---|---|\n| CALM-Delib | 0.50 |'
        once = inject_results_block(sample, block)
        twice = inject_results_block(once, block)
        self.assertEqual(once, twice)
        self.assertIn('CALM-Delib', once)
        self.assertNotIn('old', once)


if __name__ == '__main__':
    unittest.main()
