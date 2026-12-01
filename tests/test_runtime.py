import ast
import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from runtime_v23 import PROMPT, TEMPLATE, TOKENS, parse_call, summarize_predictions


class ReleaseChecks(unittest.TestCase):
    def test_training_runtime_matches_original_manifest(self):
        manifest = json.loads((ROOT / "data/v2.3-manifest.json").read_text(encoding="utf-8"))
        sha256 = hashlib.sha256((ROOT / "training/runtime_v23.py").read_bytes()).hexdigest()
        self.assertEqual(sha256, manifest["files"]["runtime_v23.py"]["sha256"])
        self.assertEqual(manifest["files"]["train_final.jsonl"]["rows"], 7202)

    def test_notebook_code_parses_and_contains_no_saved_outputs(self):
        notebook = json.loads((ROOT / "training/train_v23_colab.ipynb").read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))
                self.assertFalse(cell["outputs"])
                self.assertIsNone(cell["execution_count"])

    def test_stt_demo_uses_the_training_prompt_and_token_contract(self):
        spec = json.loads((ROOT / "demos/pc_stt/prompt_spec.json").read_text(encoding="utf-8"))
        self.assertEqual(spec["prompt"], PROMPT)
        self.assertEqual(spec["chat_template"], TEMPLATE)
        self.assertEqual(set(spec["tokens"]), set(TOKENS))
        self.assertEqual(spec["eos_token_id"], spec["tokens"]["<maum_end>"])

    def test_metric_distinguishes_function_from_exact_match(self):
        gold = "<maum_4>(object=2, type=1)<maum_end>"
        wrong_argument = "<maum_4>(object=3, type=1)<maum_end>"
        self.assertEqual(parse_call(wrong_argument)[0], parse_call(gold)[0])
        rows = [{"query": "박자 소리 좀 켜 줄래요", "output": gold, "function": "maum_4"}]
        _, checked = summarize_predictions(rows, [wrong_argument])
        self.assertFalse(checked[0]["correct"])


if __name__ == "__main__":
    unittest.main()
