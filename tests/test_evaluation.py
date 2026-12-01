import contextlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
from analyze_results import analyze
from runtime_v23 import compare_predictions, sha256, summarize_predictions, write_jsonl


class EvaluationChecks(unittest.TestCase):
    def test_recompute_on_synthetic_archive(self):
        gold = "<maum_4>(object=2, type=1)<maum_end>"
        wrong = "<maum_4>(object=3, type=1)<maum_end>"
        row = {"query": "박자 소리 좀 켜 줄래요", "output": gold, "function": "maum_4"}
        past_summary, past = summarize_predictions([row], [wrong])
        new_summary, new = summarize_predictions([row], [gold])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "test.zip"
            output = root / "audit"
            with zipfile.ZipFile(archive, "w") as z:
                def put(name, value):
                    z.writestr(name, json.dumps(value, ensure_ascii=False))

                def put_rows(name, rows):
                    z.writestr(name, "\n".join(json.dumps(r, ensure_ascii=False) for r in rows))

                manifest = {}
                comparisons = {}
                for name in ("eval", "boundary", "diagnostic", "dev"):
                    filename = f"{name}.jsonl"
                    write_jsonl(root / filename, [row])
                    manifest[filename] = {"rows": 1, "sha256": sha256(root / filename)}
                    put(f"baseline_v22/{name}_summary.json", past_summary)
                    put_rows(f"baseline_v22/{name}_predictions.jsonl", past)
                    put(f"merged_{name}_summary.json", new_summary)
                    put_rows(f"merged_{name}_predictions.jsonl", new)
                    comparisons[name] = compare_predictions(past, new)
                put("dataset_manifest.json", {"files": {**manifest, "train_final.jsonl": {
                    "rows": 1, "sha256": sha256(root / "dev.jsonl"),
                }}})
                write_jsonl(root / "train_final.jsonl", [row])
                put("comparison_v22_v23.json", comparisons)
                put_rows("selected_dev_before_merge_predictions.jsonl", new)
                put_rows("dev_epoch_3_predictions.jsonl", new)
                put("trainer_log_history.json", [{"step": 1, "loss": 0.1}])
                put("run_config.json", {"batch_size": 1, "epochs": 1})
                put("training_duration.json", {})
                put("dev_selection.json", {})
            with contextlib.redirect_stdout(io.StringIO()):
                analyze(archive, root, output)
            report = json.loads((output / "재채점_검증결과.json").read_text(encoding="utf-8"))
            self.assertTrue(report["checks"]["merge_dev_predictions_identical"])
            self.assertEqual(report["comparisons"]["eval"]["fixed"], 1)
            self.assertEqual(report["comparisons"]["eval"]["regressed"], 0)
