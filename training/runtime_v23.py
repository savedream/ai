"""Colab/로컬 공용: 입력 무결성, 출력 규격, 평가, 재현 정보. 표준 라이브러리만 사용."""
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

VERSION = "v2.3-2026-10-28"
PROMPT = ("Below is the query from the users, please choose the correct function and "
          "generate the parameters to call the function. Query: ")
TOKENS = [f"<maum_{i}>" for i in range(6)] + ["<maum_end>"]
TEMPLATE = ("{%- for message in messages %}{%- if message.role == 'user' %}{{ bos_token }}"
            "{{ 'Below is the query from the users, please choose the correct function and generate the parameters to call the function. Query: ' }}"
            "{{ message.content }}{{ ' Response:' }}{%- elif message.role == 'assistant' %}{{ message.content }}{%- endif %}{%- endfor %}")
KEYS = {
    "maum_0": ["situation", "conscious", "breathing", "bleeding", "movement", "scene_danger"],
    "maum_1": ["answer", "conscious", "breathing", "bleeding", "movement", "scene_danger"],
    "maum_2": ["conscious", "breathing", "bleeding", "movement", "scene_danger"],
    "maum_3": ["scope", "speed"], "maum_4": ["object", "type"], "maum_5": ["type"],
}
SLOTS = ["conscious", "breathing", "bleeding", "movement", "scene_danger"]
NAMES = {"maum_0": "상황 설명", "maum_1": "확인 응답", "maum_2": "정정",
         "maum_3": "반복 요청", "maum_4": "기능 요청", "maum_5": "기타"}
VALUES = {"situation": {-1, *range(1, 16)}, "conscious": {-1, 0, 1, 2},
          "breathing": {-1, 0, 1, 2}, "bleeding": {-1, 0, 1}, "movement": {-1, 0, 1},
          "scene_danger": {-1, 0, 1}, "answer": {1, 2, 3}, "scope": {1, 2, 3},
          "speed": {0, 1}, "object": {-1, 1, 2, 3, 4, 5}}
M4 = {(-1, 1), (-1, 2), (1, 1), (2, 1), (2, 2), (3, 1), (3, 2), (3, 3),
      (3, 4), (4, 1), (4, 2), (5, 1), (5, 2)}


def normalized(text):
    return "".join(text.split())


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def parse_call(text):
    """완전 일치 형식: 추가 설명/공백/키 누락/두 함수/미정의 값은 허용하지 않음."""
    m = re.fullmatch(r"<(maum_[0-5])>\((.*?)\)<maum_end>", text)
    if not m:
        raise ValueError("함수 호출 문법")
    function, body = m.groups()
    pairs = []
    for item in body.split(", "):
        match = re.fullmatch(r"([a-z_]+)=(-?\d+)", item)
        if not match:
            raise ValueError("key=int 형식")
        pairs.append((match[1], int(match[2])))
    if [k for k, _ in pairs] != KEYS[function]:
        raise ValueError("키 순서/필수 키/중복 키")
    args = dict(pairs)
    for k, v in pairs:
        if k in VALUES and v not in VALUES[k]:
            raise ValueError(f"인자 범위 {k}={v}")
    if function == "maum_4" and (args["object"], args["type"]) not in M4:
        raise ValueError("object/type 조합")
    if function == "maum_5" and args["type"] not in {1, 2, 3, 4}:
        raise ValueError("기타 type")
    return function, args


def validate_rows(rows, allow_spacing_variants=False):
    seen = {}
    raw_seen = set()
    for i, r in enumerate(rows, 1):
        assert r.get("query") and r.get("output") and r.get("function"), (i, "필수값")
        q = r["query"]
        assert re.fullmatch(r"[가-힣]+(?: [가-힣]+)*", q), (i, "한글/공백", q)
        f, _ = parse_call(r["output"])
        assert f == r["function"], (i, "기능 불일치")
        assert q not in raw_seen, (i, "완전 동일 문장", q)
        raw_seen.add(q)
        key = normalized(q)
        if key in seen:
            assert allow_spacing_variants and seen[key] == r['output'], (i, "동일 문장/상충", q)
        seen[key] = r['output']
    return {"rows": len(rows), "by_function": dict(Counter(r["function"] for r in rows))}


def validate_package(folder):
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for filename, expected in manifest["files"].items():
        assert sha256(folder / filename) == expected["sha256"], f"변경되거나 누락된 파일: {filename}"
    names = ["train", "with_space", "train_final", "eval", "boundary", "diagnostic", "dev", "test"]
    data = {n: read_jsonl(folder / (n + ".jsonl")) for n in names}
    summary = {n: validate_rows(rows, allow_spacing_variants=(n == 'train_final')) for n, rows in data.items()}
    qs = {n: {normalized(r["query"]) for r in rows} for n, rows in data.items()}
    for a in ["train", "train_final"]:
        for b in ["eval", "boundary", "diagnostic", "dev", "test"]:
            assert not qs[a] & qs[b], (a, b, "누수")
    holdouts = ["eval", "boundary", "diagnostic", "dev", "test"]
    for i, a in enumerate(holdouts):
        for b in holdouts[i + 1:]:
            assert not qs[a] & qs[b], (a, b, "평가 분할 겹침")
    pairs = lambda rs: {(r["query"], r["output"]) for r in rs}
    originals = {normalized(r['query']): r['output'] for r in data['train']}
    for r in data['with_space']:
        assert originals.get(normalized(r['query'])) == r['output'], ('변이 원문/정답', r['query'])
    assert pairs(data["train"]) <= pairs(data["train_final"])
    assert pairs(data["train_final"]) <= pairs(data["train"]) | pairs(data["with_space"])
    assert len(data["train_final"]) - len(data["train"]) == int(len(data["with_space"]) * .25)
    return data, summary


def summarize_predictions(rows, predictions):
    assert len(rows) == len(predictions)
    counts = {k: defaultdict(lambda: [0, 0]) for k in ["by_function", "by_sub_function", "by_category"]}
    slot_all, slot_mentioned = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    records, function_ok, malformed, extra = [], 0, 0, Counter()
    for r, p in zip(rows, predictions):
        good = p == r["output"]
        gold_f, gold_a = parse_call(r["output"])
        prefix = re.match(r"^<(maum_[0-5])>", p)
        function_ok += bool(prefix and prefix[1] == gold_f)
        try:
            pred_f, pred_a = parse_call(p)
        except ValueError:
            pred_f, pred_a = None, {}
            malformed += 1
        for k, field in [("by_function", "function"), ("by_sub_function", "sub_function"), ("by_category", "category")]:
            label = r.get(field, "") or "미분류"
            counts[k][label][0] += int(good)
            counts[k][label][1] += 1
        for slot in SLOTS:
            if slot not in gold_a:
                continue
            ok = pred_f == gold_f and pred_a.get(slot) == gold_a[slot]
            slot_all[slot][0] += int(ok)
            slot_all[slot][1] += 1
            if gold_a[slot] != -1:
                slot_mentioned[slot][0] += int(ok)
                slot_mentioned[slot][1] += 1
            elif pred_a.get(slot, -1) != -1:
                extra[slot] += 1
        records.append({"sample_id": r.get("sample_id"), "query": r["query"], "gold": r["output"],
                        "pred": p, "correct": good, "function": gold_f,
                        "sub_function": r.get("sub_function", ""), "category": r.get("category", "")})
    n = len(rows)
    correct = sum(x["correct"] for x in records)
    result = {"rows": n, "correct": correct, "exact_match": correct / n if n else None,
              "function_acc": function_ok / n if n else None, "format_errors": malformed,
              "leading_ws": sum(p != p.lstrip() for p in predictions),
              **{k: dict(v) for k, v in counts.items()}, "slots_all": dict(slot_all),
              "slots_mentioned": dict(slot_mentioned), "slots_hallucinated": dict(extra)}
    return result, records


def compare_predictions(old_records, new_records):
    old = {x["query"]: x for x in old_records}
    new = {x["query"]: x for x in new_records}
    assert old.keys() == new.keys(), "비교할 문장 집합이 다릅니다"
    assert all(old[q]["gold"] == new[q]["gold"] for q in old), "정답 버전이 다릅니다"
    improved = [q for q in old if not old[q]["correct"] and new[q]["correct"]]
    regressed = [q for q in old if old[q]["correct"] and not new[q]["correct"]]
    return {"rows": len(old), "fixed": len(improved), "regressed": len(regressed),
            "fixed_queries": improved, "regressed_queries": regressed}
