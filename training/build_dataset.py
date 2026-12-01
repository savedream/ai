"""원본을 보존하며 v2.3 XLSX/JSONL/Colab 패키지를 재생성한다."""
import argparse
import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from runtime_v23 import (KEYS, VERSION, normalized, read_jsonl,
                         sha256, validate_package, validate_rows, write_json, write_jsonl)

HERE = Path(__file__).resolve().parent
CATEGORIES = {
    "g01": "g01 신고 요청·완료·도착", "g02": "g02 정정·관찰·미확인 호흡",
    "g03": "g03 심한·경미·멎은 출혈", "g04": "g04 움직임·의식",
    "g05": "g05 목 부상·기도폐쇄", "g06": "g06 처치 질문·반복",
}


def target(label, query):
    a = {k: -1 for k in ["situation", "conscious", "breathing", "bleeding", "movement", "scene_danger"]}
    f, sub = "maum_0", "상황 불명확 (관찰만 말함)"
    if label in {"request", "arrival", "question"}:
        f = "maum_5"
        t = {"request": 2, "arrival": 4, "question": 3}[label]
        a = {"type": t}
        sub = {2: "범위 밖: 신고·구조 요청", 3: "범위 밖: 응급처치 방법 질문", 4: "범위 밖: 구급대 도착·인계"}[t]
    elif label in {"done", "unknown_answer"}:
        f = "maum_1"
        a = {k: -1 for k in KEYS[f]}
        a["answer"] = 1 if label == "done" else 3
        sub = "긍정: 내용 답변" if label == "done" else "미확인"
    elif label.startswith("correct_b"):
        f = "maum_2"
        a = {k: -1 for k in KEYS[f]}
        a["breathing"] = int(label[-1])
        sub = "정정: 호흡 있음" if label[-1] == "1" else "정정: 호흡 없음/비정상"
    elif label.startswith("repeat"):
        f = "maum_3"
        a = {"scope": int(label[6]), "speed": int(label.endswith("slow"))}
        sub = {1: "직전 안내", 2: "현재 단계"}[a["scope"]] + (" 천천히" if a["speed"] else "")
    elif label in {"obs_b1", "obs_b0", "uncon_b1"}:
        a["breathing"] = int(label[-1])
        if label == "obs_b0":
            a["situation"], sub = 1, "심정지 의심"
        if label == "uncon_b1":
            a["conscious"], sub = 0, "상황 불명확"
    elif label.startswith("bleed_"):
        a["bleeding"] = 0 if label == "bleed_none" else 1
        if label.startswith("bleed_high"):
            a["situation"], sub = 4, "심한 출혈"
        if label.endswith("_self"):
            a["conscious"] = 1
    elif label in {"move1", "move0", "conscious1", "conscious2"}:
        a["movement" if label.startswith("move") else "conscious"] = int(label[-1])
    elif label.startswith("answer_move"):
        f = "maum_1"
        a = {k: -1 for k in KEYS[f]}
        first = query.split()[0]
        positive = first in {"네", "예", "응", "맞아요"}
        assert positive or first in {"아니요", "아뇨", "아니", "아냐"}, query
        a["answer"], a["movement"] = (1 if positive else 2), int(label[-1])
        sub = ("긍정" if positive else "부정") + (": 움직임 가능" if label[-1] == "1" else ": 움직임 불가")
    elif label.startswith("neck"):
        a["situation"], sub = 5, "머리/목/허리 손상 의심"
        if label.endswith("self"):
            a["conscious"] = 1
    elif label.startswith("choke"):
        a["situation"], sub = 2, "기도폐쇄"
        if label != "choke_unknown":
            a["breathing"] = int(label[5])
        if label.endswith("self"):
            a["conscious"] = 1
    else:
        raise ValueError(label)
    return {"query": query, "output": f"<{f}>(" + ", ".join(f"{k}={a[k]}" for k in KEYS[f]) + ")<maum_end>",
            "function": f, "sub_function": sub}


def additions(augmentation):
    result = defaultdict(list)
    count = Counter()
    with augmentation.open(encoding="utf-8", newline="") as f:
        for line in csv.DictReader(f, delimiter="\t"):
            split, cat, label, query = (line[k] for k in ["split", "category", "label", "query"])
            assert split in {"train", "dev", "test"} and cat in CATEGORIES
            count[split, cat] += 1
            row = target(label, query)
            row.update(sample_id=f"V23-{split.upper()}-{cat.upper()}-{count[split, cat]:03d}",
                       category=CATEGORIES[cat], label_code=label,
                       source="AI 작성·동일 작성자 규칙 대조·독립 사람 검수 미실시")
            result[split].append(row)
    for split, expected in [("train", 40), ("dev", 20), ("test", 20)]:
        assert all(count[split, cat] == expected for cat in CATEGORIES), (split, count)
    return dict(result)


def new_space(rows, old_queries):
    """새 원문의 글자를 보존하며 한 군데 공백만 추가/삭제한다."""
    rng = random.Random(20261028)
    result = []
    for r in rows:
        q = r["query"]
        insert = [i for i in range(1, len(q)) if q[i - 1] != " " and q[i] != " "]
        delete = [i for i, ch in enumerate(q) if ch == " "]
        if rng.random() < .7 and insert:
            i = rng.choice(insert)
            v = q[:i] + " " + q[i:]
        else:
            i = rng.choice(delete)
            v = q[:i] + q[i + 1:]
        assert normalized(q) == normalized(v) and v not in old_queries and v != q
        result.append({**r, "query": v, "original_query": q, "sample_id": r["sample_id"] + "-WS"})
        old_queries.add(v)
    return result


def build(base_dir: Path, augmentation: Path, out: Path):
    extra = additions(augmentation)
    base = {name: read_jsonl(base_dir / f"{name}.jsonl") for name in ["train", "with_space", "train_final", "eval", "boundary", "diagnostic"]}
    for name, rows in extra.items():
        validate_rows(rows)
    # 공백 제거 비교: 변이 시트는 원문과 의도적으로 같으므로 별도 검사한다.
    reserved = {}
    for name in ["train", "eval", "boundary", "diagnostic"]:
        for row in base[name]:
            reserved[normalized(row["query"])] = ("v2.2 " + name, row["query"])
    collision = []
    for name, rows in extra.items():
        for r in rows:
            key = normalized(r["query"])
            if key in reserved:
                collision.append((name, r["sample_id"], r["query"], reserved[key]))
            reserved[key] = (name, r["query"])
    assert not collision, json.dumps(collision, ensure_ascii=False, indent=2)
    extra_space = new_space(extra["train"], {r["query"] for r in base["with_space"] + base["train"]})
    train = base["train"] + extra["train"]
    spaced = base["with_space"] + extra_space
    # 기존 변이 1379개를 보존하고 새 후보 240개의 25%만 추가한다.
    final = base["train_final"] + extra["train"] + random.Random(42).sample(extra_space, len(extra_space) // 4)
    random.Random(42).shuffle(final)
    data = {**base, "train": train, "with_space": spaced, "train_final": final, "dev": extra["dev"], "test": extra["test"]}
    for name, rows in data.items():
        validate_rows(rows, allow_spacing_variants=(name == 'train_final'))
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in data.items():
        if name in {"eval", "boundary", "diagnostic"}:
            shutil.copyfile(base_dir / f"{name}.jsonl", out / f"{name}.jsonl")
        else:
            write_jsonl(out / f"{name}.jsonl", rows)
    write_jsonl(out / "augmentation_train.jsonl", extra["train"])
    shutil.copyfile(HERE / "runtime_v23.py", out / "runtime_v23.py")
    manifest = {"version": VERSION, "seed": 42, "source_workbook": "[7]1팀_살려드림_응급안내키트_SUDA_싱글턴데이터셋.xlsx",
                "old_train_rows_preserved": len(base["train"]), "old_train_final_preserved": len(base["train_final"]),
                "new_train": len(extra["train"]), "new_space_selected": len(extra_space) // 4,
                "review": "작성자가 규칙을 대조하고 자동 검사함. 독립 사람 검수 및 실제 모델 학습은 아직 하지 않음.",
                "roles": {"dev": "매 epoch 모델 선택에만 사용, 학습 손실에 넣지 않음",
                          "test": "선정 완료 후 실행하는 추가 도전 평가; 일반 사용자 분포 전체 대표 아님",
                          "eval": "v2.2 회귀 평가, 이전 오류 분석에 사용된 문장", "diagnostic": "v2.2 진단, 이전 보강 방향 결정에 사용"},
                "files": {}}
    for name in [*(f"{x}.jsonl" for x in data), "augmentation_train.jsonl", "runtime_v23.py"]:
        path = out / name
        manifest["files"][name] = {"sha256": sha256(path), "rows": len(read_jsonl(path)) if path.suffix == ".jsonl" else None}
    write_json(out / "manifest.json", manifest)
    _, summary = validate_package(out)

    print(json.dumps({"folder": str(out), "summary": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the v2.3 JSONL package from the approved source files")
    parser.add_argument("--base-dir", required=True, type=Path, help="v2.2 JSONL directory")
    parser.add_argument("--augmentation", required=True, type=Path, help="v2.3 augmentation TSV")
    parser.add_argument("--out-dir", required=True, type=Path, help="new directory for the generated package")
    cli = parser.parse_args()
    build(cli.base_dir, cli.augmentation, cli.out_dir)
