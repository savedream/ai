"""제공받은 ZIP을 추출/실행하지 않고 JSON만 읽어 독립 재채점한다."""
import argparse
import csv
import hashlib
import json
import math
import sys
import zipfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'training'))
from runtime_v23 import compare_predictions, parse_call, read_jsonl, summarize_predictions


def analyze(archive: Path, data_dir: Path, out_dir: Path):
    rows_out, summaries, paired = [], {}, {}
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None, 'ZIP CRC 오류'
        load = lambda n: json.loads(z.read(n))
        loadl = lambda n: [json.loads(s) for s in z.read(n).decode('utf-8').splitlines() if s.strip()]
        manifest = load('dataset_manifest.json')
        for name, spec in manifest['files'].items():
            assert hashlib.sha256((data_dir/name).read_bytes()).hexdigest() == spec['sha256'], name
        for key in ['eval', 'boundary', 'diagnostic', 'dev']:
            gold = read_jsonl(data_dir/f'{key}.jsonl')
            old = loadl(f'baseline_v22/{key}_predictions.jsonl')
            new = loadl(f'merged_{key}_predictions.jsonl')
            summaries[key] = {}
            for ver, records, filename in [('v22', old, f'baseline_v22/{key}_summary.json'),
                                          ('v23', new, f'merged_{key}_summary.json')]:
                assert [(r['query'],r['gold']) for r in records] == [(r['query'],r['output']) for r in gold]
                recomputed, checked = summarize_predictions(gold, [r['pred'] for r in records])
                saved = load(filename)
                assert all(recomputed[k] == saved[k] for k in recomputed), filename
                assert all(a['correct'] == b['correct'] for a,b in zip(checked,records)), filename
                mistakes = Counter()
                situation = [0,0]
                for r in records:
                    gf,ga = parse_call(r['gold'])
                    pf,pa = parse_call(r['pred'])
                    if gf=='maum_0':
                        situation[0] += int(gf==pf and ga['situation']==pa.get('situation'))
                        situation[1] += 1
                    if not r['correct']:
                        if gf!=pf:
                            mistakes['wrong_function'] += 1
                        elif gf=='maum_0' and ga['situation']!=pa['situation']:
                            mistakes['wrong_situation'] += 1
                        elif gf in ['maum_0','maum_1','maum_2']:
                            mistakes['observation_or_answer'] += 1
                        else:
                            mistakes['other_parameter'] += 1
                summaries[key][ver] = {**recomputed, 'situation_correct':situation, 'error_classes':dict(mistakes)}
            comparison = compare_predictions(old,new)
            assert comparison == load('comparison_v22_v23.json')[key]
            b,c = comparison['fixed'],comparison['regressed']
            n = b+c
            p = min(1,2*sum(math.comb(n,i) for i in range(min(b,c)+1))/2**n) if n else 1
            paired[key] = {**comparison,'mcnemar_exact_unadjusted_p':p}
            for a,b in zip(old,new):
                status = ('still_correct' if a['correct'] and b['correct'] else
                          'fixed' if b['correct'] else 'regressed' if a['correct'] else 'still_wrong')
                rows_out.append({'set':key,'status':status,'query':b['query'],'gold':b['gold'],
                                 'v22':a['pred'],'v23':b['pred'],'sub_function':b.get('sub_function',''),
                                 'category':b.get('category','')})
        before = loadl('selected_dev_before_merge_predictions.jsonl')
        epoch3 = loadl('dev_epoch_3_predictions.jsonl')
        after = loadl('merged_dev_predictions.jsonl')
        merge_equal = [(r['query'],r['pred']) for r in before] == [(r['query'],r['pred']) for r in after]
        assert merge_equal
        assert [r['pred'] for r in epoch3] == [r['pred'] for r in after]
        logs = load('trainer_log_history.json')
        assert all(math.isfinite(v) for r in logs for v in r.values() if isinstance(v,(int,float)))
        config = load('run_config.json')
        assert logs[-1]['step'] == math.ceil(manifest['files']['train_final.jsonl']['rows']/config['batch_size'])*config['epochs']
        available = z.namelist()
        result = {'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
                  'run_config':config,'training_duration':load('training_duration.json'),
                  'dev_selection':load('dev_selection.json'), 'summaries':summaries,'comparisons':paired,
                  'checks':{'zip_crc':'pass','dataset_hashes':'all match','query_gold_alignment':'all match',
                            'summary_recomputation':'all match','paired_comparison':'all match',
                            'merge_dev_predictions_identical':merge_equal,'finite_logs':True},
                  'test_results_present':any('test_summary.json' in n for n in available),
                  'int8_results_present':any('int8' in n for n in available),
                  'unadjusted_p_note':'탐색적 수치이며 다중 비교 미보정. dev는 모델 선택에 사용했으므로 독립 성능 검증으로 해석하지 않음.'}
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir/'재채점_검증결과.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for filename, selected in [('전체_문장별_비교.csv',rows_out),
                               ('새로_발생한_오류.csv',[r for r in rows_out if r['status']=='regressed']),
                               ('3차_잔여_오류.csv',[r for r in rows_out if r['status'] in ['regressed','still_wrong']])]:
        with (out_dir/filename).open('w',encoding='utf-8-sig',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows_out[0]))
            writer.writeheader()
            writer.writerows(selected)
    print(json.dumps({'verified':result['checks'],'rows_compared':len(rows_out),
                      'regressions':sum(r['status']=='regressed' for r in rows_out),
                      'test_results_present':result['test_results_present'],
                      'int8_results_present':result['int8_results_present']},ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--data-dir', required=True, type=Path)
    parser.add_argument('--out-dir', required=True, type=Path, help='new folder for detailed reports; keep it private')
    args = parser.parse_args()
    analyze(args.archive, args.data_dir, args.out_dir)
