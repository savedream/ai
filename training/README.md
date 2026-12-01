# v2.3 학습 재현

## 원본 데이터 확인

팀에서 승인한 v2.3 원본 패키지에는 `manifest.json`, `runtime_v23.py`, 학습·평가 JSONL이 함께 있어야 합니다. Git에 있는 [원본 매니페스트 사본](../data/v2.3-manifest.json)에 행 수와 SHA-256이 있습니다.

```sh
python training/validate_dataset.py --data-dir private_data/v2.3
```

팀이 보관한 v2.2 JSONL과 v2.3 보강 TSV가 있다면 같은 JSONL 패키지를 다시 만들 수 있습니다. TSV는 `split`, `category`, `label`, `query` 열을 사용합니다. 대상 폴더는 새 경로로 지정해야 합니다. 이 명령은 원본 엑셀을 수정하거나 생성하지 않습니다.

```sh
python training/build_dataset.py --base-dir private_data/v2.2 --augmentation private_data/augmentation.tsv --out-dir artifacts/v2.3
python training/validate_dataset.py --data-dir artifacts/v2.3
```

## Colab

1. GPU 런타임에서 [train_v23_colab.ipynb](train_v23_colab.ipynb)를 엽니다. 저장소 복사본 전체를 Colab 작업 공간에 준비합니다(기본: `/content/savedream-ai`). Private 저장소는 인증 정보를 노트북에 붙여넣지 말고 로컬에서 승인된 복사본을 전송하세요.
2. 원본 데이터 패키지를 Drive `MyDrive/savedream-ai-data/v2.3/`에 둡니다. 다른 위치를 쓰면 2번 셀에서 `REPO_ROOT`, `DRIVE_ROOT` 또는 `CFG` 경로를 바꾸세요. 베이스 모델 접근을 승인받은 Read 토큰은 Colab 비밀값 `HF_TOKEN`으로 등록합니다.
3. 1~10번을 실행합니다. 2차 병합 모델이 있으면 2번 셀의 `baseline_dir`를 지정해 같은 평가 문장으로 비교합니다. 원하는 출력 경로는 비어 있어야 합니다.
4. 3개 epoch 중 개발셋의 **정확 일치율 우선, 함수 정확도 차순위**로 선택합니다. 외부 평가·경계·진단은 모델 선택에 쓰지 않습니다. 추가 평가 120행은 모델을 고른 뒤 11번 셀에서 별도로 실행할 수 있습니다. 12번의 선택적 bitsandbytes INT8 평가는 키트 W8A16 평가가 아닙니다.
5. 결과의 `merged/` 전체와 `prompt_spec.json`, `dataset_manifest.json`, `run_config.json`을 승인된 경로에 따로 보관합니다.

기존 실험은 Colab T4, LoRA r=16 / alpha=32 / dropout=0.05, 학습률 2e-4, 배치 16, seed 42로 수행했습니다. 이 저장소에서 모델이나 Colab 실행 결과가 자동으로 내려받아지지는 않습니다.
