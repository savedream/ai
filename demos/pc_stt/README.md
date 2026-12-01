# PC 음성 입력 점검

SenseVoice STT 결과로 추론한 함수 호출을, 같은 말을 텍스트로 직접 입력한 결과와 비교합니다. STT 결과, 추론 시간, 함수 종류·전체 문자열 일치 여부를 따로 볼 수 있습니다. 키트 NPU·절차 엔진·TTS를 실행하는 프로그램은 아닙니다.

## 설치

Python 3.11 이상을 사용하세요. GUI에는 Tkinter, 마이크 시험에는 사용 가능한 입력 장치가 필요합니다. 아래 명령은 이 폴더에서 실행합니다(Windows PowerShell 예시).

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt 'torch>=2.9,<3' 'transformers==5.17.0'
& $py setup_stt.py
```

- `setup_stt.py`는 sherpa-onnx 공식 릴리스의 SenseVoice 모델 파일을 `models/sensevoice/`에 받습니다. 마이크 없이 텍스트만 실행할 때는 STT 파일이 필요 없습니다.
- 승인받은 v2.3 병합 모델 폴더 전체를 `models/llm/merged/`에 두세요. 경로가 다르면 `config.json`의 `model_dir`를 조정합니다. 다른 학습 실행을 점검할 때는 그 실행의 `prompt_spec.json`을 함께 사용해야 합니다.

## 실행

```powershell
& $py app.py --check
& $py app.py --text '박자 소리 좀 켜 줄래요' --case F4_01
& $py app.py --record 6 --case F4_01
& $py app.py
```

`test_cases.json`은 원본 평가셋이 아닌 직접 작성한 규격 확인용 예제입니다. `--record` 또는 GUI의 녹음 버튼을 눌렀을 때만 녹음합니다. 파일과 상세 결과는 각각 `recordings/`, `results/`에 기록하며 Git에서 제외합니다.
