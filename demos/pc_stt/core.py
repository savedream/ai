"""Local audio -> SenseVoice -> the existing merged LLM. No engine or TTS."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from functools import lru_cache
import importlib.metadata
import json
from pathlib import Path
import re
import time
import types
import unicodedata
import uuid

BASE=Path(__file__).resolve().parent


def save_error(error, context=None):
    folder=BASE/'results';folder.mkdir(exist_ok=True)
    record={'created_at':datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=9))).isoformat(),
            'status':'error','error_type':type(error).__name__,'message':str(error),
            'context':context or {}}
    path=folder/'errors.jsonl'
    with path.open('a',encoding='utf-8') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
    return path


def normalize_text(text: str, mode='basic') -> str:
    if mode=='none':
        return text.strip()
    text=unicodedata.normalize('NFKC',text).strip()
    if mode!='basic':
        raise ValueError(f'Unknown normalization: {mode}')
    # SenseVoice language/emotion markers are metadata, not user words.
    text=re.sub(r'<\|[^<>]*\|>',' ',text)
    text=re.sub(r'[!?。？！…"“”‘’「」]',' ',text)
    # Keep decimal points, thousands separators and time notation between digits.
    text=re.sub(r'(?<!\d)[.,，:;]|[.,，:;](?!\d)',' ',text)
    return ' '.join(text.split())


def character_error_rate(reference, transcript):
    a=''.join(normalize_text(reference).split())
    b=''.join(normalize_text(transcript).split())
    if not a:return None
    previous=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        current=[i]
        for j,y in enumerate(b,1):
            current.append(min(current[-1]+1,previous[j]+1,previous[j-1]+(x!=y)))
        previous=current
    return previous[-1]/len(a)


@lru_cache(maxsize=4)
def load_parser(schema_path):
    path=Path(schema_path)
    namespace=types.ModuleType('salryeodream_function_schema')
    exec(compile(path.read_text(encoding='utf-8'),str(path),'exec'),namespace.__dict__)
    return namespace.parse_call


def judge(prediction, expected, parser):
    result={'expected_output':expected or None,'exact_match':None,'function_match':None,
            'format_valid':False,'function':None,'arguments':None,'format_error':None}
    if expected:
        gold_function,_=parser(expected)  # Reject a bad manually entered answer.
        result['exact_match']=prediction==expected
        match=re.match(r'^<(maum_[0-5])>',prediction)
        result['function_match']=bool(match and match[1]==gold_function)
    try:
        result['function'],result['arguments']=parser(prediction)
        result['format_valid']=True
    except ValueError as error:
        result['format_error']=str(error)
    return result


class Engine:
    def __init__(self, config_path=None, status=None):
        self.config_path=Path(config_path or BASE/'config.json').resolve()
        self.config=json.loads(self.config_path.read_text(encoding='utf-8'))
        for key in ['model_dir','prompt_spec','function_schema','speech_model','speech_tokens']:
            path=Path(self.config[key])
            if not path.is_absolute():path=self.config_path.parent/path
            self.config[key]=str(path.resolve())
        self.status=status or (lambda text:print(text,flush=True))
        self.parser=load_parser(self.config['function_schema'])
        self.spec=json.loads(Path(self.config['prompt_spec']).read_text(encoding='utf-8'))
        self.asr=None
        self.model=None
        self.tokenizer=None
        self.baselines={}

    def ensure_stt(self):
        if self.asr is not None:return
        for key in ['speech_model','speech_tokens']:
            if not Path(self.config[key]).is_file():
                raise FileNotFoundError('STT 모델이 없습니다. setup.ps1을 먼저 실행해 주세요: '+self.config[key])
        self.status('SenseVoice STT를 불러오는 중입니다. 처음 한 번만 필요합니다.')
        import sherpa_onnx
        self.asr=sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=self.config['speech_model'],tokens=self.config['speech_tokens'],
            language=self.config['language'],use_itn=self.config['use_itn'],
            num_threads=self.config['stt_threads'],provider='cpu',debug=False)

    def ensure_model(self):
        if self.model is not None:return
        path=Path(self.config['model_dir'])
        if not (path/'model.safetensors').is_file():
            raise FileNotFoundError('병합 모델 경로를 config.json에서 확인해 주세요: '+str(path))
        self.status('기존 v2.3 모델을 불러오는 중입니다. 첫 실행은 수 분 걸릴 수 있습니다.')
        import torch
        from transformers import AutoTokenizer,AutoModelForCausalLM
        torch.set_num_threads(self.config['llm_threads'])
        tokenizer=AutoTokenizer.from_pretrained(str(path),local_files_only=True)
        model,info=AutoModelForCausalLM.from_pretrained(
            str(path),local_files_only=True,low_cpu_mem_usage=True,
            dtype=getattr(torch,self.config['llm_dtype']),output_loading_info=True)
        errors={k:str(v) for k,v in info.items() if v}
        if errors:raise RuntimeError('모델 가중치 로드 진단: '+json.dumps(errors,ensure_ascii=False))
        for token,token_id in self.spec['tokens'].items():
            if tokenizer.convert_tokens_to_ids(token)!=token_id:
                raise ValueError(f'토큰 ID 불일치: {token}')
        self.tokenizer=tokenizer
        self.model=model.eval()
        self.status('v2.3 모델 준비 완료. 이 창을 켜 둔 동안에는 다시 불러오지 않습니다.')

    def predict(self, text):
        if not text.strip():raise ValueError('모델에 전달할 문장이 비어 있습니다.')
        self.ensure_model()
        import torch
        tok=self.tokenizer
        prompt=tok.bos_token+self.spec['prompt']+text+' Response:'
        actual=tok.apply_chat_template([{'role':'user','content':text}],tokenize=False)
        if actual!=prompt:raise ValueError('학습 프롬프트와 chat template이 다릅니다.')
        enc=tok(prompt,return_tensors='pt',add_special_tokens=False)
        n=enc['input_ids'].shape[1]
        if n>self.config['max_input_tokens']:
            raise ValueError(f'입력이 {n}토큰입니다. 한 문장씩 짧게 시험해 주세요.')
        self.status('모델이 함수 출력을 생성하는 중입니다. CPU에서는 수십 초 걸릴 수 있습니다.')
        start=time.perf_counter()
        with torch.inference_mode():
            generated=self.model.generate(**enc,max_new_tokens=self.spec['max_new_tokens'],
                do_sample=False,use_cache=True,
                eos_token_id=list(dict.fromkeys([self.spec['eos_token_id'],tok.eos_token_id])),
                pad_token_id=tok.pad_token_id)
        ids=generated[0,n:].tolist()
        decoded=tok.decode([i for i in ids if i!=tok.pad_token_id],skip_special_tokens=False,
                           clean_up_tokenization_spaces=False)
        # Keep missing EOS visible; never invent the closing token.
        output=decoded.split('<maum_end>',1)[0]+'<maum_end>' if '<maum_end>' in decoded else decoded
        return {'input_text':text,'output':output,'raw_decoded':decoded,
                'seconds':round(time.perf_counter()-start,3),'input_tokens':n,
                'generated_tokens':len(ids),'cache_hit':False}

    def transcribe(self, wave_path):
        import numpy as np
        import soundfile as sf
        path=Path(wave_path).expanduser().resolve()
        audio,rate=sf.read(path,dtype='float32',always_2d=True)
        if not len(audio):raise ValueError('빈 음성 파일입니다.')
        if len(audio)/rate>self.config['max_audio_seconds']:
            raise ValueError('60초 이하의 짧은 음성 파일로 시험해 주세요.')
        mono=np.mean(audio,axis=1,dtype='float32')
        if not np.isfinite(mono).all():raise ValueError('음성 파일에 유효하지 않은 수치가 있습니다.')
        if float(np.max(np.abs(mono)))<0.00001:
            raise ValueError('녹음에 소리가 거의 없습니다. 마이크와 입력 장치를 확인해 주세요.')
        self.ensure_stt()
        self.status('STT가 음성을 받아 적는 중입니다.')
        start=time.perf_counter()
        stream=self.asr.create_stream()
        stream.accept_waveform(rate,mono)
        self.asr.decode_stream(stream)
        raw=stream.result.text.strip()
        if not raw:raise ValueError('STT 결과가 비어 있습니다. 발음·녹음 크기·마이크를 확인해 주세요.')
        return {'audio_file':str(path),'sample_rate':rate,'audio_seconds':round(len(mono)/rate,3),
                'text':raw,'seconds':round(time.perf_counter()-start,3)}

    def record(self, seconds=None, device=None):
        import sounddevice as sd
        import soundfile as sf
        seconds=float(seconds or self.config['record_seconds'])
        if not 1<=seconds<=30:raise ValueError('녹음 길이는 1~30초로 지정해 주세요.')
        info=sd.query_devices(device,kind='input')
        rate=int(info['default_samplerate'])
        sd.check_input_settings(device=device,channels=1,samplerate=rate,dtype='float32')
        self.status(f'지금 말씀해 주세요. {seconds:g}초 녹음 중 — {info["name"]}')
        audio=sd.rec(round(seconds*rate),samplerate=rate,channels=1,dtype='float32',device=device)
        sd.wait()
        folder=BASE/'recordings';folder.mkdir(exist_ok=True)
        stamp=datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=9))).strftime('%Y%m%d_%H%M%S')
        path=folder/f'mic_{stamp}_{uuid.uuid4().hex[:6]}.wav'
        sf.write(path,audio,rate,subtype='PCM_16')
        self.status('녹음 완료. 저장한 음성을 처리합니다.')
        return path

    def run(self, *, wave_path=None, text=None, reference='', expected='', compare_baseline=True, case_id=None, audio_source='user_file'):
        if expected:self.parser(expected)
        start=time.perf_counter()
        if wave_path is None and text is None:raise ValueError('음성 파일 또는 텍스트가 필요합니다.')
        stt=self.transcribe(wave_path) if wave_path is not None else None
        raw=stt['text'] if stt else text
        cleaned=normalize_text(raw,self.config['normalization'])
        prediction=self.predict(cleaned)
        baseline=None
        reference=reference.strip()
        ref_clean=normalize_text(reference,self.config['normalization'])
        if reference and compare_baseline:
            if ref_clean==cleaned:
                baseline={**prediction,'same_input_as_transcript':True,'additional_inference_seconds':0}
            elif ref_clean in self.baselines:
                baseline={**self.baselines[ref_clean],'cache_hit':True,'additional_inference_seconds':0}
            else:
                self.status('원문을 직접 넣었을 때의 결과와 비교하는 중입니다.')
                baseline=self.predict(ref_clean)
                baseline['additional_inference_seconds']=baseline['seconds']
                self.baselines[ref_clean]=baseline
            baseline['judgment']=judge(baseline['output'],expected,self.parser)
        result={'created_at':datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=9))).isoformat(),
                'case_id':case_id,'mode':'audio' if stt else 'text','audio_source':audio_source if stt else None,
                'reference_text':reference or None,'stt':stt,'normalized_text':cleaned,
                'normalization':self.config['normalization'],'stt_use_itn':self.config['use_itn'],
                'model_prediction':prediction,'judgment':judge(prediction['output'],expected,self.parser),
                'baseline':baseline,
                'cer_ignoring_spacing_after_basic_normalization':character_error_rate(reference,raw) if reference else None,
                'elapsed_seconds_including_initial_load':round(time.perf_counter()-start,3),
                'configuration':{'model_dir':self.config['model_dir'],'llm_dtype':self.config['llm_dtype'],
                    'llm_threads':self.config['llm_threads'],'stt_model':self.config['speech_model'],
                    'stt_threads':self.config['stt_threads'],'language':self.config['language'],
                    'max_new_tokens':self.spec['max_new_tokens'],'do_sample':False},
                'timing_note':'Stage times exclude model initialization. Elapsed includes initialization and optional reference inference, but excludes microphone recording. Not kit latency.'}
        directory=BASE/'results';directory.mkdir(exist_ok=True)
        stamp=datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=9))).strftime('%Y%m%d_%H%M%S')
        path=directory/f'result_{stamp}_{uuid.uuid4().hex[:6]}.json'
        result['result_file']=str(path)
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        with (directory/'session.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(result,ensure_ascii=False)+'\n')
        return result


def input_devices():
    import sounddevice as sd
    return [{'id':i,'name':' '.join(d['name'].split()),'sample_rate':d['default_samplerate']}
            for i,d in enumerate(sd.query_devices()) if d['max_input_channels']>0]


def check_environment():
    cfg=json.loads((BASE/'config.json').read_text('utf-8'))
    packages={name:importlib.metadata.version(name) for name in
              ['torch','transformers','numpy','sherpa-onnx','sounddevice','soundfile']}
    required={k:(BASE/v).resolve().is_file() for k,v in cfg.items() if k in
              ['prompt_spec','function_schema','speech_model','speech_tokens']}
    required['model_weights']=((BASE/cfg['model_dir'])/'model.safetensors').resolve().is_file()
    return {'packages':packages,'required_files':required,'microphones':input_devices()}
