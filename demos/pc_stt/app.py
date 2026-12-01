"""Desktop test screen and command-line entry point. Microphone is opt-in."""
import argparse
import json
from pathlib import Path
import queue
import sys
import threading
import traceback

from core import BASE, Engine, check_environment, input_devices, save_error


def load_cases():
    return json.loads((BASE/'test_cases.json').read_text(encoding='utf-8'))['cases']


def show_result(result):
    j=result['judgment']
    if not j['format_valid']: verdict='형식 오류'
    elif j['exact_match'] is True: verdict='정답 전체 일치'
    elif j['exact_match'] is False: verdict='정답과 불일치'
    else: verdict='정답 미지정 — 형식만 확인'
    lines=[f'판정: {verdict}',f'원문: {result["reference_text"] or "(미지정)"}']
    if result['stt']:
        lines.extend([f'STT: {result["stt"]["text"]}',f'STT 시간: {result["stt"]["seconds"]}초'])
    lines.extend([f'모델 입력: {result["normalized_text"]}',
                  f'기대 출력: {j["expected_output"] or "(미지정)"}',
                  f'실제 출력: {result["model_prediction"]["output"]}',
                  f'모델 생성: {result["model_prediction"]["seconds"]}초'])
    if j['format_error']:lines.append('형식 오류: '+j['format_error'])
    if result['baseline']:
        b=result['baseline']
        lines.append('원문 직접 입력 출력: '+b['output'])
        if b.get('same_input_as_transcript'):lines.append('※ 정리된 원문과 STT 문장이 같아서 같은 추론 결과로 비교했습니다.')
        elif b.get('cache_hit'):lines.append('※ 원문 비교는 이 세션에서 이미 확인한 결과를 재사용했습니다.')
    cer=result['cer_ignoring_spacing_after_basic_normalization']
    if cer is not None:lines.append(f'문자 오류율(기본 표기 정리·공백 제외): {cer*100:.1f}%')
    lines.extend(['','결과 파일: '+result['result_file']])
    return '\n'.join(lines)


class TestWindow:
    def __init__(self,root):
        import tkinter as tk
        from tkinter import ttk
        from tkinter.scrolledtext import ScrolledText
        self.tk=tk;self.ttk=ttk;self.root=root
        self.events=queue.Queue();self.busy=False;self.setting_case=False
        self.engine=Engine(status=lambda s:self.events.put(('status',s)))
        self.cases=load_cases();self.case_map={}
        root.title('살려드림 — PC STT → 모델 출력 테스트')
        root.geometry('1120x820');root.minsize(900,650)
        style=ttk.Style();style.configure('.',font=('맑은 고딕',10))
        style.configure('Title.TLabel',font=('맑은 고딕',17,'bold'))
        frame=ttk.Frame(root,padding=18);frame.pack(fill='both',expand=True)
        ttk.Label(frame,text='STT → 우리 v2.3 모델 → 함수 출력 확인',style='Title.TLabel').pack(anchor='w')
        ttk.Label(frame,text='키트·절차 엔진·TTS를 연결하지 않는 로컬 시험입니다. 녹음 버튼을 누를 때만 마이크를 사용합니다.').pack(anchor='w',pady=(5,14))

        ttk.Label(frame,text='시험 문장 선택').pack(anchor='w')
        choices=['자유 발화 — 정답 미지정']
        for c in self.cases:
            label=f'{c["id"]} | {c["function_name"]} | {c["reference"]}'
            choices.append(label);self.case_map[label]=c
        self.case_var=tk.StringVar(value=choices[0])
        self.case_combo=ttk.Combobox(frame,textvariable=self.case_var,values=choices,state='readonly')
        self.case_combo.pack(fill='x',pady=(3,8));self.case_combo.bind('<<ComboboxSelected>>',self.select_case)
        ttk.Label(frame,text='원문 / 말할 문장 (선택한 문장을 그대로 읽거나, 자유 발화로 비워 둘 수 있습니다)').pack(anchor='w')
        self.reference=tk.StringVar()
        self.reference_entry=ttk.Entry(frame,textvariable=self.reference,font=('맑은 고딕',12))
        self.reference_entry.pack(fill='x',pady=(3,8))
        ttk.Label(frame,text='기대 함수 출력 (비어 있으면 의미상 정답 여부를 자동 판정하지 않습니다)').pack(anchor='w')
        self.expected=tk.StringVar()
        self.expected_entry=ttk.Entry(frame,textvariable=self.expected,font=('D2Coding',10))
        self.expected_entry.pack(fill='x',pady=(3,9))
        self.reference.trace_add('write',self.on_reference_edit)

        options=ttk.Frame(frame);options.pack(fill='x',pady=(0,9))
        self.compare=tk.BooleanVar(value=True)
        self.compare_box=ttk.Checkbutton(options,text='원문 직접 입력 결과도 비교',variable=self.compare)
        self.compare_box.pack(side='left')
        ttk.Label(options,text='  녹음 길이(초)').pack(side='left',padx=(12,4))
        self.seconds=tk.StringVar(value='6')
        self.seconds_box=ttk.Spinbox(options,from_=1,to=30,width=5,textvariable=self.seconds)
        self.seconds_box.pack(side='left')
        devices=ttk.Frame(frame);devices.pack(fill='x',pady=(0,9))
        ttk.Label(devices,text='마이크').pack(side='left',padx=(0,8))
        self.device=tk.StringVar(value='기본 마이크')
        self.device_ids={'기본 마이크':None}
        self.device_combo=ttk.Combobox(devices,textvariable=self.device,values=['기본 마이크'],state='readonly')
        self.device_combo.pack(side='left',fill='x',expand=True)
        self.refresh_button=ttk.Button(devices,text='마이크 목록 새로고침',command=self.refresh_devices)
        self.refresh_button.pack(side='left',padx=(8,0))

        buttons=ttk.Frame(frame);buttons.pack(fill='x',pady=(0,12))
        self.mic_button=ttk.Button(buttons,text='● 마이크 녹음 테스트',command=self.record_test)
        self.mic_button.pack(side='left',padx=(0,8))
        self.file_button=ttk.Button(buttons,text='음성 파일 테스트',command=self.file_test)
        self.file_button.pack(side='left',padx=(0,8))
        self.text_button=ttk.Button(buttons,text='원문 텍스트만 테스트',command=self.text_test)
        self.text_button.pack(side='left')
        self.status=tk.StringVar(value='준비됐습니다. 시험 문장을 고른 뒤 녹음 또는 파일 테스트를 시작하세요.')
        ttk.Label(frame,textvariable=self.status,foreground='#9c391e',wraplength=1050).pack(anchor='w',pady=(0,8))
        ttk.Label(frame,text='녹음: recordings/  ·  결과: results/  ·  예시 또는 자유 발화를 점검합니다.').pack(side='bottom',anchor='w',pady=(8,0))
        self.output=ScrolledText(frame,height=10,font=('D2Coding',11),wrap='word')
        self.output.pack(fill='both',expand=True)
        self.output.insert('end','첫 모델 로드는 수 분, CPU 함수 생성은 문장당 수십 초 걸릴 수 있습니다.\n'
                           '정답을 지정하지 않은 자유 발화는 함수 형식만 검사합니다.\n')
        self.controls=[self.case_combo,self.reference_entry,self.expected_entry,self.compare_box,self.seconds_box,
                       self.device_combo,self.refresh_button,self.mic_button,self.file_button,self.text_button]
        default=next((label for label,c in self.case_map.items() if c['id']=='F4_01'),None)
        if default:
            self.case_var.set(default)
            self.select_case()
        root.after(100,self.poll)

    def on_reference_edit(self,*_):
        if not self.setting_case:self.expected.set('')

    def select_case(self,*_):
        c=self.case_map.get(self.case_var.get())
        self.setting_case=True
        self.reference.set(c['reference'] if c else '')
        self.expected.set(c['expected_output'] if c else '')
        self.setting_case=False

    def refresh_devices(self):
        from tkinter import messagebox
        try:
            values=['기본 마이크'];self.device_ids={'기본 마이크':None}
            for d in input_devices():
                label=f'{d["id"]}: {d["name"]}'
                values.append(label);self.device_ids[label]=d['id']
            self.device_combo.configure(values=values)
            self.device.set('기본 마이크')
            self.status.set(f'입력 장치 {len(values)-1}개를 확인했습니다. 아직 녹음하지 않았습니다.')
        except Exception as error:messagebox.showerror('마이크 확인',str(error))

    def options(self):
        c=self.case_map.get(self.case_var.get())
        return {'reference':self.reference.get().strip(),'expected':self.expected.get().strip(),
                'compare_baseline':self.compare.get(),'case_id':c['id'] if c and self.reference.get()==c['reference'] else None}

    def start(self,task):
        if self.busy:return
        error_context=self.options()
        self.busy=True
        for control in self.controls:control.configure(state='disabled')
        self.status.set('테스트를 시작합니다…')
        self.output.insert('end','\n'+'─'*65+'\n');self.output.see('end')
        def worker():
            try:self.events.put(('result',task()))
            except Exception as error:
                traceback.print_exc()
                path=save_error(error,error_context)
                self.events.put(('error',str(error)+'\n실패 기록: '+str(path)))
        threading.Thread(target=worker,daemon=True).start()

    def finish(self):
        self.busy=False
        for c in self.controls:c.configure(state='normal')
        self.case_combo.configure(state='readonly');self.device_combo.configure(state='readonly')

    def record_test(self):
        from tkinter import messagebox
        try:
            seconds=float(self.seconds.get())
            if not 1<=seconds<=30:raise ValueError('녹음 길이는 1~30초로 지정해 주세요.')
            options=self.options();device=self.device_ids.get(self.device.get())
            if options['expected']:self.engine.parser(options['expected'])
        except Exception as error:messagebox.showerror('입력 확인',str(error));return
        def task():
            path=self.engine.record(seconds,device)
            return self.engine.run(wave_path=path,audio_source='user_microphone',**options)
        self.start(task)

    def file_test(self):
        from tkinter import filedialog
        path=filedialog.askopenfilename(title='시험할 음성 파일 선택',filetypes=[('음성 파일','*.wav *.flac *.ogg'),('모든 파일','*.*')])
        if path:
            options=self.options()
            self.start(lambda:self.engine.run(wave_path=path,**options))

    def text_test(self):
        from tkinter import messagebox
        options=self.options()
        if not options['reference']:messagebox.showinfo('원문 필요','직접 입력할 원문을 먼저 적어 주세요.');return
        text=options['reference'];options['compare_baseline']=False
        self.start(lambda:self.engine.run(text=text,**options))

    def poll(self):
        try:
            while True:
                kind,value=self.events.get_nowait()
                if kind=='status':self.status.set(value)
                elif kind=='result':
                    self.output.insert('end',show_result(value)+'\n');self.output.see('end')
                    self.status.set('테스트 완료. 결과를 저장했습니다. 다음 문장을 계속 시험할 수 있습니다.');self.finish()
                elif kind=='error':
                    self.output.insert('end','오류: '+value+'\n');self.output.see('end')
                    self.status.set('오류가 발생했습니다. 아래 메시지를 확인해 주세요.');self.finish()
        except queue.Empty:pass
        self.root.after(100,self.poll)


def main():
    parser=argparse.ArgumentParser(description='Local STT -> salryeodream model test')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--wav',type=Path)
    mode.add_argument('--text')
    mode.add_argument('--record',type=float,metavar='SECONDS')
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--devices',action='store_true')
    parser.add_argument('--case',help='Case ID from test_cases.json, e.g. F0_01')
    parser.add_argument('--reference')
    parser.add_argument('--expected-output')
    parser.add_argument('--device',type=int)
    parser.add_argument('--no-baseline',action='store_true')
    parser.add_argument('--audio-source',default='user_file')
    args=parser.parse_args()
    if args.check:
        result=check_environment();print(json.dumps(result,ensure_ascii=False,indent=2))
        if not all(result['required_files'].values()):raise SystemExit(1)
        return
    if args.devices:print(json.dumps(input_devices(),ensure_ascii=False,indent=2));return
    if args.wav or args.text is not None or args.record:
        reference='';expected=''
        if args.case:
            case=next((c for c in load_cases() if c['id']==args.case),None)
            if case is None:parser.error('Unknown case ID: '+args.case)
            reference=case['reference'];expected=case['expected_output']
        if args.reference is not None:
            if args.reference!=reference:expected=''
            reference=args.reference
        if args.expected_output is not None:expected=args.expected_output
        engine=Engine()
        wave=args.wav
        if args.record:wave=engine.record(args.record,args.device)
        result=engine.run(wave_path=wave,text=args.text,reference=reference,expected=expected,
                          compare_baseline=not args.no_baseline,case_id=args.case,
                          audio_source='user_microphone' if args.record else args.audio_source)
        print(show_result(result));print(json.dumps(result,ensure_ascii=False,indent=2))
        return
    import tkinter as tk
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError,OSError):pass
    root=tk.Tk();TestWindow(root);root.mainloop()


if __name__=='__main__':
    try:main()
    except Exception as error:
        save_error(error,{'source':'command_line_or_startup'})
        print('ERROR:',error,file=sys.stderr)
        raise
