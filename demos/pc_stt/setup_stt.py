"""Download only the official int8 speech model; never touch the trained LLM."""
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import urllib.request

BASE=Path(__file__).resolve().parent
URL=('https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/'
     'sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2')
WANTED={'model.int8.onnx','tokens.txt','LICENSE','README.md','test_wavs/ko.wav'}


def main():
    dest=BASE/'models/sensevoice'
    archive=BASE/'models/sensevoice-int8.tar.bz2'
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'download_manifest.json').is_file():
        old=json.loads((dest/'download_manifest.json').read_text('utf-8'))
        if all((dest/x['file']).is_file() and (dest/x['file']).stat().st_size==x['bytes'] for x in old['files']):
            print('Speech model is already prepared.',flush=True)
            return
    if not archive.is_file():
        if shutil.disk_usage(BASE).free < 1024**3:
            raise RuntimeError('At least 1 GB free disk space is needed for setup.')
        partial=archive.with_suffix(archive.suffix+'.part')
        req=urllib.request.Request(URL,headers={'User-Agent':'Salryeodream-PC-Test/1.0'})
        with urllib.request.urlopen(req,timeout=90) as source,partial.open('wb') as out:
            total=int(source.headers.get('Content-Length') or 0)
            received=0
            next_message=0
            while chunk:=source.read(1024*1024):
                out.write(chunk);received+=len(chunk)
                if received>=next_message:
                    print(f'Downloading STT: {received/1024**2:.0f} MB'+(f' / {total/1024**2:.0f} MB' if total else ''),flush=True)
                    next_message=received+25*1024**2
        if total and received!=total:
            raise RuntimeError(f'Incomplete download: {received}/{total}')
        partial.replace(archive)
    found=set()
    with tarfile.open(archive,'r:bz2') as tar:
        for member in tar:
            relative=member.name.partition('/')[2]
            if not member.isfile() or relative not in WANTED:
                continue
            target=dest/relative
            assert target.resolve().is_relative_to(dest.resolve())
            target.parent.mkdir(parents=True,exist_ok=True)
            content=tar.extractfile(member)
            with content,target.open('wb') as out:
                shutil.copyfileobj(content,out)
            found.add(relative)
            print('Extracted',relative,flush=True)
    assert found==WANTED,(found,WANTED)
    files=[]
    for name in sorted(found):
        p=dest/name
        digest=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
        files.append({'file':name,'bytes':p.stat().st_size,'sha256':digest})
    (dest/'download_manifest.json').write_text(json.dumps({'source_url':URL,'files':files},ensure_ascii=False,indent=2),encoding='utf-8')
    print('STT model prepared:',dest,flush=True)


if __name__=='__main__':main()
