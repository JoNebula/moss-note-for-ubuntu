import asyncio
from contextlib import nullcontext
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
import pytest
from app import main, summary
from app.store import NoteStore


@pytest.mark.parametrize('action',['none','summary','correct_summary'])
def test_upload_automation(tmp_path, monkeypatch,action):
    from pathlib import Path
    monkeypatch.setitem(main.providers.EXTERNAL, "codex", Path(__file__))
    store=NoteStore(tmp_path/'test.sqlite')
    monkeypatch.setattr(main,'STORE',store)
    monkeypatch.setattr(main,'UPLOAD_DIR',tmp_path)
    monkeypatch.setattr(main,'QUEUE',asyncio.Queue())
    monkeypatch.setattr(main,'CORRECTION_QUEUE',asyncio.Queue())
    monkeypatch.setattr(main.local_gpu,'use',lambda *a: nullcontext())
    monkeypatch.setattr(main,'normalize_audio',lambda *a:None)
    monkeypatch.setattr(main,'probe_duration',lambda *a:10)
    monkeypatch.setattr(main,'transcribe_chunk',AsyncMock(return_value=('test',[dict(id=0,start=0,end=2,text='파이토치',speaker='S01')])))
    monkeypatch.setattr(main.providers,'cli_window',AsyncMock(return_value={0:'PyTorch'}))
    fake=AsyncMock(return_value=dict(overview='금요일 회의',topics='',actions='',questions='',decisions=''))
    monkeypatch.setattr(main.providers,'cli_json',fake)
    client=TestClient(main.app)
    data=dict(action=action,model='codex',mode='medium')
    if action!='none':
        assert client.post('/api/notes',data=data,files={'file':('test.wav',b'test')}).status_code==403
    res=client.post('/api/notes',data=data,files={'file':('test.wav',b'test')},headers={'x-moss-external':'codex'})
    assert res.status_code==202
    id=res.json()['id']
    asyncio.run(main.transcribe(id))
    n=store.get(id)
    assert n['status']=='done',n['error']
    if action=='none':
        assert main.CORRECTION_QUEUE.empty()
        assert client.post(f'/api/notes/{id}/summary?model=codex&mode=medium').status_code==403
        return
    assert main.CORRECTION_QUEUE.get_nowait()==id
    if action=='summary':
        asyncio.run(main.run_summary(id))
        assert '파이토치' in fake.await_args.args[2]
    else:
        asyncio.run(main.postprocess_transcript(id))
        assert 'PyTorch' in fake.await_args.args[2]
    n=store.get(id)
    assert n['summary_status']=='done', n['summary_error']
    assert '금요일' in n['summary_text']
    assert n['segments'][0]['text']=='파이토치'


def test_long_summary(monkeypatch):
    fake=AsyncMock(return_value='중간 요약')
    monkeypatch.setattr(summary,'generate',fake)
    steps=[]
    asyncio.run(summary.summarize([{'text':'발화'*4000}],None,'','','q4','',lambda a,b:steps.append((a,b))))
    assert fake.await_count==3 and steps[-1]==(3,3)
