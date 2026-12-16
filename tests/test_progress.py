import asyncio
import json

import httpx
import pytest

from app import main, progress


def test_progress_across_chunks_and_bridge(monkeypatch):
    now = [0]
    monkeypatch.setattr(progress, 'monotonic', lambda: now[0])
    p = progress.Progress()
    p.total = 200
    now[0] = 40
    p.begin('audio', 1, 2, 120)
    assert p.snapshot()['remaining'] is None
    p.feed('[0.0][S01]발화[6')
    p.feed('0.00][60.1][S02]다음 발화')
    now[0] += 6
    assert p.snapshot()['percent'] == 30
    assert p.snapshot()['remaining'] == 14
    assert p.snapshot()['elapsed'] == 46
    p.feed('[9000][20]')
    assert p.snapshot()['percent'] == 30
    p.finish()
    p.begin('audio', 2, 2, 60)
    assert p.snapshot()['percent'] == 60
    p.finish()
    assert p.snapshot()['percent'] == 90
    p.begin('bridge', 1, 1, 20)
    p.feed('[10.0]')
    assert p.snapshot()['percent'] == 95
    p.finish()
    assert p.snapshot()['percent'] == 99


def test_progress_stream(monkeypatch, tmp_path):
    tracker = progress.Progress()
    tracker.total = 10
    tracker.begin('audio', 1, 1, 10)
    monkeypatch.setitem(progress.active, 'test', tracker)
    path = tmp_path / 'test.wav'
    path.write_bytes(b'fake audio')
    parts = ['[0.00][S01]', '테스트', '[5.', '00]']
    def handler(request):
        assert b'name="stream"\r\n\r\ntrue' in request.content
        chunks = [json.dumps({'choices':[{'delta': {'content':s}}]}) for s in parts]
        return httpx.Response(200, headers={'content-type':'text/event-stream'},
                              text=''.join('data: '+s+'\n\n' for s in chunks+['[DONE]']))
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            raw, segments = await main.transcribe_chunk(client,path,{'id':'test'})
            assert raw == ''.join(parts)
            assert segments[0]['text'] == '테스트'
            assert (await main.note_progress('test'))['percent'] == 50
    asyncio.run(run())


def test_stream_interruption():
    response = httpx.Response(200, headers={'content-type':'text/event-stream'}, text='data: {}\n\n')
    with pytest.raises(RuntimeError):
        asyncio.run(progress.read_transcription(response, progress.Progress()))


def test_json_fallback():
    payload = {"text": "[0.00][S01]hello[2.00]"}
    assert asyncio.run(progress.read_transcription(httpx.Response(200, json=payload), None)) == payload


def test_correction_resume_and_eta(monkeypatch):
    from app.postprocess import make_correction_windows
    now = [0]
    monkeypatch.setattr(progress, 'monotonic', lambda: now[0])
    windows = make_correction_windows([{'id':i,'text':'말'} for i in range(6)], 2, 1)
    p = progress.CorrectionProgress(windows, 1)
    monkeypatch.setitem(progress.corrections, 'test', p)
    now[0] = 50
    assert p.snapshot()['remaining'] is None
    p.begin(windows[1])
    now[0] += 5
    for char in json.dumps({'segments':[{'id':2,'text':'말 } "['},{'id':2,'text':'중복'}]}):
        p.feed(char)
    live = asyncio.run(main.note_progress('test'))['correction_progress']
    assert (live['percent'], live['remaining'], live['elapsed']) == (50,15,55)
    p.finish(windows[1])
    assert p.snapshot()['percent'] == 66
    p.begin(windows[2])
    p.feed('{"segments":[{"id":4,"text":"말"}')
    assert p.snapshot()['percent'] == 83
    p.begin(windows[2], retry=True)
    assert p.snapshot()['percent'] == 66
    p.finish(windows[2])
    assert p.snapshot()['percent'] == 99
    assert p.snapshot()['phase'] == 'merge'


@pytest.mark.parametrize("interrupted", [False,True])
def test_correction_stream_and_retry(interrupted):
    from app.postprocess import correct_window, make_correction_windows
    windows = make_correction_windows([{'id':0,'text':'파이토치'}])
    tracker = progress.CorrectionProgress(windows, 0)
    result = json.dumps({'segments':[{'id':0,'text':'PyTorch'}]})
    def handler(request):
        if not json.loads(request.content).get('stream'):
            assert interrupted
            return httpx.Response(200,json={'choices':[{'message':{'content':result}}]})
        events = [json.dumps({'choices':[{'delta':{'content':part}}]}) for part in result]
        if not interrupted:
            events.append('[DONE]')
        return httpx.Response(200,headers={'content-type':'text/event-stream'},
                              text=''.join('data: '+event+'\n\n' for event in events))
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            actual = await correct_window(client,'http://test','test',windows[0],None,100,tracker=tracker)
            assert actual == {0:'PyTorch'}
            assert tracker.phase == ('retry' if interrupted else 'correct')
            if not interrupted:
                assert tracker.snapshot()['percent'] == 99
    asyncio.run(run())
