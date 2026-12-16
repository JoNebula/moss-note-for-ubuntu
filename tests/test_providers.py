import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app import main, providers
from app.store import NoteStore


@pytest.mark.parametrize("model,mode", [("codex","medium"),("claude","sonnet"),("gemini","auto")])
def test_cli_consent_and_command(tmp_path, monkeypatch, model, mode):
    monkeypatch.setitem(providers.EXTERNAL, model, Path(__file__))
    store = NoteStore(tmp_path / "test.sqlite")
    monkeypatch.setattr(main, "STORE", store)
    monkeypatch.setattr(main, "CORRECTION_QUEUE", asyncio.Queue())
    store.create(dict(id="note",title="test",original_filename="test.wav",source_path="/unused",status="done"))
    store.update("note", segments=[dict(id=1,start=0,end=3,speaker="S01",text="파이토치")])
    client = TestClient(main.app)
    path = f"/api/notes/note/postprocess?model={model}&mode={mode}&batch=24&context=6"
    assert client.post(path).status_code == 403
    assert client.post(path, headers={"X-Moss-External":model}).status_code == 202
    result = json.dumps({"segments":[{"id":1,"text":"PyTorch"}]})
    async def fake(*args, **kwargs):
        assert "파이토치" not in str(args)
        if model=="codex":
            assert "gpt-6.2-sol" in args and 'model_reasoning_effort="medium"' in args
            (kwargs["cwd"]/"result.json").write_text(result)
        proc=AsyncMock()
        proc.returncode=0
        output=json.dumps({"response":result}) if model=="gemini" else result
        proc.communicate.return_value=(output.encode(),b"")
        return proc
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake)
    asyncio.run(main.postprocess_transcript("note"))
    note=store.get("note")
    assert note["correction_status"] == "done",note["correction_error"]
    assert note["correction_batch"] == 24 and note["correction_context"] == 6
    assert note["corrected_segments"][0]["text"] == "PyTorch"
    assert note["segments"][0]["text"] == "파이토치"


def test_45_minute_limit_and_bridge(tmp_path,monkeypatch):
    monkeypatch.setattr(main,"MAX_AUDIO_CHUNK_SECONDS",2700)
    monkeypatch.setattr(main,"BRIDGE_AUDIO_SECONDS",600)
    calls=[]
    monkeypatch.setattr(main,"run_command",calls.append)
    wav=tmp_path/"n.wav"
    for length in [42*60,2699.9,2700]:
        assert main.split_audio(wav,length)==[(wav,0)]
    assert not calls
    for length in [2701,3600,5401,8100]:
        chunks=main.split_audio(wav,length)
        bridges=main.make_bridge_chunks(wav,length,chunks)
        assert len(bridges)==len(chunks)-1
        assert all(float(c[c.index("-t")+1])==600 for c in calls[-len(bridges):])
        assert all(bridge[1]+300==chunk[1] for bridge,chunk in zip(bridges,chunks[1:]))
        edges=[c[1] for c in chunks]+[length]
        assert all(300<=b-a<=2700 for a,b in zip(edges,edges[1:]))
