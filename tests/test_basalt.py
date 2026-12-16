import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient

from app import local_gpu, main
from app.store import NoteStore

ROOT = Path(__file__).resolve().parents[1]


def test_default_pack_and_service_match():
    settings = dict(line.split("=", 1) for line in (ROOT / ".env.example").read_text().splitlines() if "=" in line)
    assert settings["MOSS_Q4"] == "1"
    config = json.loads((ROOT / "config/q4.json").read_text())
    model, = config["models"]
    assert model["alias"] == main.Q4_NAME
    assert model["kv"] == "int8" and model["ple-io"] == "ram"
    assert model["drafter"] == "dflash2" and model["spec"] == 8
    assert model["max-context"] == 65536
    pack = json.loads((ROOT / "models.lock.json").read_text())["basalt"]
    assert model["model"] == "../models/" + next(iter(pack["files"]))
    server = config["server"]
    assert main.Q4_URL == f"http://{server['host']}:{server['port']}/v1"


@pytest.mark.parametrize("action", ["summary", "correct_summary"])
def test_upload_uses_local_q4(tmp_path, monkeypatch, action):
    monkeypatch.setattr(main, "STORE", NoteStore(tmp_path / "test.sqlite"))
    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(main, "QUEUE", asyncio.Queue())
    monkeypatch.setattr(main, "Q4_ENABLED", True)
    with_file = {"file": ("example.wav", b"test")}
    response = TestClient(main.app).post("/api/notes", data={"action": action}, files=with_file)
    assert response.status_code == 202
    assert main.STORE.get(response.json()["id"])["correction_provider"] == "q4"


@pytest.mark.parametrize("active", [True, False])
def test_basalt_service_ownership(monkeypatch, active):
    calls = []

    async def run(*args):
        calls.append(args[2])
        return (int(not active) if args[2] == "is-active" else 0), ""

    monkeypatch.setattr(local_gpu, "run", run)
    response = httpx.Response(200, json={"data": [{"id": main.Q4_NAME}]})
    monkeypatch.setattr(httpx.AsyncClient, "get", AsyncMock(return_value=response))

    async def use():
        async with local_gpu.basalt(main.Q4_URL, main.Q4_NAME):
            assert "stop" not in calls

    asyncio.run(use())
    assert calls == (["is-active"] if active else ["is-active", "start", "stop"])
