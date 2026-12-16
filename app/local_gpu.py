import asyncio, os, signal
from app.gpu_space import reserve, run, UNIT
from contextlib import asynccontextmanager, suppress
from pathlib import Path
import httpx

root=Path(__file__).resolve().parents[1]
enabled=os.getenv('MOSS_LOCAL')=='1'
lock=asyncio.Lock()
state=''
names = {'vllm': 'MOSS'}


def installed(key):
    folder = root / 'models' / 'MOSS-Transcribe-Diarize'
    return key == 'vllm' and (root / '.venv-vllm/bin/vllm').exists() and len(list(folder.glob('*.safetensors'))) == 1


async def basalt_installed():
    try:
        code, state = await run("systemctl", "--user", "show", UNIT, "--property=LoadState", "--value")
    except OSError:
        return False
    return code == 0 and state == "loaded"


@asynccontextmanager
async def use(key, url, name):
    global state
    if not enabled:
        yield
        return
    async with lock:
        if key == "q4":
            state = "Qwen4 Q4 불러오는 중"
            try:
                async with basalt(url, name):
                    state = "Qwen4 Q4 실행 중"
                    yield
            finally:
                state = ""
            return
        if not installed(key):
            raise RuntimeError(f'{names[key]} 설치가 끝난 후 다시 시도하세요.')
        state='GPU 확인 중'
        try:
            async with reserve(key), serve(key, url, name):
                yield
        finally:
            state=''

@asynccontextmanager
async def serve(key, url, name):
    global state
    log=root/'logs'/f'{key}.log'
    with log.open('wb') as out:
        proc=await asyncio.create_subprocess_exec(str(root/'scripts/local-model'),key,stdout=out,stderr=out,start_new_session=True)
    try:
        state=names[key]+' 불러오는 중'
        async with httpx.AsyncClient(timeout=3,trust_env=False) as client:
            for _ in range(900):
                await asyncio.sleep(1)
                if proc.returncode is not None:
                    raise RuntimeError(f'{names[key]} 실행 실패 · {log}')
                try:
                    result=await client.get(url+'/models')
                    if result.is_success and name in [m['id'] for m in result.json()['data']]:
                        break
                except httpx.HTTPError:
                    pass
            else:
                raise RuntimeError(f'모델 로딩 시간 초과 · {log}')
        state=names[key]+' 실행 중'
        yield
    finally:
        state='GPU 메모리 정리 중'
        with suppress(ProcessLookupError):
            proc.terminate()  # Let vLLM shut down its workers before killing stragglers.
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(proc.wait(),15)
        with suppress(ProcessLookupError):
            os.killpg(proc.pid,signal.SIGKILL)
        await proc.wait()
        state=''

@asynccontextmanager
async def basalt(url, name):
    command = ("systemctl", "--user")
    started = (await run(*command, "is-active", "--quiet", UNIT))[0] != 0
    if started and (await run(*command, "start", UNIT))[0]:
        raise RuntimeError("Basalt Q4를 시작하지 못했습니다. scripts/setup-basalt 및 서비스 로그를 확인하세요.")
    try:
        async with httpx.AsyncClient(timeout=3, trust_env=False) as client:
            for _ in range(120):
                try:
                    r = await client.get(url + "/models")
                    if r.is_success and name in [m["id"] for m in r.json().get("data", [])]:
                        break
                except httpx.HTTPError:
                    pass
                if (await run(*command, "is-active", "--quiet", UNIT))[0]:
                    raise RuntimeError("Basalt Q4가 종료되었습니다. scripts/setup-basalt 및 서비스 로그를 확인하세요.")
                await asyncio.sleep(1)
            else:
                raise RuntimeError("Basalt Q4 준비 시간 초과. scripts/setup-basalt 및 서비스 로그를 확인하세요.")
        yield
    finally:
        if started:
            await run(*command, "stop", UNIT)
