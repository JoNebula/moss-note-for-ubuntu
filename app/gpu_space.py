import asyncio
from contextlib import asynccontextmanager

UNIT = "local-basalt@q4.service"

async def run(*args):
    process = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE)
    stdout, _ = await process.communicate()
    return process.returncode, stdout.decode().strip()

@asynccontextmanager
async def reserve(key):
    required = 20500 if key == "vllm" else 28000
    rc, free = await run("nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits")
    if rc or not free.isdigit():
        raise RuntimeError("GPU 메모리 확인에 실패했습니다.")
    if int(free) >= required:
        yield
        return
    command = ("systemctl", "--user")
    if (await run(*command, "is-active", "--quiet", UNIT))[0]:
        raise RuntimeError(f"GPU 메모리가 부족합니다. 약 {required//1000}GB 이상 확보한 뒤 다시 시도하세요.")
    job = "전사" if key == "vllm" else "교정"
    answer, _ = await run(
        "zenity", "--question", "--default-cancel", "--timeout=180",
        "--title=MOSS Note", "--width=410",
        f"--text={job}에 필요한 GPU 메모리가 부족합니다.\n\nBasalt Q4를 잠시 중지하면 진행 중인 추론이 끊깁니다. {job} 작업이 끝나면 Basalt Q4를 다시 시작합니다.",
        "--ok-label=잠시 중지하고 계속", "--cancel-label=취소",
    )
    if answer:
        raise RuntimeError("Basalt Q4를 유지하고 작업을 취소했습니다.")
    if (await run(*command, "stop", UNIT))[0]:
        raise RuntimeError("Basalt Q4를 중지할 수 없습니다.")
    try:
        yield
    finally:
        if (await run(*command, "start", UNIT))[0]:
            await run("notify-send", "MOSS Note", "Basalt Q4 재시작에 실패했습니다.")
