# MOSS Note for Ubuntu

Ubuntu 데스크톱에서 녹음 파일을 화자별로 전사하고, 편집·AI 교정·회의 요약까지 처리합니다. [MOSS Note](https://github.com/JoNebula/moss-note/tree/2fbb57e40d80009e6e6a3195085001ce133a1713)를 기반으로 단일 NVIDIA GPU에 맞췄습니다.

**RTX 5090에서 30분 녹음을 약 29초에 전사했습니다.** 커널 컴파일을 마친 환경에서 모델 기동을 포함하면 약 49초였습니다. 새 설치의 첫 실행은 컴파일에 수 분이 더 걸릴 수 있습니다. 같은 녹음 한 건으로 측정한 값입니다. [설정별 시간과 출력 비교](BENCHMARK.md)

- BF16 가중치와 BF16 KV 캐시를 유지하고 vLLM CUDA Graph, FlashInfer, DFlash2를 함께 사용합니다.
- 45분까지 한 번에 전사합니다. 더 긴 녹음은 경계마다 앞뒤 5분씩 다시 전사해 화자 연결을 돕습니다.
- 전사와 교정 화면에서 진행률과 예상 남은 시간을 확인합니다. 원문과 AI 교정본을 비교하고 요약을 TXT로 저장할 수 있습니다.
- 로컬 전사에는 외부 AI 계정이 필요 없습니다. 교정과 요약은 기본으로 **Basalt Q4 (Qwen4-35B-A3B-NVFP4)** 를 사용합니다. 외부 CLI는 선택 사항입니다.

## 기본 구성

| 작업 | 엔진과 모델 | 주요 설정 |
|---|---|---|
| AI 교정·요약 | [Basalt 0.8.0](https://github.com/jesdga95/basalt/releases/tag/v0.8.0) · [Qwen4 35B-A3B NVFP4](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) | INT8 KV, 문맥 65,536, n-gram 테이블 RAM, DFlash2 |
| 전사·화자 구분 | vLLM · MOSS-Transcribe-Diarize | BF16 가중치와 KV, CUDA Graph, FlashInfer, DFlash2 |

두 엔진은 한 GPU를 번갈아 사용합니다. 교정이나 요약을 시작하면 앱에서 Basalt를 실행하고 작업을 마치면 종료합니다. 이미 실행 중인 서비스는 유지합니다. [Basalt 설정값과 GPU 메모리 사용량](MODELS.md#basalt-q4) · [실제 설정 파일](config/q4.json)

## 설치

검증 환경은 Ubuntu 24.04 x86_64, Python 3.12, RTX 5090 32GB, 시스템 RAM 128GB입니다. CUDA 13을 지원하는 NVIDIA 드라이버와 [uv](https://docs.astral.sh/uv/getting-started/installation/)가 필요합니다. 기본 Basalt 구성은 AVX2 CPU와 NVIDIA Blackwell SM 12.0 GPU, 사용자 systemd 세션을 대상으로 합니다. 다른 환경은 검증하지 않았습니다.

**기본 설치에는 약 34.4GB의 Q4 모델 팩이 추가됩니다.** 전사와 외부 CLI만 쓰려면 아래 설치 명령을 `./scripts/setup.sh --asr-only`로 바꾸세요. 기존 `local-basalt@q4.service`가 있으면 다운로드 및 등록을 생략합니다.

```bash
sudo apt update
sudo apt install -y git wget ffmpeg build-essential python3.12-dev zenity xdg-utils
nvidia-smi
uv --version
git clone https://github.com/JoNebula/moss-note-for-ubuntu.git
cd moss-note-for-ubuntu
./scripts/setup.sh
./scripts/desktop --register
./scripts/desktop
```

설치 스크립트는 앱과 추론용 가상환경을 따로 만들고 [고정한 모델 파일](models.lock.json)을 받아 SHA-256을 확인합니다. vLLM은 모델 저장소의 Python 코드를 실행할 수 있으므로 버전을 바꾸기 전에 코드를 검토하세요. 첫 실행은 GPU 커널 컴파일 때문에 오래 걸릴 수 있습니다.

앱 메뉴에서 **MOSS Note for Ubuntu**를 열면 사용자 systemd 서비스와 Chrome 또는 Chromium 앱 창이 실행됩니다. 두 브라우저가 없으면 기본 브라우저를 엽니다. 앱 주소는 [127.0.0.1:18760](http://127.0.0.1:18760)입니다. 서버만 실행하려면 `./scripts/desktop server`를 사용하세요. 같은 포트의 다른 인스턴스와 동시에 실행하지 마세요.

### 기존 설치에서 Basalt로 전환

기존 설치 폴더에서 앱의 작업이 끝나면 아래 명령을 실행하세요. 설정 파일은 자동으로 덮어쓰지 않습니다.

```bash
git pull --ff-only
./scripts/setup-basalt
```

`.env`의 `MOSS_Q4`를 `1`로 설정하고 앱을 재시작하세요. 등록한 서비스가 이미 있으면 [포트 및 모델 별칭](MODELS.md#basalt-q4)을 확인하세요. 전사 전용 설치 후 교정 기능을 추가할 때도 같은 절차를 사용합니다.

## 요약과 교정

1. 새 노트에서 **전사 후 자동 작업**을 고릅니다. 기본값은 전사만입니다. **전사 → 요약**과 **전사 → 교정 → 요약**도 선택할 수 있습니다.
2. 기존 노트에서는 **편집본** 또는 **AI 교정본** 탭을 선택합니다. 위쪽 **AI 교정 및 요약**에서 모델을 고르고 **편집본 요약** 또는 **교정본 요약**을 누릅니다.
3. 요약은 설정과 전사 탭 사이에 표시됩니다. 핵심 요약, 주요 논의, 결정 사항, 할 일, 미해결 질문 중 내용이 있는 항목만 표시합니다. 다시 요약하면 해당 노트의 이전 요약을 갱신합니다.

| 선택 항목 | 준비할 사항 |
|---|---|
| Basalt Q4 | 기본 선택입니다. `./scripts/setup.sh`가 설치하고 사용자 서비스로 등록합니다. |
| Codex, Claude, Gemini CLI | 원하는 CLI를 설치해 로그인하고 앱의 PATH에서 실행 가능하게 합니다. 모델명과 지원 옵션은 [providers.py](app/providers.py)에 있습니다. |

외부 CLI를 선택하면 확인 후 전사 텍스트와 화자 ID, 관련 용어가 해당 서비스에 전달될 수 있고 계정 사용량이 발생합니다. 오디오 파일은 CLI 입력으로 보내지 않습니다. 로컬 처리만 원하면 Qwen4 또는 전사만 선택하세요.

## GPU 설치 확인

앱이 전사·교정 중이지 않을 때 아래 명령을 실행하세요. 별도 포트 18764에서 동일한 실행 스크립트를 사용합니다. 메모리에서 생성한 2초 무음 WAV를 보내고 응답 형식, DFlash2 그래프 캡처, FlashInfer 및 BF16 캐시 로그를 확인합니다. 테스트 서버는 끝나면 종료됩니다. 기존 노트나 녹음은 사용하지 않습니다.

```bash
./scripts/check-asr dflash2
```

기본 조합은 GPU 0에 25,500 MiB 이상의 여유 공간이 필요합니다. 테스트 도구는 다른 서비스를 중지하지 않습니다. 일반 CUDA Graph만 점검하려면 `./scripts/check-asr graph`를 사용하세요. 실행마다 `logs/vllm.log`를 새로 씁니다.

## 운영과 점검

- 설정은 `.env.example`에서 만든 `.env`에 있습니다. 설정을 수정한 뒤에는 진행 중인 작업이 끝난 후 서비스를 중지하고 앱을 다시 여세요.
- 노트와 오디오는 설치 폴더의 `data/`에 저장됩니다. 삭제나 재설치 전 이 폴더를 백업하세요. 기본 로컬 서버는 인증 없이 동작합니다. 외부에 포트를 공개하지 마세요.
- 모델은 작업할 때 로드하고 끝나면 해제합니다. 실행 기록은 `logs/vllm.log`, 교정과 요약용 Basalt는 `journalctl --user -u local-basalt@q4.service`에서 확인합니다. 로그에 개인 정보가 포함될 수 있습니다.
- GPU 환경을 다시 설치한 뒤에는 `./scripts/setup.sh`를 다시 실행해 앱 전용 vLLM 패치와 모델을 점검하세요.

```bash
journalctl --user -u moss-note-for-ubuntu.service -n 60
systemctl --user stop moss-note-for-ubuntu.service
.venv-vllm/bin/python scripts/models.py --offline
uv run --frozen pytest -q
```

[앱 소스 라이선스](LICENSE) · [모델 및 런타임 출처](MODELS.md) · [측정 방법](BENCHMARK.md)
