# 모델과 실행 설정

[모델 잠금 파일](models.lock.json)에 저장소, 리비전, 파일별 SHA-256이 있습니다. 모델 가중치와 추론 라이브러리는 Git에 포함하지 않습니다. 앱은 [MIT](LICENSE)로 제공하고 다운로드한 구성 요소에는 각 배포처의 라이선스가 적용됩니다.

| 용도 | 출처 | 사용 방식 |
|---|---|---|
| 전사와 화자 구분 | [OpenMOSS-Team/MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/tree/10304d926740cf5a5cee05a268086e3265197910) | 0.9B, BF16, Apache-2.0 |
| 토큰 제안 | [wilsonzheng0327/MOSS-Transcribe-Diarize-dflash2](https://huggingface.co/wilsonzheng0327/MOSS-Transcribe-Diarize-dflash2/tree/201410d4b9c89e86d97af160658766206959ad40) | 커뮤니티 체크포인트, BF16, Apache-2.0 |
| 기본 교정·요약 | [jesdga/Qwen4-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/tree/e986e975935d96b01f491dd9f9bf4ca9dce112d5) | Qwen4-35B-A3B-NVFP4.basalt, Apache-2.0 |
| 교정·요약 엔진 | [Basalt v0.8.0 Linux x64](https://github.com/jesdga95/basalt/releases/tag/v0.8.0) | [라이선스](https://github.com/jesdga95/basalt/blob/v0.8.0/LICENSE) |
| 추론 | [vLLM b85b9a354](https://github.com/vllm-project/vllm/tree/b85b9a354f10fc43287152a924befa03cb1fd180) 및 [FlashInfer](https://github.com/flashinfer-ai/flashinfer) | 고정 버전은 [requirements-gpu.txt](requirements-gpu.txt) 참조 |

## Basalt Q4

[실행 설정](config/q4.json) · [설치 스크립트](scripts/setup-basalt) · [실행 스크립트](scripts/run-basalt) · [모델 팩 설명](https://github.com/jesdga95/basalt/blob/v0.8.0/docs/models/qwen4-35b-a3b.md)

| 항목 | 값 |
|---|---|
| 모델 별칭 | `Qwen4-35B-A3B-NVFP4` |
| API | `http://127.0.0.1:18081/v1` |
| GPU / 동시 작업 | GPU 0 / 1개 |
| KV 캐시 / 최대 문맥 | INT8 / 65,536토큰 |
| 메모리 여유분 | VRAM 2,560 MiB / RAM 16,384 MiB |
| n-gram 테이블 | `ple-io=ram` |
| 추측 디코딩 | `drafter=dflash2`, `spec=8`, `suffix-draft=3` |
| 교정 기본값 | 48개 발화, 문맥 12개, 최대 출력 8,192토큰 |

RTX 5090에서 서버 시작 로그 기준으로 GPU에 19.1 GiB, n-gram 테이블에 10.7 GiB, 그 외 RAM에 0.5 GiB를 배치했습니다. KV 캐시와 실행용 메모리는 별도입니다. 전문가 가중치의 배치는 Basalt가 자동으로 결정합니다. 실제 값은 시작 시 가용 메모리에 따라 달라집니다.

### 설치와 확인

기본 설치는 Basalt 압축 파일의 SHA-256을 확인한 뒤 `.tools/` 아래에 풀고 전용 Python 환경을 구성합니다. CUDA 13 라이브러리는 전사용 환경에서 가져옵니다. 모델은 `models/`에 저장하며 [잠금 파일](models.lock.json)의 SHA-256으로 검증합니다. 바이너리와 가중치는 Git에 포함하지 않습니다.

기존 `local-basalt@q4.service`가 로드되면 해당 유닛을 재사용합니다. 이 경우 설치 스크립트가 기존 모델과 설정을 변경하거나 검증하지 않으므로 위의 주소와 별칭을 맞춰야 합니다. 처음 등록한 유닛은 설치 폴더의 절대 경로를 사용합니다. 설치 폴더를 옮기면 해당 유닛의 ExecStart 경로도 수정하고 `systemctl --user daemon-reload`를 실행하세요.

```bash
systemctl --user cat local-basalt@q4.service
systemctl --user start local-basalt@q4.service
wget -qO- http://127.0.0.1:18081/v1/models
journalctl --user -u local-basalt@q4.service -n 30
```

목록에 위 모델 별칭이 나타나는지 확인하세요. 직접 테스트용으로 시작했다면 확인을 마친 후 `systemctl --user stop local-basalt@q4.service`로 GPU를 반환하세요. 앱이 먼저 시작한 서비스는 앱에서 정리합니다. 전사할 때 GPU 공간이 부족하면 이미 실행 중인 Basalt를 잠시 중지해도 되는지 묻고, 앱이 중지한 경우 전사 후 다시 시작합니다.

## 전사 프로필

`.env`의 `MOSS_ASR_PROFILE`을 변경합니다. 각 설정은 동일한 BF16 원모델을 사용합니다. 앱에서 한 번에 요청 하나를 처리하며 최대 문맥은 98,304토큰, 출력 한도는 49,152토큰입니다.

| 값 | CUDA Graph | 디코더 | 제안 모델 |
|---|---|---|---|
| `dflash2` (기본) | 켬 | FlashInfer | DFlash2, 한 번에 7개 제안 |
| `flashinfer` | 켬 | FlashInfer | 없음 |
| `graph` | 켬 | vLLM 기본 선택 | 없음 |
| `eager` | 끔 | vLLM 기본 선택 | 없음 |

- RTX 5090에서 기본 백엔드는 FlashAttention이었습니다. FlashInfer 설정에서도 오디오 인코더와 제안 모델은 FlashAttention을 사용했습니다. `VLLM_USE_FLASHINFER_SAMPLER=0`은 샘플러 설정입니다.
- 앱은 GPU 0의 여유 공간이 20,500 MiB 이상일 때 전사를 시도합니다. DFlash2는 시작 시 25,500 MiB 이상이고 제안 모델과 패치가 있을 때 GPU 메모리 비율 0.76을 사용합니다. 조건이 맞지 않으면 일반 CUDA Graph로 시작합니다. 기동 이후의 오류까지 자동 재시도하지는 않습니다.
- [패치](scripts/moss-spec-interface.py)는 앱 전용 가상환경의 MOSS 클래스에 `SupportsEagle3`를 추가해 Qwen3 디코더의 중간 출력을 노출합니다. 실제 제안 모델은 DFlash2입니다. 이 조합은 고정한 vLLM 개발 버전을 기준으로 합니다.
- [모델 준비 코드](scripts/models.py)는 원본을 보존하고 별도 폴더에 DFlash2용 설정을 만듭니다. 131,072토큰 슬라이딩 윈도우가 전체 앱 문맥을 포함하므로 full attention을 쓰고 causal 설정은 유지합니다. vLLM이 서로 다른 KV 캐시 그룹을 맞추기 위해 할당하는 공간을 줄입니다. 최대 문맥을 늘릴 때는 이 가정을 다시 확인하세요.
