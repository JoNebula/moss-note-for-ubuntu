# 모델과 실행 설정

[모델 잠금 파일](models.lock.json)에 저장소, 리비전, 파일별 SHA-256이 있습니다. 모델 가중치와 추론 라이브러리는 Git에 포함하지 않습니다. 앱은 [MIT](LICENSE)로 제공하고 다운로드한 구성 요소에는 각 배포처의 라이선스가 적용됩니다.

| 용도 | 출처 | 사용 방식 |
|---|---|---|
| 전사와 화자 구분 | [OpenMOSS-Team/MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/tree/10304d926740cf5a5cee05a268086e3265197910) | 0.9B, BF16, Apache-2.0 |
| 토큰 제안 | [wilsonzheng0327/MOSS-Transcribe-Diarize-dflash2](https://huggingface.co/wilsonzheng0327/MOSS-Transcribe-Diarize-dflash2/tree/201410d4b9c89e86d97af160658766206959ad40) | 커뮤니티 체크포인트, BF16, Apache-2.0 |
| 선택 교정·요약 | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e) | FP8, Apache-2.0 |
| 추론 | [vLLM b85b9a354](https://github.com/vllm-project/vllm/tree/b85b9a354f10fc43287152a924befa03cb1fd180) 및 [FlashInfer](https://github.com/flashinfer-ai/flashinfer) | 고정 버전은 [requirements-gpu.txt](requirements-gpu.txt) 참조 |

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

## 선택 모델

Qwen4 FP8은 로컬 포트 18762에서 요청 시 기동합니다. Engram 테이블은 CPU에 두고 전문가 가중치 오프로딩 예산을 기본 12 GiB로 설정했습니다. `QWEN_OFFLOAD`로 변경할 수 있습니다. GPU 메모리 비율은 0.829, 최대 문맥은 16,384토큰입니다.

Basalt는 별도 설치입니다. 기존 사용자 systemd 유닛 `local-basalt@q4.service`가 `http://127.0.0.1:18081/v1`에서 `Qwen4-35B-A3B-NVFP4`를 제공하는 환경만 지원합니다. GPU 공간이 부족할 때 실행 중인 Basalt의 일시 중지를 사용자에게 묻고, 앱이 중지한 경우 작업 후 재시작합니다. 이 저장소는 해당 유닛이나 Q4 가중치를 배포하지 않습니다.
