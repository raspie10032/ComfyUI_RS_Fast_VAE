**로컬 개발 브랜치** · [영상 VAE 및 오프로딩 변경점](benchmarks/video-probes/README.ko.md)을 추가했습니다. 아래 가이드와 성능 수치는 기존 이미지 공개판 기준입니다.

# RS Fast VAE 0.1.1

[English](README.md) · [설치 파일과 변경 내역](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/releases/tag/v0.1.1) · [실측 보고서](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/blob/v0.1.1/benchmarks/memory42/report.ko.md)

ComfyUI 기본 **VAE Encode**와 **VAE Decode**의 단일 이미지 처리를 가속합니다. 기존 워크플로와 VAE를 그대로 사용하세요. 추가로 연결할 노드는 없습니다. 실행 중 메모리에서만 연결하며 ComfyUI 원본 파일을 수정하지 않습니다. 이전 큐의 이미지, 잠재값, 가중치를 별도로 저장해 재사용하지 않습니다.

**0.1.1부터 Qwen Image 2.1 VAE를 지원합니다.** 고정 해상도 목록을 없애고 입력 형상과 연산 구조에 따라 경로를 고릅니다. 디코딩에서는 층 사이에 필요한 행만 전달해 전체 해상도 임시 버퍼를 줄였습니다. 인코딩에서는 조건이 맞으면 패딩용 복사를 생략합니다. cudaMallocAsync 환경에서는 작은 가중치를 연산 스트림으로 전송해 반복 작업의 VRAM 점유를 줄입니다.

## 설치와 업데이트

한 가지 방법만 선택하세요. `custom_nodes`에 두 사본이 동시에 있으면 중복으로 로드될 수 있습니다. 설치하거나 업데이트한 뒤 ComfyUI를 다시 시작하세요.

- **ComfyUI Manager**에서 [Registry 항목](https://registry.comfy.org/nodes/comfyui-rs-fast-vae)이 표시되면 **RS Fast VAE** 또는 `comfyui-rs-fast-vae`로 검색해 설치합니다.
- **수동 설치**는 [설치 ZIP](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/releases/download/v0.1.1/ComfyUI_RS_Fast_VAE-0.1.1.zip)을 `ComfyUI/custom_nodes`에 풀면 됩니다. `custom_nodes/ComfyUI_RS_Fast_VAE/__init__.py`가 보이면 맞습니다. 이전 수동 설치본은 먼저 `custom_nodes` 밖으로 옮기세요.
- **Git 설치**는 ComfyUI 폴더에서 아래 명령을 실행합니다. 기존 Git 설치본은 `git -C custom_nodes/ComfyUI_RS_Fast_VAE pull --ff-only`로 업데이트하세요.

```bash
git clone https://github.com/raspie10032/ComfyUI_RS_Fast_VAE.git custom_nodes/ComfyUI_RS_Fast_VAE
```

기존 ComfyUI의 Python 3.11 이상 환경을 사용합니다. 설치 시 PyTorch를 교체하거나 모델을 받지 않습니다. 예전 RS Codec Boost 코어 패치를 사용했다면 해당 패치만 먼저 원복하세요.

## 가속 확인과 해제

시작 로그의 `RS Fast VAE installed in memory`는 확장이 연결됐다는 뜻입니다. 아래 환경 변수는 ComfyUI를 시작하기 전에 지정합니다.

| 설정 | 동작 |
|---|---|
| `RS_FAST_VAE_LOG=1` | 호출별 선택 경로와 연산 횟수를 표시합니다. `operators`, `io`, `wan-cuda`는 최적화 경로이고 `native`, `bypass`는 순정 호출입니다. |
| `RS_FAST_VAE=auto` | 기본값입니다. 별도 예열 없이 현재 입력과 지원 연산으로 비용을 추정합니다. |
| `RS_FAST_VAE=strict` | 최적화 경로가 선택되면 순정과 출력 비트를 비교하고 순정 결과를 반환합니다. 시간과 메모리가 더 드는 검증 모드입니다. |
| `RS_FAST_VAE=portable` | Wan 전용 CUDA 경로를 끄고 공통 PyTorch 경로를 요청합니다. |
| `RS_FAST_VAE=off` | 시작할 때 확장을 끕니다. |

경로 선택은 예상 비용에 따르므로 실제 성능은 달라질 수 있습니다. 제거하려면 Manager에서 삭제하거나 설치 폴더를 `custom_nodes` 밖으로 옮긴 뒤 다시 시작하세요.

## 지원 범위

- 배치 1, 단일 이미지 추론이 대상입니다. 순정의 크롭, 텐서 배치, 인덱스 안전 조건은 그대로 적용됩니다. 다중 프레임 영상, SD 1.5와 SDXL의 4채널 VAE, 학습과 텍스트 인코딩은 대상에서 제외됩니다.
- 공통 경로는 Triton 없이도 동작할 수 있습니다. Wan 2.1과 Anima에서 쓰는 16채널 Qwen Image VAE는 전용 CUDA 경로를, 64채널 Qwen Image 2.1은 연산별 최적화 경로를 사용할 수 있습니다. 기존 확장이 같은 함수를 감싸고 있으면 일부 기능이 비활성화될 수 있습니다.
- Linux, [ComfyUI 0.49.3](https://github.com/Comfy-Org/ComfyUI/commit/a75193d3fb7218b5bc53d8be6f2542a6cbcc5def), PyTorch `2.14.0+cu130`, cuDNN `92400`, Triton `3.8.0`, CUDA Python 바인딩, RTX 4070 Ti SUPER와 RTX 5060 Ti에서 BF16으로 시험했습니다. 일부 커널은 이 라이브러리 버전과 SM 89 또는 SM 120을 요구합니다. 다른 환경에서는 일부 최적화만 쓰거나 순정으로 실행할 수 있습니다.
- `point.py`의 선택적 투영 연산은 연산 능력과 SM 개수를 함께 확인합니다. 메모리 배치와 연산 순서를 검증한 8.9 / 66 SM(RTX 4070 Ti SUPER), 12.0 / 36 SM(RTX 5060 Ti)에서만 이 경로가 열립니다. RTX 4090·5090 등 다른 구성은 이 경로를 건너뛰며, 조건에 맞는 다른 최적화는 계속 사용할 수 있습니다.

## ComfyUI 네이티브 대비 실측

[dev42 측정표](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/blob/v0.1.1/benchmarks/memory42/comparison.csv)는 Qwen Image 2.1을 두 GPU에서 1024×1024, 1040×976, 1440×1440, 2048×2048로 시험한 기록입니다. 매번 새 VAE를 불러와 합성 입력으로 기본 노드 한 개를 실행했습니다. **가속 배율은 순정 노드 시간 ÷ 가속 노드 시간**입니다. 로더와 강제 언로드 시간은 제외했습니다. 배포판은 측정본에 PyTorch API 두 가지의 호환성 검사와 버전 표기 변경을 적용했습니다.

- 출력 비트는 **24건 모두 일치**했습니다. 중앙값 **1.459배**, 범위 **1.287~1.631배**이며, 2배 이상은 0건입니다. 별도 비정형 입력 8건도 일치했지만 두 GPU 모두 1219×737 첫 인코딩은 순정보다 느렸습니다.
- RTX 5060 Ti에서 2048×2048로 [별도 측정한 프로세스 최대 VRAM](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/blob/v0.1.1/benchmarks/memory42/vram.csv)은 반복 디코딩에서 **6,028 → 2,740MiB로 54.5%**, 반복 RGB·RGBA 인코딩에서 **4,076 → 3,540MiB로 13.2%** 줄었습니다. 약 70ms 간격의 관측값이라 순간적인 피크는 놓칠 수 있습니다.
- [이전 dev38 시험](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/blob/v0.1.1/benchmarks/previous-152.csv)에서는 Wan과 Anima의 일부 조건이 0.1.0보다 느렸습니다. 이번에는 그 152건 전체를 다시 측정하지 않았습니다. 설치 패키지로 Anima 워크플로 두 건과 Qwen Image 2.1 검증 모드 두 건을 확인했습니다. 모든 모델과 입력에서 같은 속도나 비트 일치를 보장하지 않습니다.

[빌드 및 재현 방법](tools/README.md) · [전체 소스와 실험 기록](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/tree/v0.1.1) · [GPL-3.0-only](LICENSE) · [출처](THIRD_PARTY_NOTICES.md)
