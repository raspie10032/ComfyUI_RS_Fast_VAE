# RS Fast VAE 0.2.1

[English](README.md) · [설치 파일과 변경 내역](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/releases/tag/v0.2.1) · [이전 이미지 측정 보고서](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/blob/v0.2.1/benchmarks/memory42/report.ko.md)

ComfyUI 기본 **VAE Encode**와 **VAE Decode**에서 이미지와 영상 처리를 최적화합니다. 기존 워크플로와 VAE를 그대로 사용하세요. 추가로 연결할 노드는 없습니다. 실행 중 메모리에서만 연결하며 ComfyUI 원본 파일을 수정하지 않습니다. 이전 큐의 이미지, 잠재값, 가중치를 별도로 저장해 재사용하지 않습니다.

**0.2.1은 영상 처리 중 오류가 발생했을 때 순정으로 복귀하는 동작을 개선했습니다.** Wan의 원본 메서드가 바뀌면 해당 최적화를 건너뜁니다. 복구 가능한 Triton 컴파일·실행 오류가 발생하면 ComfyUI가 영상 전체를 기본 경로로 다시 처리합니다.

Wan 2.1, Wan 2.2, HunyuanVideo의 영상 VAE 지원은 실험 단계입니다. 일부 긴 Wan 2.1 영상에서 중간 결과를 시스템 RAM에 두어 GPU 메모리 사용을 줄일 수 있습니다. 이때 고정된 시스템 RAM 사용량이 늘어납니다. 0.2.1에서는 디코딩한 각 구간을 최종 CPU 버퍼에 바로 써서 영상 전체 크기의 BF16 임시 버퍼 하나를 없앴습니다. 1280×720 81프레임 기준 약 427 MiB에 해당하며, 실제 최대 RAM 사용량의 감소 폭은 측정하지 않았습니다.

호환되는 영상과 Qwen Image 2.1 이미지에서 ComfyUI에 요청하는 작업 공간을 호출별로 조정합니다. Dynamic VRAM, cudaMallocAsync, BF16, CPU 입출력 등의 조건이 맞을 때만 요청량을 줄입니다. 전역 예비 메모리 설정은 유지합니다. [경로 선택과 작업 공간 계산 방법](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/tree/v0.2.1/benchmarks/video-probes)

CUDA 컨텍스트를 다시 만들 때 이전 커널 핸들을 재사용하지 않도록 캐시 키를 바꿨습니다. 선택 기능 하나가 등록에 실패해도 나머지 등록을 계속합니다.

## 설치와 업데이트

한 가지 방법만 선택하세요. `custom_nodes`에 두 사본이 동시에 있으면 중복으로 로드될 수 있습니다. 설치하거나 업데이트한 뒤 ComfyUI를 다시 시작하세요.

- **ComfyUI Manager**를 사용한다면 [Registry](https://registry.comfy.org/nodes/comfyui-rs-fast-vae)에서 제공하는 버전을 확인하세요. 0.2.1이 목록에 없으면 아래 ZIP이나 Git으로 설치할 수 있습니다.
- **수동 설치**는 [설치 ZIP](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/releases/download/v0.2.1/ComfyUI_RS_Fast_VAE-0.2.1.zip)을 `ComfyUI/custom_nodes`에 풀면 됩니다. `custom_nodes/ComfyUI_RS_Fast_VAE/__init__.py`가 보이면 맞습니다. 이전 수동 설치본은 먼저 `custom_nodes` 밖으로 옮기세요.
- **Git 설치**는 ComfyUI 폴더에서 아래 명령을 실행합니다. 기존 Git 설치본은 `git -C custom_nodes/ComfyUI_RS_Fast_VAE pull --ff-only`로 업데이트하세요.

```bash
git clone https://github.com/raspie10032/ComfyUI_RS_Fast_VAE.git custom_nodes/ComfyUI_RS_Fast_VAE
```

기존 ComfyUI의 Python 3.11 이상 환경을 사용합니다. 설치 시 PyTorch를 교체하거나 모델을 받지 않습니다. 예전 RS Codec Boost 코어 패치를 사용했다면 해당 패치만 먼저 원복하세요.

## 가속 확인과 해제

시작 로그의 `RS Fast VAE installed in memory`는 확장이 연결됐다는 뜻입니다. 아래 환경 변수는 ComfyUI를 시작하기 전에 지정합니다.

| 설정 | 동작 |
|---|---|
| `RS_FAST_VAE_LOG=1` | 호출별 선택 경로와 연산 횟수를 표시합니다. `operators`, `io`, `wan-cuda`, `video-*`는 최적화 경로이고 `native`, `bypass`는 순정 호출입니다. 작업 공간을 줄인 경우 순정 요청량과 변경 요청량을 바이트 단위로 기록합니다. |
| `RS_FAST_VAE=auto` | 기본값입니다. 별도 예열 없이 현재 입력과 지원 연산으로 비용을 추정합니다. |
| `RS_FAST_VAE=strict` | 최적화 경로가 선택되면 순정과 출력 비트를 비교하고 순정 결과를 반환합니다. 시간과 메모리가 더 드는 검증 모드입니다. |
| `RS_FAST_VAE=portable` | Wan 전용 CUDA 경로를 끄고 공통 PyTorch 경로를 요청합니다. |
| `RS_FAST_VAE_MEMORY=native` | 다른 최적화는 유지하고 작업 공간 요청량만 순정값으로 복원합니다. |
| `RS_FAST_VAE=off` | 시작할 때 확장을 끕니다. |

경로 선택은 예상 비용에 따르므로 실제 성능은 달라질 수 있습니다. 제거하려면 Manager에서 삭제하거나 설치 폴더를 `custom_nodes` 밖으로 옮긴 뒤 다시 시작하세요.

## 지원 범위

- 단일 이미지 또는 영상 한 편을 추론할 때 적용됩니다. SD 1.5와 SDXL의 4채널 VAE, 학습과 텍스트 인코딩은 대상에서 제외됩니다.
- 영상은 RGB 출력, CPU 출력 장치, 4n+1프레임을 요구합니다. 가로와 세로는 각각 Wan 2.2에서는 16의 배수, Wan 2.1과 지원되는 HunyuanVideo에서는 8의 배수여야 합니다. 분할 처리는 확인된 방향과 크기, 프레임 수 조합에서만 선택합니다. 다른 입력에서는 조각을 마지막에 한 번만 합치거나 입출력 복사만 줄이거나 순정으로 실행합니다.
- 공통 경로는 Triton 없이도 동작할 수 있습니다. Wan 2.1과 Anima에서 쓰는 16채널 Qwen Image VAE는 전용 CUDA 경로를, 64채널 Qwen Image 2.1은 연산별 최적화 경로를 사용할 수 있습니다. 기존 확장이 같은 함수를 감싸고 있으면 일부 기능이 비활성화될 수 있습니다.
- Linux, [ComfyUI 0.49.3](https://github.com/Comfy-Org/ComfyUI/commit/a75193d3fb7218b5bc53d8be6f2542a6cbcc5def), PyTorch `2.14.0+cu130`, cuDNN `92400`, Triton `3.8.0`, CUDA Python 바인딩, RTX 4070 Ti SUPER와 RTX 5060 Ti에서 BF16으로 시험했습니다. 일부 커널은 이 라이브러리 버전과 SM 89 또는 SM 120을 요구합니다. 다른 환경에서는 일부 최적화만 쓰거나 순정으로 실행할 수 있습니다.
- `point.py`의 선택적 투영 연산은 연산 능력과 SM 개수를 함께 확인합니다. 메모리 배치와 연산 순서를 검증한 8.9 / 66 SM(RTX 4070 Ti SUPER), 12.0 / 36 SM(RTX 5060 Ti)에서만 이 경로가 열립니다. RTX 4090·5090 등 다른 구성은 이 경로를 건너뛰며, 조건에 맞는 다른 최적화는 계속 사용할 수 있습니다.

## ComfyUI 네이티브 대비 이전 실험 결과

[영상 실험 원본](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/tree/v0.2.1/benchmarks/video-probes)은 0.2.0에 통합하기 전에 측정했습니다. Wan 2.1 1280×720 81프레임 디코딩에서 2분할과 RAM을 사용한 실험은 순정 28.59초에서 20.67초로 줄었습니다. GPU 전체 관측 피크는 10,737 → 4,535 MiB, 고정 시스템 RAM 피크는 1,312 → 3,272 MiB였습니다. **0.2.1 통합판의 속도와 실제 오프로딩 감소량은 측정하지 않았습니다.**

### Qwen Image 2.1 정지 이미지

[dev42 측정표](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/blob/v0.1.1/benchmarks/memory42/comparison.csv)는 Qwen Image 2.1을 두 GPU에서 1024×1024, 1040×976, 1440×1440, 2048×2048로 시험한 기록입니다. 매번 새 VAE를 불러와 합성 입력으로 기본 노드 한 개를 실행했습니다. **가속 배율은 순정 노드 시간 ÷ 가속 노드 시간**입니다. 로더와 강제 언로드 시간은 제외했습니다.

- 출력 비트는 **24건 모두 일치**했습니다. 중앙값 **1.459배**, 범위 **1.287~1.631배**이며, 2배 이상은 0건입니다. 별도 비정형 입력 8건도 일치했지만 두 GPU 모두 1219×737 첫 인코딩은 순정보다 느렸습니다.
- RTX 5060 Ti에서 2048×2048로 [별도 측정한 프로세스 최대 VRAM](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/blob/v0.1.1/benchmarks/memory42/vram.csv)은 반복 디코딩에서 **6,028 → 2,740MiB로 54.5%**, 반복 RGB·RGBA 인코딩에서 **4,076 → 3,540MiB로 13.2%** 줄었습니다. 약 70ms 간격의 관측값이라 순간적인 피크는 놓칠 수 있습니다.
- [이전 dev38 시험](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/blob/v0.1.1/benchmarks/previous-152.csv)에서는 Wan과 Anima의 일부 조건이 0.1.0보다 느렸습니다. 모든 모델과 입력에서 같은 속도나 비트 일치를 보장하지 않습니다.

[빌드 및 재현 방법](tools/README.md) · [전체 소스와 실험 기록](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/tree/v0.2.1) · [GPL-3.0-only](LICENSE) · [출처](THIRD_PARTY_NOTICES.md)
