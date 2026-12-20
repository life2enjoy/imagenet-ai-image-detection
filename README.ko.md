# 고정된 ImageNet 백본을 활용한 AI 생성 이미지 탐지

[English](README.md) · **한국어**

ImageNet 사전학습 백본 6종을 고정하고 선형 분류기를 학습해, 별도로 분리한 동물 이미지 440장에서 **AUROC 0.980–0.997**을 기록했습니다. 같은 캡션으로 구성한 데이터셋에서 백본 9종을 비교하고, 통제 실험으로 사전학습과 국소 이미지 단서의 영향을 분석했습니다.

[기술 보고서 (PDF)](docs/report.pdf) · [발표 자료 (PDF)](docs/slides.pdf) · [재현 가이드](docs/RUNNING.md)

## 핵심 결과

| 실험 | 결과 |
| --- | --- |
| 고정 백본의 선형 분류 | ImageNet 백본 6종 모두 **AUROC 0.980–0.997**을 기록했습니다. DRCT는 **0.999**, SDXL Detector는 **0.867**이었습니다. |
| 무작위 초기화 | 무작위 가중치를 고정한 구조 5종은 **AUROC 0.65–0.83**을 기록했습니다. EfficientNet-B0는 **0.500**이었습니다. |
| 패치 섞기 | 32 px 패치에서 무작위 기준을 보정한 성능 유지율은 탐지 **0.92**, 동물 분류 **0.54**였습니다. 8 px에서 탐지 유지율은 **0.17**로 떨어졌습니다. |
| 가우시안 블러와 가림 지도 | 강한 블러(σ = 4)에서도 ImageNet 백본은 **AUROC 0.87–0.93**을 유지했습니다. 가림 지도와 패치 섞기 결과는 약 **8–32 px** 크기의 국소 단서가 이미지 여러 영역에 퍼져 있다는 해석과 일치했습니다. |

![고정 백본 9종의 테스트 AUROC](docs/figures/fig4_auroc.png)

<sub>점은 시드 5회의 평균 테스트 AUROC입니다. 95% 신뢰구간은 시드 42의 예측을 동물 종류별로 층화하고 매칭 그룹 단위로 2,000회 부트스트랩해 계산했습니다.</sub>

## 실험 설계

- **데이터.** 이미지 2,968장은 742개 그룹으로 구성됩니다. 각 그룹에는 iNaturalist 동물 사진 한 장과 같은 캡션을 바탕으로 Stable Diffusion v1.4, SDXL 1.0 Base, FLUX.1-schnell이 생성한 이미지 세 장이 있습니다. 그룹 단위로 학습 518개, 검증 114개, 테스트 110개로 나눴습니다. 테스트에는 실사 110장과 생성 이미지 330장이 포함됩니다.
- **전처리.** 생성 이미지의 해상도, JPEG 품질, 서브샘플링을 같은 그룹의 실사에 맞추고 메타데이터를 제거했습니다. 짧은 변을 256 px로 조정한 뒤 중앙 224 × 224 영역을 잘라 무손실 PNG로 저장했습니다. 파일 정보만 사용한 로지스틱 회귀 기준선은 **AUROC 0.692**를 기록했습니다.
- **모델.** ResNet-18, ResNet-50, EfficientNet-B0, ConvNeXt-T, ViT-B/16, Swin-T, DRCT, SDXL Detector, CLIP ViT-L/14 이미지 인코더를 비교했습니다.
- **학습.** 백본을 고정하고 Adam(학습률 1e-3, 배치 크기 32)으로 선형 분류기를 30 에포크 학습했습니다. 시드 42–46을 사용했습니다. 검증 macro F1을 기준으로 에포크와 임계값을 선택하고, 해당 임계값을 테스트에 적용했습니다.

<details>
<summary>후속 실험 및 그래프</summary>

### 무작위 초기화

같은 모델 구조와 선형 분류 학습 절차에서 ConvNeXt-T의 AUROC는 고정된 무작위 가중치에서 0.647, ImageNet 가중치에서 0.995였습니다. ViT-B/16은 각각 0.829와 0.982였습니다.

<p align="center"><img src="docs/figures/fig6_random_init.png" width="560" alt="ImageNet 사전학습 가중치(파란색)와 무작위 가중치(주황색)의 탐지 AUROC 및 동물 분류 정확도"></p>

### 패치 섞기

112 × 112 px부터 개별 픽셀까지 크기를 바꿔 패치의 위치를 섞었습니다. 성능 유지율은 원본 입력을 1, 무작위 기준을 0으로 정규화했습니다. 섞으면서 생긴 패치 경계를 흐리게 한 뒤에도 32 px에서 탐지 성능이 유지됐습니다.

<p align="center"><img src="docs/figures/fig7_patch_shuffle.png" width="560" alt="섞은 패치 크기에 따른 생성 이미지 탐지(파란색)와 동물 분류(주황색)의 정규화된 성능 유지율"></p>

### 가우시안 블러와 가림 지도

가우시안 블러는 이미지 전체 배치를 유지하면서 미세한 패턴을 줄입니다. σ = 2에서 SDXL Detector가 실사를 생성 이미지로 오분류한 비율은 41%에서 95%로 증가했습니다.

<p align="center"><img src="docs/figures/fig10_blur.png" width="560" alt="가우시안 블러 강도별 탐지 AUROC와 탐지 및 동물 분류 유지율의 차이"></p>

테스트 이미지 96장에 32 × 32 창을 16 px 간격으로 적용해 로짓 기반 가림 지도를 만들었습니다. 탐지는 동물뿐 아니라 벽이나 바닥 같은 배경에도 반응했습니다. 섞은 패치를 원래 위치로 돌려 비교했을 때, 중요도가 높은 패치의 일치율은 112 px에서 46.8%, 32 px에서 24.1%, 16 px에서 21.3%로 낮아져 약 20%의 우연 수준에 가까워졌습니다.

</details>

## 한계

실험 범위는 생성기 3종, 실사 출처 한 곳, 224 × 224 입력입니다. 실사는 JPEG 압축을 두 번, 생성 이미지는 한 번 거쳤습니다. 압축 이력과 이미지 출처가 탐지에 일부 영향을 줬을 수 있습니다. 테스트 샘플 수가 적고 상위 모델의 신뢰구간이 겹칩니다. 국소 단서에 해당하는 구체적인 이미지 통계는 확인하지 못했습니다.

## 실행

Python 3.11과 고정 버전인 PyTorch 2.3.1, torchvision 0.18.1을 사용합니다. 아래 명령으로 CPU 테스트를 실행하고 고정된 데이터셋을 검사할 수 있습니다.

```bash
git clone https://github.com/life2enjoy/imagenet-ai-image-detection.git
cd imagenet-ai-image-detection
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-detection-models.txt

python -m unittest discover -s tests -v
python -m ai_detection inspect --manifest prepared/manifest.csv
```

CUDA 환경에서는 ResNet-18로 1 에포크 학습을 확인할 수 있습니다. 실행할 때마다 새 출력 경로를 사용합니다.

```bash
python -m ai_detection train --config configs/detection/smoke_resnet18.json --output runs/smoke
python -m ai_detection compare --run-dir runs/smoke --output comparison/smoke
```

전체 실험에는 지정된 CUDA 환경과 별도로 내려받은 DRCT 및 SDXL Detector 가중치가 필요합니다. 파이프라인은 실행 정보를 기록하고, 전처리 입력의 체크섬을 확인하며, 체크포인트 재평가 결과를 저장된 예측과 대조합니다. [실행 가이드](docs/RUNNING.md) · [모델 가중치](docs/DETECTION.md#models-and-checkpoints) · [후속 실험 절차](docs/FOLLOWUP.md)

## 데이터 출처와 팀

실사 사진은 iNaturalist에서 가져왔습니다. 매니페스트에는 그룹 ID와 데이터 분할이 기록되어 있습니다. 재배포 권한을 확인하려면 사진별 출처 표기와 라이선스 기록이 필요합니다. [iNaturalist 이용약관](https://www.inaturalist.org/pages/terms)

2026년 2학기 연세대학교 인공지능개론(CAS2250) 5조 팀 프로젝트에서 시작했습니다. 팀원은 정성윤(대표), 유승민, 윤태웅, 김형준, 김상범입니다. 앞서 이미지 1,046장으로 진행한 동물 8종 분류 실험은 [동물 분류 태그](https://github.com/life2enjoy/imagenet-ai-image-detection/tree/v1-animal-classification)에서 확인할 수 있습니다.
