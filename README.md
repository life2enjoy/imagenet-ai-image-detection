# AI-Generated Image Detection with Frozen ImageNet Backbones

**English** · [한국어](README.ko.md)

Six frozen ImageNet-pretrained backbones with linear heads reached **0.980–0.997 AUROC** on 440 held-out animal images. The study compared nine backbones on a caption-matched dataset and used controlled experiments to examine the contribution of pretraining and local image cues.

[Technical report (PDF)](docs/report.pdf) · [Slides (PDF)](docs/slides.pdf) · [Reproduction guide](docs/RUNNING.md)

## Key results

| Experiment | Result |
| --- | --- |
| Frozen linear probes | All six ImageNet backbones reached **0.980–0.997 AUROC**. DRCT reached **0.999** and SDXL Detector reached **0.867**. |
| Random initialization | Five architectures scored **0.65–0.83 AUROC** with frozen random weights. EfficientNet-B0 scored **0.500**. |
| Patch shuffling | With 32 px patches, detection retained **0.92** of its above-chance performance and animal classification retained **0.54**. At 8 px, detection retention fell to **0.17**. |
| Gaussian blur and occlusion | ImageNet backbones retained **0.87–0.93 AUROC** under strong blur (σ = 4). Occlusion maps and patch shuffling were consistent with local cues distributed across the image at a scale of roughly **8–32 px**. |

![Test AUROC across nine frozen backbones](docs/figures/fig4_auroc.png)

<sub>Points show mean test AUROC across five seeds. Intervals are 95% confidence intervals from 2,000 resamples of seed 42 predictions, bootstrapped by matched group and stratified by animal class.</sub>

## Benchmark design

- **Data.** The 2,968 images form 742 groups. Each group contains one iNaturalist animal photo and three images generated from its caption using Stable Diffusion v1.4, SDXL 1.0 Base, and FLUX.1-schnell. We split by group into 518 train, 114 validation, and 110 test groups. The test split contains 110 real and 330 generated images.
- **Preprocessing.** We matched generated images to their paired real photo's resolution, JPEG quality and subsampling, and stripped metadata. The shorter side was resized to 256 px and each 224 × 224 center crop was saved as a lossless PNG. A logistic regression baseline using file-level features reached **0.692 AUROC**.
- **Models.** We compared ResNet-18, ResNet-50, EfficientNet-B0, ConvNeXt-T, ViT-B/16, Swin-T, DRCT, SDXL Detector, and the CLIP ViT-L/14 image encoder.
- **Training.** We trained a linear head on each frozen backbone for 30 epochs with Adam (learning rate 1e-3, batch size 32) across seeds 42–46. The epoch and threshold were selected using validation macro F1. The selected threshold was applied to the test set.

<details>
<summary>Follow-up experiments and figures</summary>

### Random initialization

With the same architectures and linear-probe training protocol, ConvNeXt-T scored 0.647 AUROC with frozen random weights and 0.995 with ImageNet weights. ViT-B/16 scored 0.829 and 0.982, respectively.

<p align="center"><img src="docs/figures/fig6_random_init.png" width="560" alt="Detection AUROC and animal classification accuracy with ImageNet-pretrained weights in blue and randomly initialized weights in orange"></p>

### Patch shuffling

We shuffled patches ranging from 112 × 112 px down to individual pixels. Retention is normalized to 1 for unmodified inputs and 0 for chance. Detection performance at 32 px persisted after blurring the seams introduced by shuffling.

<p align="center"><img src="docs/figures/fig7_patch_shuffle.png" width="560" alt="Normalized performance retention by shuffled patch size for generated-image detection in blue and animal classification in orange"></p>

### Gaussian blur and occlusion

Gaussian blur reduces fine detail while preserving global layout. At σ = 2, SDXL Detector's false-positive rate on real photographs rose from 41% to 95%.

<p align="center"><img src="docs/figures/fig10_blur.png" width="560" alt="Detection AUROC by Gaussian blur strength and the difference between detection and animal classification retention"></p>

We generated logit-based occlusion maps for 96 test images using a 32 × 32 window and 16 px stride. Detection responded to regions such as walls and floors as well as the animal. After mapping shuffled patches back to their original locations, overlap among the top-ranked patches fell from 46.8% at 112 px to 24.1% at 32 px and 21.3% at 16 px, approaching the roughly 20% chance level.

</details>

## Limitations

The study covers three generators, one real-image source, and 224 × 224 inputs. Real photos underwent two rounds of JPEG compression and generated images underwent one. Compression history and source could contribute to detection. The test set is small, intervals for the top models overlap, and the experiments leave the specific image statistics behind the local cues unresolved.

## Run

Use Python 3.11 with the pinned PyTorch 2.3.1 and torchvision 0.18.1 dependencies. These commands run the CPU test suite and inspect the frozen dataset.

```bash
git clone https://github.com/life2enjoy/imagenet-ai-image-detection.git
cd imagenet-ai-image-detection
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-detection-models.txt

python -m unittest discover -s tests -v
python -m ai_detection inspect --manifest prepared/manifest.csv
```

Run a one-epoch ResNet-18 smoke test on a CUDA machine. Use fresh output directories for each run.

```bash
python -m ai_detection train --config configs/detection/smoke_resnet18.json --output runs/smoke
python -m ai_detection compare --run-dir runs/smoke --output comparison/smoke
```

The full runs require the pinned CUDA setup and separate DRCT and SDXL Detector weights. The pipeline records run provenance, verifies prepared inputs with checksums, and compares reevaluated checkpoints with saved predictions. [Run guide](docs/RUNNING.md) · [Model weights](docs/DETECTION.md#models-and-checkpoints) · [Follow-up protocol](docs/FOLLOWUP.md)

## Data and credits

Real photographs are from iNaturalist. The manifest records group IDs and splits. Per-photo attribution and licensing records are needed to verify redistribution rights. [iNaturalist terms](https://www.inaturalist.org/pages/terms)

This project originated in Yonsei University's Introduction to Artificial Intelligence course (CAS2250), Fall 2026, Team 5. Team members are 정성윤 (lead), 유승민, 윤태웅, 김형준, and 김상범. The earlier eight-class animal classification experiment used 1,046 images and is available at the [animal classification tag](https://github.com/life2enjoy/imagenet-ai-image-detection/tree/v1-animal-classification).
