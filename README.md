# AI-Generated Image Detection with Frozen ImageNet Backbones

**English** · [한국어](README.ko.md)

Can general-purpose visual features distinguish real photographs from generated images? Six frozen ImageNet backbones with a linear classifier reached **0.980–0.997 AUROC** on a held-out, caption-matched benchmark of animal images. Random initialization and image perturbation experiments tested how pretraining and local image structure contributed to that performance.

## Results

| Experiment | Finding |
| --- | --- |
| Linear probes on nine frozen backbones | The six ImageNet models reached **0.980–0.997 AUROC**. The dedicated DRCT detector reached **0.999** on the same test set. |
| Random initialization | With the same architectures and linear-probe protocol, five ImageNet architectures reached **0.65–0.83 AUROC** using random weights. EfficientNet-B0 reached **0.500**. |
| Patch shuffling and blur | At 32 px, detection retained **0.92** of its above-chance performance and animal classification retained **0.54**. Detection retention fell to **0.17** at 8 px. Under strong blur (σ = 4), detection AUROC was **0.87–0.93**. |
| Occlusion analysis | Attribution maps showed sensitivity to multiple image regions, including the background. Together with the perturbation results, this suggests distributed local cues on a scale of roughly **8–32 px**. |

![Test AUROC across nine frozen backbones](docs/figures/fig4_auroc.png)

## Follow-up experiments

### Random initialization

To test how much pretraining contributed, we froze randomly initialized versions of the same architectures and trained identical linear heads. ConvNeXt-T scored 0.647 AUROC with random weights and 0.995 with ImageNet weights. ViT-B/16 scored 0.829 and 0.982, respectively. Randomly initialized EfficientNet-B0 produced collapsed features and scored 0.500 AUROC.

<p align="center"><img src="docs/figures/fig6_random_init.png" width="560" alt="Detection AUROC and eight-class animal classification accuracy for ImageNet-pretrained and randomly initialized backbones"></p>
<p align="center"><sub>Blue dots show ImageNet weights and orange rings show random weights. The upper panel shows detection AUROC. The lower panel shows animal classification accuracy.</sub></p>

### Patch shuffling and Gaussian blur

We shuffled patches ranging from 112 × 112 px down to individual pixels. Performance retention is normalized to 1 for unmodified inputs and 0 for chance. At 32 px, the detector retained most of its performance even after we blurred the seams introduced by shuffling. This control tested whether those seams explained the result.

<p align="center"><img src="docs/figures/fig7_patch_shuffle.png" width="560" alt="Normalized performance retention for generated-image detection and animal classification as shuffled patches get smaller"></p>
<p align="center"><sub>Blue shows detection and orange shows animal classification. Shading in the upper panel spans the minimum and maximum across the six ImageNet models.</sub></p>

Gaussian blur let us attenuate fine detail while preserving the overall image layout. The ImageNet backbones retained 0.87–0.93 AUROC at σ = 4. At σ = 2, the SDXL Detector's false-positive rate on real photographs rose from 41% to 95%.

<p align="center"><img src="docs/figures/fig10_blur.png" width="560" alt="Detection AUROC across Gaussian blur strengths and differences between detection and animal classification retention"></p>

### Occlusion maps

We used a 32 × 32 window with a 16 px stride to create logit-based occlusion maps for 96 images. Animal classification responded strongly to heads and torsos. Detection also responded to backgrounds such as walls and floors. After we mapped shuffled patches back to their original positions, overlap between the most important patches fell from 46.8% at 112 px to 24.1% at 32 px. Detection still retained 0.92 at 32 px, consistent with cues distributed across multiple regions.

## Benchmark design

- **Matched data.** The dataset contains 742 groups and 2,968 images. Each group contains one iNaturalist animal photograph and three images generated from its caption with Stable Diffusion v1.4, SDXL, and FLUX. Splits are assigned by group. The held-out test set contains 440 images from 110 groups.
- **Controlled comparison.** The benchmark uses six ImageNet backbones, two dedicated detectors, and CLIP ViT-L/14. A linear head is trained on frozen features for five seeds. Epoch and threshold selection use validation macro F1. Reported AUROC is the five-seed mean. The 95% intervals use 2,000 animal-stratified resamples of matched groups from seed 42.
- **Scope.** The results describe three generators, a single real-image source, and 224 × 224 inputs. JPEG compression histories differed between real and generated images. The experiments identify a range of spatial scales consistent with the observed behavior. They leave the specific image statistics unresolved.

## Run

From the repository root, use Python 3.11 with the pinned PyTorch 2.3.1 and torchvision 0.18.1 dependencies.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-detection-models.txt

python -m unittest discover -s tests -v
python -m ai_detection inspect --manifest prepared/manifest.csv
```

To run a one-epoch ResNet-18 check on a CUDA machine:

```bash
python -m ai_detection train --config configs/detection/smoke_resnet18.json --output runs/smoke
python -m ai_detection compare --run-dir runs/smoke --output comparison/smoke
```

Use a fresh output directory for each run. Full reproduction requires the pinned CUDA setup and separately sourced DRCT and SDXL Detector weights. [Environment and weights](docs/DETECTION.md#models-and-checkpoints) · [Run guide](docs/RUNNING.md) · [Follow-up experiments](docs/FOLLOWUP.md)

## Sources and credits

The real-image source is iNaturalist. The experiment manifest records group IDs and splits. Per-photo attribution and license records are needed to verify redistribution rights. [iNaturalist terms](https://www.inaturalist.org/pages/terms)

The project originated in Yonsei University's Introduction to Artificial Intelligence course (CAS2250), Fall 2026. Team members are 정성윤 (lead), 유승민, 윤태웅, 김형준, and 김상범. [Technical report](docs/report.pdf) · [Presentation slides](docs/slides.pdf)
