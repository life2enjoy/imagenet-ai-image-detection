# What Do ImageNet-Pretrained Models See in AI-Generated Images?

**English** · [한국어](README.ko.md)

Yonsei University · Introduction to Artificial Intelligence (CAS2250) · Team 5 · Fall 2026

Frozen ImageNet-pretrained backbones with a single linear classifier distinguished real animal photographs from AI-generated images with **0.980–0.997 AUROC**. Random-initialization controls showed how much pretraining mattered. Patch shuffling, Gaussian blur, and occlusion tests pointed to **local textures on a scale of roughly 8–32 pixels**, distributed across the image.

<p align="center"><img src="docs/figures/fig1_pairs.jpg" width="760" alt="One real animal photograph and three images generated from its caption by Stable Diffusion v1.4, SDXL, and FLUX"></p>
<p align="center"><sub>One real photograph and three images generated from the same caption, shown as 224 × 224 center crops used as model inputs.</sub></p>

[Final report (PDF)](docs/report.pdf) · [Presentation slides (PDF)](docs/slides.pdf)

## Key results

| Question | Experiment | Result |
| --- | --- | --- |
| Can general-purpose features detect generated images? | Linear probes on nine frozen backbones | All six ImageNet models reached **0.980–0.997 AUROC**, close to DRCT, a dedicated detector (0.999). |
| How much does pretraining contribute? | Train the same linear heads on frozen, randomly initialized backbones | AUROC fell to **0.65–0.83** for five architectures and to **0.500** for EfficientNet-B0. |
| What cues support detection? | Shuffle patches and apply Gaussian blur | At 32 px, detection retained **0.92** of its above-chance performance and animal classification retained **0.54**. Detection retention fell to **0.17** at 8 px. |
| Where are those cues? | Occlusion maps before and after patch shuffling | Detection was sensitive to regions across the image, including the background. |

## Research question

In the first phase, we trained linear classifiers on six frozen ImageNet backbones to identify eight animal species. Test accuracy ranged from 95.9% to 98.9% across the six models.

In the second phase, we asked whether the same features could distinguish real photographs from generated images. We compared ImageNet features with features from dedicated detectors and CLIP, then tested three candidate cues by disrupting global shape, local texture, and fine pixel-level detail.

## Dataset

| Item | Details |
| --- | --- |
| Real images | iNaturalist photographs of eight animal classes: dog, cat, deer, fox, bear, rabbit, squirrel, and wolf |
| Generators | Stable Diffusion v1.4, SDXL 1.0 Base, and FLUX.1-schnell |
| Caption matching | Each real photograph was described using the animal's color, pose, viewpoint, framing, indoor or outdoor setting, and background. All three generators received that caption. |
| Size | **742 matched groups and 2,968 images.** Each group contains one real photograph and one image from each generator. We allowed up to five regeneration attempts for images that failed quality checks and excluded 30 groups across all four sources. |
| Preprocessing | We matched each generated image to its real counterpart's resolution, JPEG quality, and chroma subsampling, stripped metadata, resized the shorter side to 256 px, and saved 224 × 224 center crops as lossless PNGs. |
| Splits | **518 training, 114 validation, and 110 test groups.** Each group stayed in a single split. The test split contained 440 images, including 110 real and 330 generated images. |

Caption matching reduced content differences that a classifier could use as shortcuts. A logistic regression baseline using file-level features such as size, resolution, and JPEG quantization reached 0.692 AUROC.

## Method

- **Linear probing.** We froze each backbone and trained the same `Linear(D, 2)` head using a common training protocol.
- **Backbones.** We compared six ImageNet classifiers (ResNet-18, ResNet-50, EfficientNet-B0, ConvNeXt-T, ViT-B/16, and Swin-T), two dedicated detectors (DRCT with a ConvNeXt-Base backbone trained on Stable Diffusion v1.4 images and SDXL Detector with a ResNet-50 backbone trained on SDXL images), and the CLIP ViT-L/14 image encoder.
- **Training.** Adam with a learning rate of 1e-3, batch size 32, and 30 epochs. We used random resized crops and horizontal flips and repeated each experiment with seeds 42–46.
- **Model selection.** We selected the epoch and classification threshold by validation macro F1, then applied that threshold to the test set.
- **Evaluation.** We report mean AUROC across five seeds and 95% confidence intervals from 2,000 bootstrap resamples of matched groups, stratified by animal class. Additional metrics include average precision, accuracy, macro F1, and error rates in both directions.

## Experiments

### 1. Real versus generated image detection

<p align="center"><img src="docs/figures/fig4_auroc.png" width="680" alt="Test AUROC by backbone"></p>

All six ImageNet backbones scored at least 0.980 AUROC. DRCT scored 0.999, and SDXL Detector scored 0.867.

### 2. Contribution of ImageNet pretraining

We froze randomly initialized versions of the same architectures and trained identical linear heads. ConvNeXt-T scored 0.65 AUROC with random weights and 0.995 with ImageNet weights. ViT-B/16 scored 0.83 and 0.982, respectively. EfficientNet-B0's randomly initialized features collapsed and yielded 0.500 AUROC.

<p align="center"><img src="docs/figures/fig6_random_init.png" width="560" alt="Detection AUROC with ImageNet and randomly initialized weights"></p>

### 3. Sensitivity to patch scale and blur

**Patch shuffling.** We divided test images into patches ranging from 112 × 112 px down to individual pixels and shuffled their positions. We compared detection and animal classification using normalized performance retention, with 1 for unmodified images and 0 for chance. At 32 px, shuffling broke up the animal's outline and detection retention was 0.92. At 8 px, detection retention dropped to 0.17. Detection performance at 32 px persisted after blurring patch boundaries, which controlled for seams introduced by shuffling.

<p align="center"><img src="docs/figures/fig7_patch_shuffle.png" width="560" alt="Detection and animal classification performance retention by patch size"></p>

**Gaussian blur.** The ImageNet models retained 0.87–0.93 AUROC under strong blur (σ = 4), suggesting that detection also uses cues that survive the removal of fine detail. For SDXL Detector, the rate of real photographs flagged as AI-generated rose from 41% to 95% at σ = 2.

<p align="center"><img src="docs/figures/fig10_blur.png" width="560" alt="Detector performance under Gaussian blur"></p>

### 4. Spatial distribution of detection cues

We generated logit-based occlusion maps for 96 images using a 32 × 32 window with a stride of 16 px. Animal classification was sensitive to heads and torsos. Detection was also sensitive to backgrounds such as walls and floors.

After mapping shuffled patches back to their original coordinates, overlap between the most important patches decreased from 46.8% at 112 px to 24.1% at 32 px and 21.3% at 16 px, approaching the roughly 20% chance level. Detection still retained 0.92 of its above-chance performance at 32 px, consistent with cues distributed across multiple regions.

<p align="center"><img src="docs/figures/fig12_occlusion.png" width="560" alt="Example occlusion maps for animal classification and generated-image detection"></p>

## Limitations

- The study covered three image generators and 224 × 224 model inputs.
- The test split comprised 440 images. Differences among the top-scoring models were within the confidence intervals.
- Real images underwent two rounds of JPEG compression and generated images underwent one. The real photographs also came from a single source. Compression history and source-specific cues could contribute to detection.
- The experiments indicate a spatial scale for the cues. Identifying the specific texture statistics remains an open question.

## Implementation and reproduction

The repository includes data preparation, training, evaluation, attribution, statistical tests, and reporting. It contains about 6,000 lines of Python including tests, with 53 unit and integration tests and a PyTorch 2.3.1 CPU compatibility check in GitHub Actions.

- **Data integrity.** Split by matched group, detect duplicate pixel and file hashes across splits, and verify prepared images and the experiment protocol against SHA-256 checksums. Evaluation requires the original sample IDs and data.
- **Reproducibility.** Record seeds, library versions, hardware, and initial weight hashes in `provenance.json`. Re-evaluate saved checkpoints and compare their outputs with prediction CSVs.
- **Statistical analysis.** Use matched-group bootstrap resampling stratified by animal class, exact McNemar tests, and Holm correction.
- **Attribution.** Generate occlusion maps using channel-mean and blurred replacements, compute Grad-CAM, and compare removing high-attribution regions with 100 random removals.

| Path | Contents |
| --- | --- |
| `ai_detection/` | Data preparation, detector training and evaluation, attribution, statistics, and follow-up experiments |
| `animal_training/` | Animal classification trainer, metrics, checkpointing, and reports across seeds |
| `team_backbones/` | Adapters for the six ImageNet backbones |
| `configs/` | Detection configurations and fixed permutations for follow-up experiments |
| `dataset/` | 2,968 images, the dataset manifest, and quality audit records |
| `prepared/` | Fixed 224 × 224 PNG inputs used in the experiments |
| `tests/` and `docs/` | Unit and integration tests, figures, reports, and run guides |

### Quick start

```bash
git clone https://github.com/life2enjoy/ai-intro-cv1.git
cd ai-intro-cv1
python -m pip install -r requirements-detection-models.txt   # Python 3.10–3.11, PyTorch 2.3.1
python -m unittest discover -s tests -v

python -m ai_detection inspect --manifest dataset/manifest.csv
python -m ai_detection train   --config configs/detection/all_models.json --output runs/first
python -m ai_detection compare --run-dir runs/first --output comparison/first
```

See the [run guide](docs/RUNNING.md) and the [follow-up experiment guide](docs/FOLLOWUP.md) for the full nine-model, five-seed workflow and follow-up experiments. Download the DRCT and SDXL Detector checkpoints separately using the [model and checkpoint instructions](docs/DETECTION.md#models-and-checkpoints).

## First phase: eight-class animal classification

The first-phase experiment classified 1,046 animal images using the same six ImageNet backbones. The original code is available at the [`v1-animal-classification` tag](https://github.com/life2enjoy/ai-intro-cv1/tree/v1-animal-classification), with details in the [archived training guide](docs/LEGACY_ANIMAL_TRAINING.md).

| ResNet-18 | ResNet-50 | EfficientNet-B0 | ConvNeXt-T | ViT-B/16 | Swin-T |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 96.1% | 97.1% | 95.9% | 98.9% | 96.8% | 98.4% |

<sub>Test accuracy averaged across 10 runs.</sub>

## Team

정성윤 (team lead) · 유승민 · 윤태웅 · 김형준 · 김상범

## Data and model sources

- **Real photographs.** Copyright belongs to the original photographers. The images were used for research and education. [iNaturalist](https://www.inaturalist.org/)
- **Image generators.** [Stable Diffusion v1.4](https://huggingface.co/CompVis/stable-diffusion-v1-4) · [SDXL 1.0 Base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) · [FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell)
- **Comparison models.** [DRCT](https://github.com/beibuwandeluori/DRCT) · [SDXL Detector](https://huggingface.co/ash12321/sdxl-detector-resnet50) · [CLIP](https://github.com/openai/CLIP)
