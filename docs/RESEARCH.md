# Photo-culling prior art (researched 2026-12-16)

Stars/activity are from the GitHub search API on the research date. "(unverified)" marks claims I could not confirm from a primary source.

## 1. Open-source repos

**Near-duplicate grouping**
- [idealo/imagededup](https://github.com/idealo/imagededup): about 5.7k stars, Apache-2.0. Its last push was 2025-08, so it is slow-moving. It offers CNN embeddings (MobileNetV3) plus PHash, DHash, AHash and WHash, and it handles both exact and near duplicates.
- [JohannesBuchner/imagehash](https://github.com/JohannesBuchner/imagehash): the standard Python perceptual-hash library. Stars and license were not checked, because the API call was blocked.

**Photo culling / auto-selection** (all young projects)

| Repo | Stars | License | Notes |
|---|---|---|---|
| [ChrisChen667788/pixcull](https://github.com/ChrisChen667788/pixcull) | 135 | MIT | Local-first culling with a 6-axis rubric and XMP output. Active. |
| [jamesphotography/SuperPicky](https://github.com/jamesphotography/SuperPicky) | 184 | AGPL-3.0 | Bird-photo culling. Active. |
| [kinyokun/sift](https://github.com/kinyokun/sift) | 42 | GPL-3.0 | Local culling for RAW/JPEG/HEIF with a compare view. Active. |
| [denyszorinets/picturesque](https://github.com/denyszorinets/picturesque) | 20 | GPL-3.0 | Groups bursts into series. |
| [Synapsr/Pelli-Instant](https://github.com/Synapsr/Pelli-Instant) | 28 | MIT | Flags blurry shots and closed eyes. |
| [zhijian-liu/auto-triage](https://github.com/zhijian-liu/auto-triage) | not checked | not checked | Keras reproduction of Chang 2016. |

Nothing open-source found combines grouping, a face-difference prompt and preference learning, so that combination looks like a gap.

## 2. Papers

- Chang et al., [Automatic Triage for a Photo Series](https://pixl.cs.princeton.edu/pubs/Chang_2016_ATF/index.php) (SIGGRAPH 2016): the closest prior art. It ships a dataset of 5,953 series (15,545 photos) with human picks. Use it as a benchmark for within-series ranking.
- Talebi & Milanfar, [NIMA](https://arxiv.org/abs/1709.05424) (2017/18): predicts a distribution of aesthetic or technical scores, which is a baseline scorer.
- Ke et al., [MUSIQ](https://arxiv.org/abs/2108.05997) (ICCV 2021): multi-scale transformer that works at native resolution, which suits blur and technical quality.
- Wang et al., [CLIP-IQA](https://arxiv.org/abs/2207.12396) (AAAI 2023): zero-shot quality and "look and feel" scoring with CLIP prompts.
- [LAION aesthetics](https://laion.ai/blog/laion-aesthetics/) and [improved-aesthetic-predictor](https://github.com/christophschuhmann/improved-aesthetic-predictor) (1.3k stars, Apache-2.0): a small head on CLIP embeddings. Cheap aesthetic prior.
- Soukupova & Cech, [Real-Time Eye Blink Detection using Facial Landmarks](https://vision.fe.uni-lj.si/cvww2016/proceedings/papers/05.pdf) (CVWW 2016): the eye aspect ratio (EAR) blink metric.
- Lee & Kim, [Image Aesthetic Assessment Based on Pairwise Comparison](https://openaccess.thecvf.com/content_ICCV_2019/papers/Lee_Image_Aesthetic_Assessment_Based_on_Pairwise_Comparison__A_Unified_ICCV_2019_paper.pdf) (ICCV 2019): a Siamese comparator that supports personalization from comparisons.
- Zhou et al., [Joint regression and learning from pairwise rankings for personalized IAA](https://link.springer.com/doi/10.1007/s41095-021-0207-y) (Computational Visual Media 2021): fine-tunes a generic model on a user's few ranked pairs with a hinge loss, which maps directly onto "learn from the user's picks".
- Kim et al., [Learning Personalized Photographic Style from Pairwise User Preferences](https://cvpr.thecvf.com/virtual/2026/poster/38681) (CVPR 2026): pairwise-preference personalization. Only the poster page was seen; I did not read the paper.
- Ren et al. 2017 "Personalized Image Aesthetics" (ICCV; a user-specific offset on a generic score): I found it only in search summaries and have no link, so it is (unverified).

## 3. Libraries and licenses

| Library | License | Commercial note |
|---|---|---|
| [pyiqa / IQA-PyTorch](https://github.com/chaofengc/IQA-PyTorch) (on [PyPI](https://pypi.org/project/pyiqa/)) | NTU S-Lab License plus CC BY-NC-SA 4.0, per PyPI and search summaries | **Non-commercial.** The repo LICENSE needs a manual check. It also bundles many models with their own licenses. |
| [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) | Apache-2.0 (the PyPI `mediapipe` package) | Fine. Gives 52 blendshapes, including eyeBlink* and mouthSmile*. |
| [InsightFace](https://github.com/deepinsight/insightface) | Code is MIT-style per its README (unverified; GitHub reports no license) | **Pretrained models are non-commercial research only** (README wording, unverified). Use licensed models or alternatives for a product. |
| [open_clip](https://github.com/mlfoundations/open_clip) | MIT code (per PyPI) | Weights vary by checkpoint, so check each model card. |
| [DINOv2](https://github.com/facebookresearch/dinov2) ([paper](https://arxiv.org/abs/2304.07193)) | Apache-2.0 | Fine, and a good embedding for near-duplicate grouping. |
| imagededup | Apache-2.0 | Fine. |

## 4. Commercial references

- [Aftershoot](https://aftershoot.com): "learns how you cull", duplicate grouping that separates true duplicates from creative variations, a Survey Mode to compare duplicates, and AI editing trained on your style.
- [FilterPixel](https://filterpixel.com): a Survey Mode that groups similar images and shows micro-differences, plus a site claim that it "learns your preferences as you use it".
- [Narrative Select](https://narrative.so/select): scene grouping with ranking, and per-face open/closed/blinking/looking-down and focus assessments with a Close-Ups panel for comparing faces.
- [Excire](https://www.excire.com): its AI culling features were not verified; the page text was not usable. Treat it as (unverified).

## Takeaways
- Pipeline: embedding-based grouping (DINOv2 or CLIP, with pHash as a prefilter), then per-image technical and aesthetic scores, then face features (blendshapes and EAR) for portraits.
- For learning, use pairwise or ranking losses on a frozen embedding with a light per-user head.
- Licensing: avoid pyiqa weights and InsightFace models in anything commercial. Prefer MediaPipe, open_clip with permissive weights, and DINOv2.
