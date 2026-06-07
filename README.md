# AI-Generated Image Detector (trained on GenImage)

A fusion-based detector that classifies an input image as **Real** or **AI-generated**.
The model combines a *semantic* branch and an *artifact* branch and adaptively fuses
them, following the **CO-SPY** framework (CVPR 2025), and is inspired by earlier
diffusion-image-detection work such as **DIRE** (ICCV 2023). The released weights are
trained on the **GenImage** benchmark (Stable Diffusion v1.4 subset).

<p align="center">
  <img src="https://img.shields.io/badge/python-3.9+-blue.svg" alt="python">
  <img src="https://img.shields.io/badge/PyTorch-CUDA-ee4c2c.svg" alt="pytorch">
  <img src="https://img.shields.io/badge/UI-Jupyter%20%7C%20Gradio-orange.svg" alt="ui">
</p>

---

## ✨ Overview

As generative models become more capable, telling apart real and synthetic images is
increasingly hard. A single feature space (pure semantic *or* pure artifact) tends to
generalize poorly: artifact-based detectors are fragile under JPEG compression, while
semantic-based detectors struggle on unseen generators.

This project follows the CO-SPY idea of using **two complementary feature branches**
and a learned **fusion head** that balances them per image:

- **Semantic branch** — high-level content cues (e.g., implausible structure/style).
- **Artifact branch** — low-level pixel / reconstruction artifacts.
- **Fusion head** — adaptively weights the two branches and outputs a single
  *AI-generated* probability.

The detector is wrapped in a lightweight GUI (`Aidetector.ipynb`) so you can upload an
image and get a prediction without writing any code.

> **References**
> - DIRE: *DIRE for Diffusion-Generated Image Detection*, ICCV 2023 — https://arxiv.org/abs/2303.09295
> - CO-SPY: *Combining Semantic and Pixel Features to Detect Synthetic Images by AI*, CVPR 2025 — https://arxiv.org/abs/2503.18286
> - GenImage benchmark: *GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image*, NeurIPS 2023 — https://arxiv.org/abs/2306.08571

---

## 📦 Repository structure

```
.
├── Aidetector.ipynb         # Jupyter GUI (upload an image → prediction)
├── app.py                   # (optional) Gradio web demo of the same detector
├── downloads.py             # downloads pretrained weights into ckpt/
├── environment.yml          # conda environment specification
├── detectors/
│   └── sd-v1_4.py           # CoSpyFusionDetector definition
├── ckpt/                    # (created by downloads.py)
│   └── sd-v1_4/genimage_training/
│       ├── semantic/best_model.pth
│       ├── artifact/best_model.pth
│       └── fusion/best_model.pth
└── assets/                  # example screenshots used in this README
```

---

## 🛠️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# 2. Create the conda environment
conda env create -f environment.yml

# 3. Activate it (use the env name defined at the top of environment.yml)
conda activate <env-name>
```

> **Requirements:** A CUDA-capable GPU is recommended. CPU inference works but is slow.
> See the [Notes](#-notes--troubleshooting) section about the hardcoded device.

---

## ⬇️ Download pretrained weights

The trained semantic / artifact / fusion checkpoints are **not** stored in the repo
(they are large). Download them with:

```bash
python downloads.py
```

This populates:

```
ckpt/sd-v1_4/genimage_training/semantic_weights.pth
ckpt/sd-v1_4/genimage_training/artifact_weights.pth
ckpt/sd-v1_4/genimage_training/fusion_weights.pth
```

If the download fails, check the printed URL/destination paths and make sure the
`ckpt/` directory is writable.

---

## 🚀 Usage

### Option A — Jupyter GUI (recommended)

```bash
jupyter notebook Aidetector.ipynb
```

1. Run all cells. The model loads once at startup.
2. Click **이미지 선택 (Select image)** and choose an image file.
3. Click **판별하기 (Detect)**.
4. The notebook shows a preview and the prediction:

```
Prediction: AI-generated
AI probability: 99.25%
------------------------------
AI-generated : 99.25%
Real         : 0.75%
```

---

## 🖼️ Examples

Below are sample predictions from the detector. (Replace the image paths with your own
screenshots in `assets/`.)

| Input | Content | Prediction | AI probability |
|-------|---------|------------|----------------|
| <img src="./assets/example01.png" width="200"> | Photo of a mosque | **Real** | 0.00% |
| <img src="./assets/example02.png" width="200"> | Photo of a monkey | **Real** | 11.44% |
| <img src="./assets/example03.png" width="200"> | Anime/chibi illustration | **AI-generated** | 99.70% |
| <img src="./assets/example04.png" width="200"> | Photo-style fruit image | **AI-generated** | 99.25% |

> The two real photographs are confidently classified as *Real*, while the stylized
> illustration and the synthetic-looking fruit image are flagged as *AI-generated*.
> Note that predictions reflect what the model learned from the GenImage (SD-v1.4)
> training distribution and are not ground truth — see limitations below.

---

## ⚠️ Notes & Troubleshooting

- **Device:** The current code hardcodes `DEVICE = "cuda:1"`. On a machine with a single
  GPU, change this to `"cuda:0"`; on a CPU-only machine it will fall back to `"cpu"`.
  Make sure the input tensor and the model are on the same device, otherwise you may hit
  a device-mismatch error.
- **`ipywidgets` not showing:** run `pip install ipywidgets` and restart the kernel.
- **Domain shift:** the detector is trained on the GenImage SD-v1.4 subset. Performance
  on images from very different generators, heavy post-processing, or unusual content
  may degrade. Treat the output as a probabilistic estimate, not a definitive verdict.

---

## 📚 Citation

If you use this detector, please cite the underlying works:

```bibtex
@inproceedings{Cheng_2025_CVPR,
  author    = {Cheng, Siyuan and Lyu, Lingjuan and Wang, Zhenting and Zhang, Xiangyu and Sehwag, Vikash},
  title     = {CO-SPY: Combining Semantic and Pixel Features to Detect Synthetic Images by AI},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2025},
  pages     = {13455-13465}
}

@article{wang2023dire,
  title   = {DIRE for Diffusion-Generated Image Detection},
  author  = {Wang, Zhendong and Bao, Jianmin and Zhou, Wengang and Wang, Weilun and Hu, Hezhen and Chen, Hong and Li, Houqiang},
  journal = {arXiv preprint arXiv:2303.09295},
  year    = {2023}
}

@article{zhu2023genimage,
  title   = {GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image},
  author  = {Zhu, Mingjian and Chen, Hanting and Yan, Qiangyu and Huang, Xudong and Lin, Guanyu and Li, Wei and Tu, Zhijun and Hu, Hailin and Hu, Jie and Wang, Yunhe},
  journal = {arXiv preprint arXiv:2306.08571},
  year    = {2023}
}
```

---

## 📄 License

Specify your license here (e.g., MIT). Note that pretrained weights and any third-party
code (CO-SPY, DIRE) are subject to their respective licenses.
