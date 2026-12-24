# 🔐 SecurePoL-WM  
**Enhancing Security of Proof-of-Learning (PoL) Against Spoofing Attacks via Model Watermarking**

## Papers

This repository is the reference implementation of:

- **SecurePoL: Integration of Watermarking With Proof-of-Learning to Enhance Security Against Spoofing Attacks.** O. Ural, K. Yoshigoe. *IEEE Access*, vol. 13, pp. 213067–213091, 2025. DOI: [10.1109/ACCESS.2025.3642198](https://doi.org/10.1109/ACCESS.2025.3642198) (open access)
- **Enhancing Security of Proof-of-Learning Against Spoofing Attacks Using Feature-Based Model Watermarking.** O. Ural, K. Yoshigoe. *IEEE Access*, vol. 12, pp. 169567–169591, 2024. DOI: [10.1109/ACCESS.2024.3489776](https://doi.org/10.1109/ACCESS.2024.3489776)
- **Enhancing Proof-of-Learning Security Against Spoofing Attacks Using Model Watermarking.** O. Ural. Ph.D. dissertation, Embry-Riddle Aeronautical University, 2025. [commons.erau.edu/edt/905](https://commons.erau.edu/edt/905/)

## How to cite

If you use this code, please cite the SecurePoL paper above. Citation metadata is in [`CITATION.cff`](CITATION.cff), so GitHub's **"Cite this repository"** button gives APA and BibTeX directly; the BibTeX entries are also in [Cite & license](#cite--license) below.

Released under the [MIT License](LICENSE).

[![Python](https://img.shields.io/badge/python->=3.9-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2.x-EE4C2C?logo=pytorch)](https://pytorch.org/)

> **TL;DR** This repo adds three watermark schemes—**feature-based**, **parameter-perturbation**, and **non-intrusive auxiliary head**—on top of Proof-of-Learning.  
> In the paper's CIFAR-10 / ResNet-20 evaluation, this raises the cost of blindfold Top-Q and infinitesimal-update spoofing attacks. Accuracy changes by 0.00 to 0.58 percentage points and training takes 0.6% to 17.3% longer.  
> Includes a strict verifier, spoofing attack harness, and full 100-epoch CIFAR-10 benchmarks (ResNet-20).

---

## Table of Contents
1. [Why another PoL repo?](#why-another-pol-repo)
2. [Key results](#key-results)
3. [Repo layout](#repo-layout)
4. [Quick start](#quick-start)
5. [Training](#training-with-watermarks)
6. [Verification](#verification)
7. [Hyper-parameter sweeps](#hyper-parameter-sweeps)
8. [Spoofing attack sandbox](#spoofing-attack-sandbox)
9. [Reproducing dissertation figures](#reproduce-dissertation-figures)
10. [Cite & license](#cite--license)

---

## Why another PoL repo?  
PoL logs checkpoints to prove a model was really trained, but **attackers can still forge logs** cheaply.  
Here a forged log must also carry a hidden watermark, so an attacker has to satisfy the watermark check **and** the trajectory check:

| Watermark | Embedding strategy | Verifier access | Training time | Accuracy change |
|-----------|--------------------|-----------------|---------:|--------------:|
| **Feature-based** | Sparse activation mask in `layer1` | Trigger queries (black-box) | +17.3% | 0.00 pp |
| **Non-intrusive** | Dormant auxiliary head (128-dim) | Trigger responses (mixed) | +10.7% | −0.03 pp |
| **Param-perturbation** | Minimal weight shifts in final FC layer | Weight inspection (white-box) | +0.6% | −0.58 pp |

*(CIFAR-10, ResNet-20, 100 epochs, relative to the baseline run in [Key results](#key-results); pp = percentage points.)*

---

## Key results

| Method | WM Params | λ | Val Accuracy | Val Loss | PoL Verification | WM Verification | Runtime* |
|--------|-----------|---|--------------|----------|------------------|-----------------|----------|
| Baseline | – | – | **83.19 %** | 0.7933 | ✓ | – | 2686 s |
| Feature-based | k=200 | 0.01 | **83.19 %** | 0.7933 | ✓ | ✓ | 3150 s |
| Non-intrusive | size=128, k=1 | 0.03 | **83.16 %** | 0.7962 | ✓ | ✓ | 2973 s |
| Param-perturb. | 2 params (fc-only), Δ=5e-6, k=200  | 0.005 | **82.61 %** | 0.7383 | ✓ | ✓ | 2702 s |

\*Runs on a T4 GPU. Checkpoints and logs are not included in the repository; training writes them to `--model-dir`.

---
## Repo layout
```
PoL/                core trainer + verifier  
└── watermark_utils.py  
spoof_cifar/        CIFAR-10/100 spoofing attacks (Zhang et al.)  
spoof_imagenet/     ImageNet-subset spoofing demo (Zhang et al.)  
*.ipynb             notebooks for each scheme and for the dissertation figures  
logs/               TensorBoard runs *(git-ignored)*  
proof/              empty; put your own PoL runs here  
```

---

## Quick-start

1. **Open a GPU notebook**  
   *Runtime ▸ Change runtime type ▸ GPU*

2. **Clone & install**
   ```python
   !git clone https://github.com/ozgurural/SecurePoL-with-Watermarking.git
   %cd SecurePoL-with-Watermarking
   !pip install torch torchvision numpy scipy tqdm tensorboard
   ```

3. **(Optional) mount Google Drive** – keeps checkpoints & logs
   ```python
   from google.colab import drive; drive.mount('/content/drive')
   ```

4. **Baseline 100-epoch run (no watermark)**
   ```python
   !python PoL/train.py --dataset CIFAR10 --model resnet20 \
       --epochs 100 --save-freq 100 --lr 0.1 \
       --watermark-method none \
       --model-dir /content/drive/MyDrive/proof/CIFAR10_Run
   ```

### TensorBoard in Colab
```python
%load_ext tensorboard
%tensorboard --logdir logs
```

---

## Training with watermarks
```python
!python PoL/train.py \
  --dataset CIFAR10 --model resnet20 --epochs 100 --save-freq 100 \
  --lr 0.1 \
  --watermark-method feature_based \
  --lambda-wm 0.01 --k 200 --watermark-key secret_key \
  --model-dir /content/drive/MyDrive/proof/CIFAR10_feature_based \
  --log-tb --log-dir logs/FB
```
`--watermark-method` takes `none`, `feature_based`, `parameter_perturbation` or `non_intrusive`.

| Scheme | Useful flags | Example |
|--------|--------------|---------|
| **Parameter-perturbation (PP)** | `--num-parameters`<br>`--perturbation-strength` | `--num-parameters 100 --perturbation-strength 5e-6` |
| **Non-intrusive (NI)** | `--watermark-size`<br>`--tolerance-wm` | `--watermark-size 128 --tolerance-wm 1.0` |
| **Randomised embed** | `--randomize` |  |

_All flags_: `python PoL/train.py --help`

---

## Verification
```python
!python PoL/verify.py \
  --model-dir /content/drive/MyDrive/proof/CIFAR10_feature_based \
  --dataset CIFAR10 --model resnet20 \
  --dist 1 2 inf cos --delta 100000 1000 10 1 \
  --watermark-method feature_based \
  --watermark-path /content/drive/MyDrive/proof/CIFAR10_feature_based/model_with_feature_based_watermark.pth
#   Top-q sampling → add  --q 10
#   Full replay     → omit --q
```

---

## Hyper-parameter sweeps

| Sweep depth | Grid | Runs | ≈ GPU-h* |
|-------------|------|-----:|--------:|
| Quick sanity | Latin-hypercube (6 pts) | 6 | 4 |
| Reduced PP   | λ = 0.03; params × Δ = 3 × 3 | 9 | 7 |

\*Timing based on a Colab T4 VM (~0.75× V100).

Run `PoL/train.py` once per grid point with the flags above *(see dissertation § 4.6 for the full method)*.

---

## Spoofing-attack sandbox
The code in `spoof_cifar/` and `spoof_imagenet/` is the work of Zhang et al., copied unchanged from [their repository](https://github.com/zju-abclab/Adversarial-examples-for-Proof-of-Learning) for the paper ["Adversarial Examples" for Proof-of-Learning](https://arxiv.org/abs/2108.09454) (IEEE S&P 2022).

```python
!python spoof_cifar/attack.py \
  --attack 1 --dataset CIFAR10 --model resnet20 \
  --t 500 --verify 1          # Attacks 1–3 = Zhang et al.
```
ImageNet-subset demo:
```python
!python spoof_imagenet/spoof_attack3_imagenet.py --t 300 --verify 1
```

---

## Reproduce dissertation figures
```python
!jupyter nbconvert --to html --execute pol_with_feature_based_watermark.ipynb
```
`Final_Automated_Figure_Generation_from_TensorBoard_Logs_(Dissertation_Ready).ipynb` draws the figures from TensorBoard logs, so run the training first.

---

## Cite & license
If you use this code, please cite the SecurePoL paper it implements:

```bibtex
@article{ural2025securepol,
  author  = {Ural, Ozgur and Yoshigoe, Kenji},
  title   = {SecurePoL: Integration of Watermarking With Proof-of-Learning to Enhance Security Against Spoofing Attacks},
  journal = {IEEE Access},
  year    = {2025},
  volume  = {13},
  pages   = {213067--213091},
  doi     = {10.1109/ACCESS.2025.3642198}
}
```

- Paper (open access): https://doi.org/10.1109/ACCESS.2025.3642198
- Summary, measured results and BibTeX: https://ozgurural.github.io/publication/2025-secureproofoflearning
- Ph.D. dissertation: https://commons.erau.edu/edt/905/
- License: [MIT](LICENSE) for my own code. The Zhang et al. code in `spoof_cifar/` and `spoof_imagenet/` remains theirs; their repository states no license.

The feature-based scheme was first published in:

```bibtex
@ARTICLE{10741282,
  author={Ural, Ozgur and Yoshigoe, Kenji},
  journal={IEEE Access}, 
  title={Enhancing Security of Proof-of-Learning Against Spoofing Attacks Using Feature-Based Model Watermarking}, 
  year={2024},
  volume={12},
  number={},
  pages={169567-169591},
  keywords={Watermarking;Computational modeling;Training;Data models;Cryptography;Adaptation models;Computational efficiency;Training data;Analytical models;Robustness;Authentication;Machine learning;Proof-of-learning;model watermarking;machine learning security;spoofing attack countermeasures;dual-layered verification;model authenticity;intellectual property protection in ML;computational effort authentication;security enhancements in machine learning;watermark robustness;model integrity verification},
  doi={10.1109/ACCESS.2024.3489776}}
```

<br>

*Open an issue or PR if you hit a snag – happy hacking 🚀*
