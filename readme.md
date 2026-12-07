# Friendly Sharpness-Aware Minimization

The code is the official implementation of our CVPR 2024 paper 
[Friendly Sharpness-Aware Minimization](https://arxiv.org/html/2403.12350v1).

## Introduction
In this work, we reveal that the full gradient component in SAM’s adversarial weight perturbation does not contribute to generalization and, in fact, has undesirable effects. We then propose an efficient variant to mitigate these effects and solely utilize batch-wise stochastic gradient noise for weight perturbation. It further enhances the generalization performance of SAM and provides a fresh understanding on SAM's practical success.

![Illustration of F-SAM](fsam.png)

## Dependencies

Create a Conda environment with Python 3.10 and install the dependencies:

```bash
conda create -n fsam python=3.10 pip -y
conda activate fsam
python -m pip install -r requirements.txt
```

`requirements.txt` includes the PyTorch CUDA 11.8 package index and limits
NumPy to version 1.x for compatibility with PyTorch 2.0.1.

## How to run

We show sample usages in `run.sh`:

```
bash run.sh
```


## H1: training from scratch on SVHN

See [H1_README.md](H1_README.md) for the hypothesis assessment, the distinction
from the paper's transfer-learning experiments, and manual training commands.
Run `DRY_RUN=1 bash run_h1.sh all` to preview SGD, SAM, and F-SAM on ResNet-18 and VGG16-BN (six configurations).
[H1_REPORT.md](H1_REPORT.md) reports the results when available. H2 remains the
separate WRN-28-10 perturbation-radius study.

## H2: robustness to perturbation radius

See [H2_README.md](H2_README.md) for the WRN-28-10 extension on CIFAR-100:
SAM/F-SAM at radii 0.2 and 0.4, with 200 epochs per configuration.
Run `DRY_RUN=1 bash run_h2.sh all` to preview four training runs.
Run `bash run_h2.sh all` to train, or `python evaluate_h2.py` to refresh
[H2_REPORT.md](H2_REPORT.md), figures and the radius-response conclusion.
The study uses `WideResNet28x10Standard`, which corrects the historical model's
group depth while retaining compatibility for older checkpoint users.

## H3: post-training directional weight sensitivity

[H3_REPORT.md](H3_REPORT.md) consolidates the hypothesis, ResNet-18/VGG16-BN
results, figures, checkpoint provenance and reproduction instructions.
Main data are under `reports/h3/`. Run `bash run_h3.sh report` to regenerate
the report from saved measurements without inference or training.

## H4: when does F-SAM help?

See [H4_README.md](H4_README.md) for the early-versus-late phase study (ResNet-18,
CIFAR-100, 30 epochs, four arms per seed). Run `python run_h4.py --dry-run` to
preview the commands, `python run_h4.py` to train, and `python evaluate_h4.py`
to refresh [H4_REPORT.md](H4_REPORT.md) and `reports/h4_phase/`.

## Contributors

- Dinh Trung Duong · <dduong3@binghamton.edu> · [dinhtrung1308](https://github.com/dinhtrung1308)
- Dilip Kumar Thirukonda Chandrasekaran · <dthirukondac@binghamton.edu> · [dilip-bing](https://github.com/dilip-bing)

## Citation
If you find this work helpful, please cite:
```
@inproceedings{li2024friendly,
  title={Friendly Sharpness-Aware Minimization},
  author={Li, Tao and Zhou, Pan and He, Zhengbao and Cheng, Xinwen and Huang, Xiaolin},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2024}
}
```
