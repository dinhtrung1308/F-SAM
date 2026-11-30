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


## H3: robustness to unseen image corruptions

See [H3_README.md](H3_README.md) for the fixed CIFAR-100-C protocol, matched
training commands, checkpoint-pair manifest, and evaluation guide.
[H3_REPORT.md](H3_REPORT.md) contains the hypothesis and report template.
Run `python evaluate_h3.py --help` for options. The new benchmark study is pending.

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
