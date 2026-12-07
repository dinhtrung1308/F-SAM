# Reproduction at 30 and 100 epochs (CIFAR-100, ResNet-18)

Final-epoch test accuracy (%) of SGD, SAM and F-SAM on CIFAR-100 with ResNet-18,
trained from scratch for 30 and for 100 epochs. One run per setting (seed 1, the
default in `train.py`).

| Optimizer | 30 epochs | 100 epochs |
|---|---|---|
| SGD | 74.19 | 77.10 |
| SAM | 71.52 | 79.74 |
| F-SAM | 73.02 | 79.94 |

## Settings

Batch size 128, initial learning rate 0.05 with a cosine schedule, momentum 0.9,
random crop, horizontal flip and Cutout. Weight decay is 0.0005 for SGD and 0.001
for SAM and F-SAM. SAM and F-SAM use rho = 0.2, and F-SAM uses sigma = 1 and
lambda = 0.6.

## Logs

| Optimizer | Epochs | Log |
|---|---|---|
| SGD | 30 | `results/SGD/CIFAR100/resnet18/SGD_cutout_lr0.05_30_resnet18_bz128_wd0.0005_CIFAR100_cosine_seed1/log` |
| SGD | 100 | `results/SGD/CIFAR100/resnet18/SGD_cutout_lr0.05_100_resnet18_bz128_wd0.0005_CIFAR100_cosine_seed1/log` |
| SAM | 30 | `results/SAM/CIFAR100/resnet18/SAM_cutout_0.2_30_resnet18_bz128_wd0.001_CIFAR100_cosine_seed1/log` |
| SAM | 100 | `results/SAM/CIFAR100/resnet18/SAM_cutout_0.2_100_resnet18_bz128_wd0.001_CIFAR100_cosine_seed1/log` |
| F-SAM | 30 | `results/FriendlySAM/CIFAR100/resnet18/FriendlySAM_cutout_0.2_1_0.6_30_resnet18_bz128_wd0.001_CIFAR100_cosine_seed1/log` |
| F-SAM | 100 | `results/FriendlySAM/CIFAR100/resnet18/FriendlySAM_cutout_0.2_1_0.6_100_resnet18_bz128_wd0.001_CIFAR100_cosine_seed1/log` |

## Reading the numbers

Each log ends with a `test err:` list with one value per epoch. The accuracy in the
table is `(1 - last value) * 100`.

Seed 1 of the 30-epoch SAM and F-SAM runs is also the seed-1 pair used in H4 (see
[H4_README.md](H4_README.md)).
