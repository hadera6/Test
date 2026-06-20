# BioHealth Diagnostics — Benchmark Report

**Course:** MAI/IDL SS26 — Final Assignment  
**Author:** MG  
**Date:** June 2026  

---

## 1. Pipeline Overview

The pipeline trains three convolutional neural network architectures — AlexNet, VGG16 and ResNet18 — across five medical imaging datasets. All models are driven by a central `config.json` and trained end-to-end using the fixed and reconstructed codebase described in `AUDIT_LOG.md`.

All runs used the following base configuration:

| Parameter | Value |
|---|---|
| Epochs | 20 |
| Batch size | 64 |
| Learning rate | 0.001 |
| Dropout rate | 0.5 |
| Activation | ReLU |
| Optimiser | Adam |
| Loss | Weighted CrossEntropyLoss |

Class weights were computed per dataset using inverse frequency weighting to address class imbalance.

---

## 2. Benchmark Results

| Dataset | Model | Test Acc | Precision | Recall | F1 | Target | Status |
|---|---|---|---|---|---|---|---|
| cells | AlexNet | 85.76% | 0.8934 | 0.7922 | 0.7881 | ≥90% | ❌ |
| cells | VGG16 | 96.35% | 0.9657 | 0.9686 | 0.9665 | ≥90% | ✅ |
| cells | ResNet18 | 85.82% | 0.8627 | 0.8424 | 0.8029 | ≥90% | ❌ |
| chest | AlexNet | 88.78% | 0.9239 | 0.8504 | 0.8709 | ≥87% | ✅ |
| chest | VGG16 | 81.25% | 0.8846 | 0.7500 | 0.7681 | ≥87% | ❌ |
| chest | ResNet18 | 84.78% | 0.8936 | 0.7996 | 0.8200 | ≥87% | ❌ |
| lesions | AlexNet | 56.86% | 0.4876 | 0.3972 | 0.2889 | ≥67% | ❌ |
| lesions | VGG16 | 54.01% | 0.2301 | 0.3631 | 0.2433 | ≥67% | ❌ |
| lesions | ResNet18 | 62.24% | 0.4229 | 0.5612 | 0.4451 | ≥67% | ❌ |
| organs | AlexNet | 48.00% | 0.2733 | 0.4011 | 0.3052 | ≥40% | ✅ |
| organs | VGG16 | 42.00% | 0.3930 | 0.3770 | 0.2904 | ≥40% | ✅ |
| organs | ResNet18 | 49.50% | 0.4868 | 0.4185 | 0.3753 | ≥40% | ✅ |
| orgs | AlexNet | 86.98% | 0.8759 | 0.8588 | 0.8609 | ≥83% | ✅ |
| orgs | VGG16 | 90.41% | 0.8982 | 0.8959 | 0.8947 | ≥83% | ✅ |
| orgs | ResNet18 | 90.37% | 0.8925 | 0.8981 | 0.8915 | ≥83% | ✅ |

**Targets met: 9 / 15 runs**

---

## 3. Best Model per Dataset

| Dataset | Best Model | Test Acc | Notes |
|---|---|---|---|
| cells | VGG16 | 96.35% | Only model meeting target — AlexNet and ResNet18 both overfit |
| chest | AlexNet | 88.78% | Only model meeting target — VGG16 overfit severely |
| lesions | ResNet18 | 62.24% | Best of three but all below target — extreme class imbalance |
| organs | ResNet18 | 49.50% | Marginal winner — dataset too small for reliable learning |
| orgs | VGG16 | 90.41% | Marginally ahead of ResNet18 at 90.37% |

---

## 4. Overfitting Analysis

| Dataset | Model | Train Acc | Test Acc | Gap | Verdict |
|---|---|---|---|---|---|
| cells | AlexNet | 97.33% | 85.76% | 11.6% | mild overfit |
| cells | VGG16 | 97.20% | 96.35% | 0.9% | no overfit |
| cells | ResNet18 | 97.91% | 85.82% | 12.1% | mild overfit |
| chest | AlexNet | 99.07% | 88.78% | 10.3% | mild overfit |
| chest | VGG16 | 98.90% | 81.25% | 17.7% | clear overfit |
| chest | ResNet18 | 99.19% | 84.78% | 14.4% | overfit |
| lesions | AlexNet | 55.75% | 56.86% | 0% | underfit |
| lesions | VGG16 | 43.70% | 54.01% | 0% | underfit |
| lesions | ResNet18 | 61.24% | 62.24% | 0% | underfit |
| organs | AlexNet | 49.78% | 48.00% | 1.8% | underfit |
| organs | VGG16 | 36.67% | 42.00% | 0% | underfit |
| organs | ResNet18 | 64.22% | 49.50% | 14.7% | overfit |
| orgs | AlexNet | 97.73% | 86.98% | 10.8% | mild overfit |
| orgs | VGG16 | 95.73% | 90.41% | 5.3% | acceptable |
| orgs | ResNet18 | 99.45% | 90.37% | 9.1% | mild overfit |

---

## 5. Dataset-level Analysis

### cells — RGB, 8 classes
VGG16 achieved 96.35% with near-zero gap between train and test — the only model to fully converge. AlexNet and ResNet18 both overfit with gaps above 11%. The dataset size is sufficient but AlexNet and ResNet18 would benefit from 30 epochs and a reduced learning rate of 0.0005 to close the gap.

### chest — grayscale, 2 classes (binary)
All three models trained to near-perfect accuracy on the training set (>98%) but only AlexNet generalised well to test. VGG16 showed the most severe overfit at 17.7% gap despite the simplicity of the binary task. The chest dataset has class imbalance (class weight ratio 1.484:0.516) which the weighted loss partially addressed.

### lesions — RGB, 7 classes
This is the most challenging dataset. Class 5 constitutes approximately 67% of the training data. Despite inverse frequency class weights, all three models underfit. Training accuracy never exceeded 62% and test accuracy never exceeded 63%. The weighted loss reduced class bias but was not sufficient to overcome the extreme imbalance. All models are below the 67% spec target.

### organs — grayscale, 11 classes
Only 450 training samples for 11 classes — approximately 41 images per class. No model can learn robust features from this volume. Results above 40% nonetheless meet the spec target. ResNet18 at 49.5% is the best, suggesting its residual connections help with limited data. This dataset is addressed further by transfer learning in Task 3.

### orgs — grayscale, 11 classes
With 13,831 training samples the larger sibling of organs delivers strong results. All three models exceed the 83% target. ResNet18 achieves the highest training accuracy (99.45%) but VGG16 generalises slightly better to test (90.41% vs 90.37%).

---

## 6. Recommended Parameter Changes

### For cells — improve AlexNet and ResNet18

| Parameter | Current | Recommended | Reason |
|---|---|---|---|
| EPOCHS | 20 | 30 | Both models still improving at epoch 20 |
| LEARNING_RATE | 0.001 | 0.0005 | Finer convergence at later epochs |
| DROP_RATE | 0.5 | 0.3 | Gap is 11-12% not severe enough for heavy dropout |

### For chest — fix VGG16

| Parameter | Current | Recommended | Reason |
|---|---|---|---|
| DROP_RATE | 0.5 | 0.6 | 17.7% gap indicates too little regularisation |
| EPOCHS | 20 | 15 | Model overfits from around epoch 15 |

### For lesions — all models

| Parameter | Current | Recommended | Reason |
|---|---|---|---|
| EPOCHS | 20 | 40 | Models not converged — loss still decreasing |
| DROP_RATE | 0.5 | 0.3 | Models are underfitting — reduce regularisation |
| LEARNING_RATE | 0.001 | 0.0003 | Slower learning for complex 7-class imbalanced task |
| Loss | WeightedCE | Focal Loss | Focuses learning on hard minority examples |

---

## 7. Summary

The pipeline runs correctly end-to-end across all 15 dataset-model combinations. The most robust results are on cells (VGG16: 96.35%) and orgs (VGG16: 90.41%, ResNet18: 90.37%), both comfortably above their targets. The primary area requiring further work is the lesions dataset where extreme class imbalance limits all three models below the 67% target. The organs dataset meets its lower target of 40% across all models but benefits from transfer learning addressed in Task 3.

---

*Generated from benchmark.csv — MAI/IDL SS26 Final Assignment*
