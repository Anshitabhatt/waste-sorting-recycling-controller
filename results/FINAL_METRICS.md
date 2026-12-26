# Waste Sorting & Recycling Quality Controller
## Final Authoritative Metrics

These are the frozen results used for the final presentation, report and viva.
Fold 4 results are final held-out results and were not used for subsequent model tuning.

## 1. Classification

| Model | Evaluation | Accuracy | Macro-F1 |
|---|---|---:|---:|
| CNN Baseline | Fold 3 validation | 0.5474 | 0.3387 |
| Balanced CNN | Fold 3 validation | 0.3887 | 0.3270 |
| ResNet-18 | Fold 4 final held-out test | 0.4995 | 0.3805 |

### ResNet-18 Fold-4 per-class results

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Plastic | 0.5076 | 0.6917 | 0.5855 |
| Metal | 0.3289 | 0.1984 | 0.2475 |
| Glass | 0.4423 | 0.3966 | 0.4182 |
| Paper/Cardboard | 0.1500 | 0.0667 | 0.0923 |
| Non-Target | 0.5941 | 0.5279 | 0.5590 |

## 2. YOLO Object Detection

Evaluation: Fold 4 final held-out test

- Test images: 300
- Test objects: 965
- mAP@0.50: 0.101361
- Average Java inference: 264.17 ms/image
- Approximate Java throughput: 3.79 FPS

| Class | TP | FP | FN | AP@0.50 |
|---|---:|---:|---:|---:|
| Plastic | 170 | 213 | 216 | 0.277741 |
| Metal | 15 | 25 | 111 | 0.091270 |
| Glass | 1 | 0 | 57 | 0.019802 |
| Paper/Cardboard | 13 | 6 | 77 | 0.117990 |
| Non-Target | 0 | 0 | 305 | 0.000000 |

## 3. Instance Segmentation

Evaluation: Fold 4 final held-out test

- Test images: 300
- Ground-truth objects: 965
- Mean mask IoU: 0.032745
- Mean Dice: 0.049112
- Average Java inference: 204.68 ms/image
- Approximate Java throughput: 4.89 FPS

| Class | GT | Matched | Mean IoU | Mean Dice |
|---|---:|---:|---:|---:|
| Plastic | 386 | 229 | 0.080329 | 0.119952 |
| Metal | 126 | 7 | 0.003662 | 0.006829 |
| Glass | 58 | 0 | 0.000000 | 0.000000 |
| Paper/Cardboard | 90 | 1 | 0.001453 | 0.002570 |
| Non-Target | 305 | 0 | 0.000000 | 0.000000 |

## 4. Recycling Quality Controller

The integrated JavaFX application uses frozen YOLO detections to estimate:

- material composition
- dominant material
- purity
- contamination
- recycling-quality status

Purity is the dominant predicted material's confidence-weighted detected-area share.
It is not laboratory-measured physical or chemical purity.

Application states:

- CLEAN: purity >= 90%
- MINOR_CONTAMINATION: purity >= 75% and < 90%
- CONTAMINATED: purity < 75%

## 5. LSTM Stream Monitor

Data source: deterministic simulated temporal waste stream.

- Sequence length: 5
- Features per step: 6
- Training samples: 800
- Validation samples: 200
- Hidden units: 32
- Epochs: 15
- Validation MAE: 0.0417
- Validation RMSE: 0.0531
- Mean absolute purity error: 4.17 percentage points

The LSTM result is a controlled temporal simulation and is not claimed as real conveyor-stream performance.

## 6. VAE / Generative Analysis

Development data only; Fold 4 was not used.

- Rare-category samples: 980
- Metal: 418
- Glass: 196
- Paper/Cardboard: 366
- Representation: 32 x 32 grayscale
- Latent dimensions: 2
- Training samples: 784
- Validation samples: 196
- Epochs: 20
- Final validation reconstruction MSE: 0.045259

Latent-space evidence:
`results/metrics/vae_latent_space.png`

## 7. Final System Status

The project contains:

- Java neural-network fundamentals
- CNN baseline and balancing experiment
- ResNet-18 classification
- YOLO object detection
- YOLO11n instance segmentation
- recycling purity/contamination analysis
- Java/DJL LSTM stream monitor
- Java/DJL VAE with 2D latent-space visualization
- integrated JavaFX application

The final vision models were not tuned after Fold-4 evaluation.
