# Waste Intelligence
## Waste Sorting & Recycling Quality Controller

Deep Learning PBL — Project 07 | Circular Economy

A Java/DJL deep-learning prototype for analysing mixed waste, detecting materials, estimating composition, purity and contamination, and supporting recycling-quality decisions.

## Classes
PLASTIC, METAL, GLASS, PAPER_CARDBOARD, NON_TARGET

## Dataset Card
- Dataset: TACO — Trash Annotations in Context
- Prepared dataset: 1,500 images
- Five material classes
- Folds 0–2: training
- Fold 3: validation/development
- Fold 4: final held-out test
- Fold 4 was not used for post-test tuning.
- Processing includes class mapping, orientation handling, classification crops, bounding boxes, polygon labels and augmentation.

## Deep Learning Components
- Java neural-network foundations: neurons, MLP, backpropagation, gradient checking, optimizers, tensors/SVD and learning rules
- CNN baseline
- Balanced CNN experiment
- ResNet-18 transfer learning
- YOLO object detection
- YOLO11n instance segmentation
- LSTM temporal stream monitor
- VAE with 2D latent-space visualization
- JavaFX recycling-quality application

## Final Metrics
- CNN baseline: Accuracy 0.5474, Macro-F1 0.3387
- Balanced CNN: Accuracy 0.3887, Macro-F1 0.3270
- ResNet-18 Fold 4: Accuracy 0.4995, Macro-F1 0.3805
- YOLO Fold 4: mAP@0.50 0.1014, 3.79 FPS
- Segmentation Fold 4: Mean IoU 0.0327, Dice 0.0491, 4.89 FPS
- LSTM simulated validation: MAE 0.0417, RMSE 0.0531
- VAE validation reconstruction MSE: 0.045259

Authoritative results: `results/FINAL_METRICS.md`

Failure analysis: `results/FAILURE_ANALYSIS.md`

## Build and Run

Build/test:

    mvn clean test

Launch GUI:

    mvn javafx:run

The GUI accepts a waste image and displays detected materials, bounding boxes, material composition, predicted purity, contamination, processing time and recycling-quality decision.

## Model Card / Limitations
The final models are research-prototype quality. Important limitations include class imbalance, weak Glass and Non-Target detection, weak segmentation generalization, clutter/occlusion, transparent materials and limited training data.

The LSTM uses deterministic simulated temporal data because TACO contains static images. Its metrics are not real conveyor-stream performance.

Purity represents predicted detected-material composition, not laboratory-measured physical or chemical purity.

## Disclosure
ResNet-18 and YOLO models use pretrained starting weights. YOLO fine-tuning and TorchScript export used Ultralytics tooling. The permanent project uses Java, Maven and DJL for application integration and evaluation.

AI assistance was used for code drafting, debugging, explanation and project organisation. Final reported results come from executed project outputs and saved evaluation evidence.

## Responsible Use
This prototype should not be used alone for hazardous-waste identification, certified purity measurement, safety-critical decisions or autonomous industrial sorting.

Prototype / decision-support deployment: GO.

Autonomous industrial deployment in the current state: NO-GO.
