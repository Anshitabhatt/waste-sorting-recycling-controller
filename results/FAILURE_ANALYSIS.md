# Waste Sorting & Recycling Quality Controller
## Final Failure Analysis, Limitations and Deployment Recommendation

This document records observed limitations of the frozen final models. Fold-4 results were not used for further model tuning.

## 1. Classification Findings

### CNN baseline
- Fold-3 accuracy: 0.5474
- Macro-F1: 0.3387
- Paper/Cardboard recall was 0.0000.
- The baseline favored stronger/more frequent classes.

### Balanced CNN
- Fold-3 accuracy: 0.3887
- Macro-F1: 0.3270.
- Balancing improved minority-class recall:
  - Glass recall: 0.2083 -> 0.4583
  - Paper/Cardboard recall: 0.0000 -> 0.5000
- However, overall accuracy and Macro-F1 decreased.

Conclusion:
Class balancing changed the precision-recall trade-off but did not produce a universally better classifier.

### ResNet-18 final Fold-4 test
- Accuracy: 0.4995
- Macro-F1: 0.3805
- Strongest F1:
  - Plastic: 0.5855
  - Non-Target: 0.5590
- Weakest F1:
  - Paper/Cardboard: 0.0923

A major confusion was Paper/Cardboard -> Plastic:
50 of 90 Paper/Cardboard samples were classified as Plastic.

## 2. Object Detection Failure Analysis

Final Fold-4 mAP@0.50: 0.1014.

Per-class AP@0.50:
- Plastic: 0.2777
- Paper/Cardboard: 0.1180
- Metal: 0.0913
- Glass: 0.0198
- Non-Target: 0.0000

Glass was especially difficult:
- Ground-truth Glass objects: 58
- True positives: 1
- False negatives: 57

Non-Target was also a major weakness:
- Ground-truth objects: 305
- True positives: 0

Therefore a visually apparent Glass or Non-Target object can be missed by the GUI even when a human observer recognizes it.

This is an observed model limitation, not a GUI calculation error.

Likely contributing factors include:
- severe class imbalance
- limited training data
- high intra-class visual variation
- small and partially occluded objects
- cluttered waste scenes
- limited 10-epoch CPU training budget
- domain variation between waste images

## 3. Segmentation Failure Analysis

Final Fold-4:
- Mean mask IoU: 0.0327
- Mean Dice: 0.0491

Matched objects:
- Plastic: 229 / 386
- Metal: 7 / 126
- Glass: 0 / 58
- Paper/Cardboard: 1 / 90
- Non-Target: 0 / 305

The segmentation model therefore generalizes poorly to several minority/heterogeneous categories.

Plastic segmentation is substantially stronger than the remaining categories but is still not sufficient for high-reliability industrial measurement.

The segmentation output should be interpreted as experimental visual localization rather than precise industrial material-area measurement.

## 4. Purity and Contamination Interpretation

The application computes purity from confidence-weighted detected material area.

Purity therefore means:

"dominant predicted material share among detected waste regions."

It does NOT mean:
- chemical purity
- laboratory-measured recycling purity
- true physical mass composition
- guaranteed composition of the entire waste batch

Missed detections can make the estimated purity higher or lower than the true physical value.

## 5. LSTM Limitation

TACO contains static images and does not provide a genuine timestamped conveyor stream.

Therefore the LSTM uses a deterministic simulated temporal waste stream.

Final validation:
- MAE: 0.0417
- RMSE: 0.0531
- Mean absolute purity error: 4.17 percentage points

These values demonstrate that the implemented LSTM can learn the controlled temporal simulation.

They must NOT be presented as real-world conveyor-stream forecasting accuracy.

A future deployment should collect timestamped waste-stream measurements and retrain/evaluate the LSTM on real sequences.

## 6. VAE Limitation

The VAE was trained on 980 development samples from:
- Metal
- Glass
- Paper/Cardboard

Fold 4 was not used.

Final validation reconstruction MSE:
0.045259

The two-dimensional latent space demonstrates learned representation structure for rare-category images.

The VAE is an experimental generative/representation component.

Its result does NOT prove that:
- synthetic images improve detector accuracy
- anomalies correspond directly to contamination
- latent clusters perfectly separate waste materials

Such claims would require separate controlled experiments.

## 7. Pretrained Model Disclosure

Pretrained weights were used where appropriate.

- ResNet-18 used transfer learning.
- YOLO detection used pretrained YOLO weights before waste-specific fine-tuning.
- YOLO11n-seg used pretrained segmentation weights before waste-specific fine-tuning.

YOLO fine-tuning/export used Ultralytics tooling.

The permanent application, model integration, evaluation pipeline, neural-network fundamentals, LSTM and VAE components were developed within the Java/Maven/DJL project.

## 8. Robustness Risks

Expected failure conditions include:
- severe object overlap
- unusual camera angles
- motion blur
- poor illumination
- very small objects
- transparent or reflective materials
- heavily damaged/crushed waste
- unseen object types
- backgrounds unlike the training data
- multiple visually similar materials

Low-confidence or unusual cases should be routed for human review rather than treated as certain predictions.

## 9. Responsible-Use Limits

The prototype should not autonomously make safety-critical recycling decisions.

It should not be used to:
- identify hazardous waste with guaranteed reliability
- certify recycling purity
- replace required human safety inspection
- control industrial sorting machinery without additional validation and safeguards

Model predictions should be treated as decision-support information.

## 10. Deployment Recommendation

### Prototype / educational decision-support deployment
GO

The project demonstrates an end-to-end deep-learning workflow:
classification, detection, segmentation, temporal monitoring, generative representation and recycling-quality analysis.

### Autonomous industrial sorting deployment
NO-GO in the current state

Before industrial deployment, the system would require:
- substantially more diverse labelled data
- stronger minority-class representation
- longer and better-resourced training
- real conveyor-belt video
- real temporal LSTM validation
- domain-specific robustness testing
- confidence calibration
- hazardous-waste safeguards
- human-in-the-loop escalation
- independent field validation

## Final Conclusion

The project successfully demonstrates the required deep-learning breadth and an integrated Java application, but the held-out results show that the current vision models are research-prototype quality rather than production-grade industrial models.

The weak results are reported transparently and are used to define the next engineering steps rather than being hidden or overstated.
