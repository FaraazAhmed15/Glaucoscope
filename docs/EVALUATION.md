# Evaluation rules (fixed before any model results)

- Data: 400 labeled REFUGE training images (40 glaucoma). Official val/test labels unavailable.
- Split: 320 train/val images in 5 stratified folds, 80 held-out test images (8 glaucoma).
- Metrics: AUC, sensitivity, specificity. Never accuracy.
- Model and threshold selection use validation folds only.
- Test set is evaluated once, after all choices are frozen.
- Results reported as mean ± std over 5 folds.
- Known limitation: crops were centered using ground-truth disc masks.
- This is a small-data study, not a REFUGE benchmark result.