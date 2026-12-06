# P1.1 Dataset Ingestion and Manifest Generation

## Status

✅ Completed

---

## Objective

The objective of P1.1 was to create a unified dataset manifest that maps every retinal fundus image to its corresponding segmentation mask and dataset split (train, validation, test).

This manifest acts as the single source of truth for all subsequent stages of the pipeline, including data exploration, preprocessing, model training, evaluation, and inference.

---

## Dataset Structure

The dataset was inspected and the following structure was identified:

```text
dataset/
├── train/
│   ├── images/
│   └── mask/
├── val/
│   ├── images/
│   └── mask/
└── test/
    ├── images/
    └── mask/
```

### Image Naming Convention

```text
g0001.jpg
g0002.jpg
g0003.jpg
...
```

### Mask Naming Convention

```text
g0001.bmp
g0002.bmp
g0003.bmp
...
```

Each image has a corresponding segmentation mask with the same identifier.

Example:

```text
g0001.jpg → g0001.bmp
g0002.jpg → g0002.bmp
g0003.jpg → g0003.bmp
```

---

## Implementation

### Image-Mask Mapping

A record generation function was implemented to create structured metadata entries.

Example record:

```python
{
    "image_path": "dataset/train/images/g0001.jpg",
    "mask_path": "dataset/train/mask/g0001.bmp",
    "split": "train"
}
```

### Dataset Splits Processed

The ingestion pipeline processes:

```text
train
validation
test
```

and combines all records into a single metadata table.

---

## Manifest Generation

The generated records are converted into a Pandas DataFrame and exported to:

```text
data/interim/refuge_manifest.csv
```

### Manifest Schema

| Column | Description |
|----------|-------------|
| image_path | Path to retinal image |
| mask_path | Path to segmentation mask |
| split | Dataset split (train/val/test) |

Example:

```csv
image_path,mask_path,split
dataset/train/images/g0001.jpg,dataset/train/mask/g0001.bmp,train
dataset/train/images/g0002.jpg,dataset/train/mask/g0002.bmp,train
```

---

## Validation

### Manifest Preview

Validation was performed using:

```bash
head data/interim/refuge_manifest.csv
```

Output confirmed:

- Correct column names
- Correct image paths
- Correct mask paths
- Correct dataset split assignments

### Record Count Validation

Validation command:

```bash
wc -l data/interim/refuge_manifest.csv
```

Result:

```text
1201
```

Interpretation:

```text
1200 records
+ 1 CSV header row
= 1201 total rows
```

This confirms that all image-mask pairs were successfully indexed.

---

## Deliverables

### Code

```text
src/data/ingest_refuge.py
```

### Data Artifact

```text
data/interim/refuge_manifest.csv
```

---

## Results

### Dataset Statistics

```text
Total image-mask pairs: 1200
```

### Outputs Generated

✅ Image-mask mapping

✅ Dataset metadata records

✅ Unified dataset manifest

✅ Split information preserved

✅ Validation completed

---

## Importance for Later Phases

The generated manifest will be used by:

### P1.3 Data Exploration

```text
Dataset statistics
Class distribution
Image analysis
```

### P1.5 Preprocessing Pipeline

```text
Image loading
Mask loading
Transform application
```

### P1.6 Dataset and DataLoader

```text
PyTorch Dataset
PyTorch DataLoader
```

### P1.7 U-Net Segmentation Training

```text
Training data ingestion
Validation data ingestion
```

### P1.12 Inference Pipeline

```text
Image preprocessing workflow
```

---

## Conclusion

P1.1 successfully established a reproducible dataset ingestion workflow and generated a validated dataset manifest containing all image-mask relationships across train, validation, and test splits.

The project now possesses a centralized metadata source that will support all downstream data engineering, model training, and evaluation tasks.

**Phase 1 - Task 1 Status:  Complete**