# P1.3 Data Exploration Analysis

## Status

✅ Completed

## Dataset Size

Total records: 1200

### Splits

- Train: 400
- Validation: 400
- Test: 400

## Image Dimensions

Observed resolutions:

- 2124 × 2056 (400 images)
- 1940 × 1940 (400 images)
- 1634 × 1634 (400 images)

### Statistics

- Minimum width: 1634
- Maximum width: 2124
- Minimum height: 1634
- Maximum height: 2056

## Data Integrity

### Corrupt Files

- Corrupt images: 0
- Corrupt masks: 0

### Mask Validation

- Image and mask dimensions verified
- No dimension mismatches detected

## Visualization

Sample image-mask pairs successfully visualized and verified.

## Observations

- Three distinct image resolutions exist.
- Train masks use BMP format.
- Validation masks use PNG format.
- Test masks use BMP format.
- Manifest generation updated to support all mask formats.

## Conclusion

The dataset passed integrity checks and is ready for preprocessing and model development.