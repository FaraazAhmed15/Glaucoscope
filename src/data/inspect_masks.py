from pathlib import Path
import cv2
import numpy as np
import pandas as pd

df = pd.read_parquet("data/interim/refuge_manifest.parquet")

for _, row in df.head(10).iterrows():
    mask_path = Path(row["mask_path"])
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)

    print(f"\nPatient: {row['patient_id']}")
    print("Mask path:", mask_path)
    
    if mask is None:
        print("ERROR: Could not load mask")
        continue

    print("Mask shape:", mask.shape)
    print("Data type:", mask.dtype)
    print("Unique values:", np.unique(mask)[:20])

    if mask.ndim == 2:
        print("Nonzero pixels:", np.count_nonzero(mask))
    else:
        print("Nonzero pixels:", np.count_nonzero(mask))
