import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

SRC = "data/processed/disc_roi/roi_manifest.parquet"
OUT = "data/processed/disc_roi/roi_manifest_labeled.parquet"
SEED = 42

df = pd.read_parquet(SRC)
df = df[df["split"] == "train"].rename(columns={"split": "orig_split"}).copy()
df["label"] = df["patient_id"].str.lower().str.startswith("g").astype(int)
assert len(df) == 400 and df["label"].sum() == 40

trainval, test = train_test_split(
    df, test_size=0.2, stratify=df["label"], random_state=SEED)
trainval = trainval.reset_index(drop=True)
test = test.reset_index(drop=True)

trainval["fold"] = -1
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
for i, (_, val_idx) in enumerate(skf.split(trainval, trainval["label"])):
    trainval.loc[val_idx, "fold"] = i
test["fold"] = -1

trainval["split"] = "trainval"
test["split"] = "test"
out = pd.concat([trainval, test], ignore_index=True)

assert out["patient_id"].is_unique
print(out.groupby(["split", "fold"])["label"].agg(n="size", positives="sum"))
out.to_parquet(OUT, index=False)
print("Saved", OUT)