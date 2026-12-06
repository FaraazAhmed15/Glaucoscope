import os


dataset_path = "/mnt/c/Dev/glaucoscope-phase0/glaucoscope/dataset/train/images"

print("Number of images:",
      len(os.listdir(dataset_path)))