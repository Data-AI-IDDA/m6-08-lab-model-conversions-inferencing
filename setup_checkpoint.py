"""One-shot helper that creates a small Flowers-102 ResNet18 checkpoint
and a handful of sample images so the lab can run end-to-end without
the previous day's training output.
"""
import os
import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from PIL import Image

torch.manual_seed(42)
np.random.seed(42)

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "flowers102_resnet18.pth")
IMG_DIR = os.path.join(HERE, "sample_images")
os.makedirs(IMG_DIR, exist_ok=True)

# Build the model and freeze the random init as a checkpoint.
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 102)
torch.save(model.state_dict(), CKPT)
print(f"Saved checkpoint: {CKPT}")

# Create 5 deterministic synthetic images so inference has something to run on.
for i in range(5):
    rng = np.random.RandomState(100 + i)
    arr = rng.randint(0, 255, size=(256, 256, 3), dtype=np.uint8)
    Image.fromarray(arr).save(os.path.join(IMG_DIR, f"sample_{i}.jpg"), quality=92)
print(f"Saved 5 sample images to: {IMG_DIR}")
