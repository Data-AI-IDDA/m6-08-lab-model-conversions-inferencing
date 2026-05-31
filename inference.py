"""Standalone ONNX inference for Flowers-102 ResNet18."""

import numpy as np
import onnxruntime as ort
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


class FlowerClassifier:
    def __init__(self, onnx_path: str):
        self.session = ort.InferenceSession(
            onnx_path, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def preprocess(self, image_path: str) -> np.ndarray:
        img = Image.open(image_path).convert("RGB").resize((232, 232))
        left = (232 - 224) // 2
        top = (232 - 224) // 2
        img = img.crop((left, top, left + 224, top + 224))
        x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        return ((x - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)

    def predict(self, image_path: str, k: int = 3) -> list[tuple[int, float]]:
        x = self.preprocess(image_path)
        logits = self.session.run(None, {self.input_name: x})[0][0]
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        top = np.argsort(probs)[::-1][:k]
        return [(int(i), float(probs[i])) for i in top]
