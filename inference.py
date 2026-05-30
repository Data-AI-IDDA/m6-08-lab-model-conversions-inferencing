"""
inference.py — Standalone inference module for Flowers-102 classification.
No PyTorch dependency required at runtime — only numpy + onnxruntime + Pillow.
"""

import numpy as np
import onnxruntime as ort
from PIL import Image


class FlowerClassifier:
    """
    Lightweight inference wrapper around the exported ONNX model.
    Loads the model once and reuses the session for all predictions.
    """

    def __init__(self, onnx_path: str):
        """
        Parameters
        ----------
        onnx_path : str
            Path to the exported ONNX model file (FP32 or INT8).
        """
        self.session = ort.InferenceSession(
            onnx_path,
            providers=["CPUExecutionProvider"],
        )
        # ImageNet normalisation constants — must match training-time transforms
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
        self.std  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------
    def preprocess(self, image_path: str) -> np.ndarray:
        """
        Replicate the torchvision validation pipeline:
            Resize(232) → CenterCrop(224) → ToTensor → Normalize(ImageNet)

        Returns
        -------
        np.ndarray  shape (1, 3, 224, 224)  dtype float32
        """
        img = Image.open(image_path).convert("RGB").resize((232, 232), Image.BILINEAR)

        # Centre crop to 224×224
        left = (232 - 224) // 2
        img = img.crop((left, left, left + 224, left + 224))

        # HWC → CHW, [0,255] → [0,1]
        x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0

        # Normalise with ImageNet statistics
        x = (x - self.mean) / self.std
        return x.astype(np.float32)

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict(self, image_path: str, k: int = 3) -> list[tuple[int, float]]:
        """
        Run inference and return the top-k class indices with probabilities.

        Parameters
        ----------
        image_path : str
            Path to the image file.
        k : int
            Number of top predictions to return (default 3).

        Returns
        -------
        list of (class_index, probability) tuples, sorted descending by probability.
        """
        x = self.preprocess(image_path)
        logits = self.session.run(None, {"input": x})[0][0]  # shape (102,)

        # Numerically stable softmax
        shifted = logits - logits.max()
        probs = np.exp(shifted)
        probs /= probs.sum()

        top_indices = np.argsort(probs)[::-1][:k]
        return [(int(i), float(probs[i])) for i in top_indices]

    # ------------------------------------------------------------------
    # Batch helper (optional, for benchmarking)
    # ------------------------------------------------------------------
    def predict_batch(self, image_paths: list[str], k: int = 3) -> list[list[tuple[int, float]]]:
        """Run predict() for a list of image paths."""
        return [self.predict(p, k=k) for p in image_paths]
