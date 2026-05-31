import numpy as np
import onnxruntime as ort
from PIL import Image


class FlowerClassifier:
    """
    Self-contained inference pipeline for the Flowers-102 ONNX model.
    No PyTorch dependency needed at runtime.
    """

    def __init__(self, onnx_path):
        # Load the ONNX model once at startup
        self.session = ort.InferenceSession(onnx_path)
        # ImageNet normalisation stats — must match training exactly
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
        self.std  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    def preprocess(self, image_path):
        """Resize to 232x232, centre-crop to 224x224, normalise. Returns (1,3,224,224) float32."""
        img = Image.open(image_path).convert("RGB").resize((232, 232))
        left = (232 - 224) // 2
        img = img.crop((left, left, left + 224, left + 224))
        x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        return ((x - self.mean) / self.std).astype(np.float32)

    def predict(self, image_path, k=3):
        """
        Run inference on one image file.
        Returns a list of (class_index, probability) tuples, top-k sorted by probability.
        """
        x = self.preprocess(image_path)
        logits = self.session.run(None, {"input": x})[0][0]
        # Numerically stable softmax
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        top = np.argsort(probs)[::-1][:k]
        return [(int(i), float(probs[i])) for i in top]
