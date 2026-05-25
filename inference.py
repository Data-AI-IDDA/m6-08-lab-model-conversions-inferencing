import numpy as np
import onnxruntime as ort
from PIL import Image


class FlowerClassifier:
    def __init__(self, onnx_path):
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    def preprocess(self, image_path):
        img = Image.open(image_path).convert("RGB")

        # Match torchvision.transforms.Resize(232): resize shorter side to 232.
        w, h = img.size
        short = min(w, h)
        if short != 232:
            scale = 232 / short
            new_w = int(round(w * scale))
            new_h = int(round(h * scale))
            img = img.resize((new_w, new_h), Image.BILINEAR)

        # Match torchvision.transforms.CenterCrop(224).
        w, h = img.size
        left = int(round((w - 224) / 2))
        top = int(round((h - 224) / 2))
        img = img.crop((left, top, left + 224, top + 224))

        x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        x = (x - self.mean) / self.std
        return x.astype(np.float32)

    def predict(self, image_path, k=3):
        x = self.preprocess(image_path)
        logits = self.session.run(None, {"input": x})[0][0]
        probs = np.exp(logits - logits.max())
        probs = probs / probs.sum()
        top = np.argsort(probs)[::-1][:k]
        return [(int(i), float(probs[i])) for i in top]
