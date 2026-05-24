import numpy as np
import onnxruntime as ort
from PIL import Image


class FlowerClassifier:

    def __init__(self, onnx_path):

        # ONNX modeli load edilir
        self.session = ort.InferenceSession(onnx_path)

        # ImageNet normalization values
        self.mean = np.array(
            [0.485, 0.456, 0.406],
            dtype=np.float32
        ).reshape(1, 3, 1, 1)

        self.std = np.array(
            [0.229, 0.224, 0.225],
            dtype=np.float32
        ).reshape(1, 3, 1, 1)

    def preprocess(self, image_path):

        # şəkli aç
        img = Image.open(image_path).convert("RGB")

        # resize
        img = img.resize((232, 232))

        # center crop
        left = (232 - 224) // 2

        img = img.crop(
            (left, left, left + 224, left + 224)
        )

        # numpy tensor
        x = np.asarray(
            img,
            dtype=np.float32
        )

        # HWC → CHW
        x = x.transpose(2, 0, 1)

        # batch dimension əlavə et
        x = x[None]

        # normalize 0-1
        x = x / 255.0

        # ImageNet normalization
        x = (x - self.mean) / self.std

        return x.astype(np.float32)

    def predict(self, image_path, k=3):

        x = self.preprocess(image_path)

        # ONNX inference
        logits = self.session.run(
            None,
            {"input": x}
        )[0][0]

        # softmax
        probs = np.exp(logits - logits.max())

        probs = probs / probs.sum()

        # top k
        top = np.argsort(probs)[::-1][:k]

        return [
            (int(i), float(probs[i]))
            for i in top
        ]