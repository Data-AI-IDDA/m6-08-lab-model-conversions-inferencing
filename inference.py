import numpy as np
import onnxruntime as ort
from PIL import Image


class FlowerClassifier:
    def __init__(self, onnx_path):
        self.session = ort.InferenceSession(onnx_path)
        self.input_name = self.session.get_inputs()[0].name

        self.mean = np.array(
            [0.485, 0.456, 0.406],
            dtype=np.float32
        ).reshape(1, 3, 1, 1)

        self.std = np.array(
            [0.229, 0.224, 0.225],
            dtype=np.float32
        ).reshape(1, 3, 1, 1)

    def resize_shorter_side(self, img, size=232):
        width, height = img.size

        if width < height:
            new_width = size
            new_height = int(height * size / width)
        else:
            new_height = size
            new_width = int(width * size / height)

        return img.resize((new_width, new_height), Image.Resampling.BILINEAR)

    def center_crop(self, img, crop_size=224):
        width, height = img.size

        left = (width - crop_size) // 2
        top = (height - crop_size) // 2
        right = left + crop_size
        bottom = top + crop_size

        return img.crop((left, top, right, bottom))

    def preprocess(self, image_path):
        img = Image.open(image_path).convert("RGB")

        # Match torchvision validation transform:
        # Resize(232) while keeping aspect ratio, then CenterCrop(224)
        img = self.resize_shorter_side(img, size=232)
        img = self.center_crop(img, crop_size=224)

        x = np.asarray(img, dtype=np.float32)
        x = x.transpose(2, 0, 1)
        x = x[None] / 255.0

        x = (x - self.mean) / self.std

        return x.astype(np.float32)

    def predict(self, image_path, k=3):
        x = self.preprocess(image_path)

        logits = self.session.run(None, {self.input_name: x})[0][0]

        probs = np.exp(logits - logits.max())
        probs = probs / probs.sum()

        top = np.argsort(probs)[::-1][:k]

        return [(int(i), float(probs[i])) for i in top]