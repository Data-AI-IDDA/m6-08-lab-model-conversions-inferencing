import numpy as np
import onnxruntime as ort
from PIL import Image

class FlowerClassifier:
    def __init__(self, onnx_path):
        # Task 2a: Load the ONNX model once
        # Explicitly setting providers to CPU to match our previous equivalence test
        self.session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        
        # Precompute mean and std in the correct shape (1, 3, 1, 1) for broadcasting
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
        self.std  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    def preprocess(self, image_path):
        # Task 2b & 2c: Accept image path and apply standard preprocessing
        # 1. Read and convert to RGB
        img = Image.open(image_path).convert("RGB")
        
        # 2. Resize to 232x232
        img = img.resize((232, 232))
        
        # 3. Centre crop to 224x224
        left = (232 - 224) // 2
        top = left # same as left since image is square 232x232
        img = img.crop((left, top, left + 224, top + 224))
        
        # 4. Convert to NumPy, transpose to (Batch, Channels, Height, Width), and scale to [0, 1]
        x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1)[None, ...] / 255.0
        
        # 5. Normalize with ImageNet stats
        x_normalized = (x - self.mean) / self.std
        return x_normalized.astype(np.float32)

    def predict(self, image_path, k=3):
        # Task 2d: Return top-k predicted classes with probabilities
        x = self.preprocess(image_path)
        
        # Run inference using the ONNX session
        logits = self.session.run(["logits"], {"input": x})[0][0]
        
        # Compute numerically stable Softmax
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        
        # Get the top-k indices (sorted descending)
        top = np.argsort(probs)[::-1][:k]
        
        # Return list of (class_index, probability) tuples
        return [(int(i), float(probs[i])) for i in top]

if __name__ == "__main__":
    print("inference.py is ready to be imported!")
