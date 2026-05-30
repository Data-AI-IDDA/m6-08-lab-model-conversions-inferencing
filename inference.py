# --- Task 2: Self-Contained Inference Pipeline Module ---
import numpy as np
import onnxruntime as ort
from PIL import Image

class FlowerClassifier:
    def __init__(self, onnx_path):
        # Initialize execution session engine
        self.session = ort.InferenceSession(onnx_path)
        # Setup channel configurations tracking ImageNet metadata
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
        self.std  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    def preprocess(self, image_path):
        # Process and normalize raw files without external framework requirements
        img = Image.open(image_path).convert("RGB").resize((232, 232))

        # Center-crop processing to target bounds (224x224)
        left = (232 - 224) // 2
        img = img.crop((left, left, left + 224, left + 224))

        # Transpose to structural layout format (Channels, Height, Width)
        x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        return ((x - self.mean) / self.std).astype(np.float32)

    def predict(self, image_path, k=3):
        x = self.preprocess(image_path)
        logits = self.session.run(None, {"input": x})[0][0]

        # Calculate Softmax probabilities
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()

        # Extract highest index distributions
        top = np.argsort(probs)[::-1][:k]
        return [(int(i), float(probs[i])) for i in top]

# --- Task 2: Pipeline Runtime Execution Verification ---
from inference import FlowerClassifier
from PIL import Image
import numpy as np

# Create 5 synthetic image files to simulate a live directory environment
for i in range(5):
    random_img_arr = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
    Image.fromarray(random_img_arr).save(f"test_flower_{i}.jpg")

# Instantiate standalone classification runtime pipeline
classifier = FlowerClassifier("flowers_resnet18.onnx")

print("Processing inference pipelines on sample disk sources:")
for i in range(5):
    img_path = f"test_flower_{i}.jpg"
    predictions = classifier.predict(img_path, k=3)
    print(f"File: {img_path} | Top-3 Predicted Classes & Probabilities: {predictions}")
