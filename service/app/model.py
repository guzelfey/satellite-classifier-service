import onnxruntime as ort
import numpy as np
import cv2

CLASSES = [
    'agriculture', 'artisinal_mine', 'bare_ground', 'blooming',
    'blow_down', 'clear', 'cloudy', 'conventional_mine', 'cultivation',
    'habitation', 'haze', 'partly_cloudy', 'primary', 'road',
    'selective_logging', 'slash_burn', 'water'
]


class PlanetClassifier:
    def __init__(self, model_path: str):
        print(f"Loading model from {model_path}...")
        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name

    def preprocess(self, image_bytes):
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        img = cv2.resize(img, (128, 128))

        img = img.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img = (img - mean) / std

        img = img.transpose(2, 0, 1)

        img = np.expand_dims(img, axis=0)
        return img.astype(np.float32)

    def predict(self, image_bytes, threshold=0.5):
        input_tensor = self.preprocess(image_bytes)

        outputs = self.session.run(None, {self.input_name: input_tensor})
        logits = outputs[0][0]  # (Num_Classes, )

        probs = 1 / (1 + np.exp(-logits))

        result = {}
        for i, prob in enumerate(probs):
            if prob > threshold:
                result[CLASSES[i]] = float(prob)

        return result
