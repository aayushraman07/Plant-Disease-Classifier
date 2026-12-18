"""Command-line inference for the Plant Disease Classifier.

Usage:
    python inference.py path/to/leaf.jpg
    python inference.py path/to/leaf.jpg --no-show
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


class PlantDiseasePredictor:
    def __init__(self, model_path=None, class_names_path=None):
        repo_root = Path(__file__).resolve().parent
        self.model_path = Path(model_path) if model_path else repo_root / "Model/plant_disease_model_final.keras"
        self.class_names_path = Path(class_names_path) if class_names_path else repo_root / "class_names.json"

        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        if not self.class_names_path.is_file():
            raise FileNotFoundError(f"Class-name file not found: {self.class_names_path}")

        self.model = tf.keras.models.load_model(self.model_path, compile=False)
        with self.class_names_path.open(encoding="utf-8") as file:
            self.class_names = json.load(file)

        if not isinstance(self.class_names, list) or not all(isinstance(name, str) for name in self.class_names):
            raise ValueError("class_names.json must contain a JSON list of label strings")

    def predict(self, image_path, show_image=True):
        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(f"Image file not found: {image_path}")

        image = tf.keras.utils.load_img(image_path, target_size=(224, 224))
        image_array = tf.keras.utils.img_to_array(image)
        outputs = np.asarray(self.model.predict(tf.expand_dims(image_array, 0), verbose=0))

        if outputs.ndim == 2 and outputs.shape[0] == 1:
            scores = outputs[0]
        elif outputs.ndim == 1:
            scores = outputs
        else:
            raise ValueError(f"Expected one classification output, got shape {outputs.shape}")

        if scores.shape[0] != len(self.class_names):
            raise ValueError(
                f"Model returns {scores.shape[0]} scores but class_names.json has "
                f"{len(self.class_names)} labels"
            )

        predicted_index = int(np.argmax(scores))
        predicted_class = self.class_names[predicted_index]
        confidence = float(scores[predicted_index]) * 100.0

        print(f"Prediction: {predicted_class}")
        print(f"Confidence: {confidence:.2f}%")

        if show_image:
            plt.figure(figsize=(7, 7))
            plt.imshow(image)
            plt.title(f"{predicted_class} ({confidence:.2f}%)")
            plt.axis("off")
            plt.show()

        return predicted_class, confidence


def main():
    parser = argparse.ArgumentParser(description="Classify a plant leaf image")
    parser.add_argument("image", type=Path, help="Path to a leaf image")
    parser.add_argument("--model", type=Path, help="Model file (defaults to Model/plant_disease_model_final.keras)")
    parser.add_argument("--classes", type=Path, help="JSON label file (defaults to class_names.json)")
    parser.add_argument("--no-show", action="store_true", help="Do not open an image window")
    args = parser.parse_args()

    try:
        predictor = PlantDiseasePredictor(args.model, args.classes)
        predictor.predict(args.image, show_image=not args.no_show)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
