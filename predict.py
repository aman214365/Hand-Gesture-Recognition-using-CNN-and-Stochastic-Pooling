import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

# Importing registers the custom layer so Keras can load the model.
from stochastic_pooling import StochasticPooling2D  # noqa: F401


def main():
    parser = argparse.ArgumentParser(description="Predict a hand gesture from an image.")
    parser.add_argument("--image", required=True, help="Path to an input image")
    parser.add_argument("--model", required=True, help="Path to a saved .keras model")
    parser.add_argument("--classes", default="outputs/class_names.json",
                        help="Path to class_names.json")
    args = parser.parse_args()

    with open(args.classes, "r") as f:
        class_names = json.load(f)

    image_bytes = tf.io.read_file(args.image)
    image = tf.io.decode_image(image_bytes, channels=1, expand_animations=False)
    image = tf.image.resize(image, (64, 64))
    image = tf.cast(image, tf.float32) / 255.0
    image = tf.expand_dims(image, axis=0)

    model = tf.keras.models.load_model(args.model)
    probabilities = model.predict(image, verbose=0)[0]
    best = int(np.argmax(probabilities))

    print(f"Predicted gesture: {class_names[best]}")
    print(f"Confidence: {probabilities[best] * 100:.2f}%")
    print("\nAll class probabilities:")
    for index in np.argsort(probabilities)[::-1]:
        print(f"{class_names[index]}: {probabilities[index] * 100:.2f}%")


if __name__ == "__main__":
    main()
