import os
import sys
import json
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import keras
from keras.utils import load_img, img_to_array


BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH     = os.path.join(BASE_DIR, "brain_tumor_model.keras")
CLASS_MAP_PATH = os.path.join(BASE_DIR, "class_names.json")
IMG_SIZE       = 150   

# Display-friendly names
DISPLAY_NAMES = {
    "glioma":     "Glioma",
    "meningioma": "Meningioma",
    "notumor":    "No Tumor",
    "pituitary":  "Pituitary",
}


def _load_class_names():
    if os.path.exists(CLASS_MAP_PATH):
        with open(CLASS_MAP_PATH, "r") as f:
            return json.load(f)
    return ["glioma", "meningioma", "notumor", "pituitary"]


def predict_tumor(img_path: str) -> dict:

    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image not found: {img_path}")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}.\n"
            f"Please run 'python brain_tumor_cnn.py' first to train the model."
        )

    class_names = _load_class_names()
    model = keras.saving.load_model(MODEL_PATH)
    img = load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    predictions = model.predict(img_array, verbose=0)[0]
    predicted_idx = int(np.argmax(predictions))
    confidence = float(predictions[predicted_idx])

    raw_name = class_names[predicted_idx]
    display_name = DISPLAY_NAMES.get(raw_name, raw_name)

    return {
        "predicted_class": display_name,
        "confidence": confidence,
        "all_probabilities": {
            DISPLAY_NAMES.get(name, name): float(prob)
            for name, prob in zip(class_names, predictions)
        }
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_mri_image>")
        print("Example: python predict.py archive/Testing/glioma/Te-gl_0010.jpg")
        sys.exit(1)

    img_path = sys.argv[1]

    print("=" * 55)
    print("  BRAIN TUMOR PREDICTION")
    print("=" * 55)
    print(f"  Image: {img_path}")
    print("-" * 55)

    result = predict_tumor(img_path)

    print(f"\n  Predicted Class : {result['predicted_class']}")
    print(f"  Confidence      : {result['confidence']*100:.2f}%")
    print(f"\n  All Probabilities:")
    for cls, prob in result["all_probabilities"].items():
        bar = "=" * int(prob * 30)
        print(f"    {cls:<12} : {prob*100:6.2f}%  {bar}")

    print("\n" + "=" * 55)


if __name__ == "__main__":
    main()
