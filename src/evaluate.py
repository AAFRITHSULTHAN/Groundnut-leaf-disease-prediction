import tensorflow as tf
import os
from data_loader import get_data_generators

BASE_DIR = os.path.join("..", "Dataset")
test_dir = os.path.join(BASE_DIR, "test")
val_dir = os.path.join(BASE_DIR, "val")
train_dir = os.path.join(BASE_DIR, "train")
MODEL_PATH = os.path.join("..", "models", "best_model.h5")

# Load Data
_, _, test_gen = get_data_generators(train_dir, val_dir, test_dir)

# Load model
model = tf.keras.models.load_model(MODEL_PATH)

loss, acc = model.evaluate(test_gen)
print(f"✅ Test Accuracy: {acc*100:.2f}%")
