import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input

# ----------------------------
# Load trained model
# ----------------------------
model = tf.keras.models.load_model("audiogram_multitask_model.keras")

CLASS_NAMES = [
    "conductive",
    "mixed",
    "normal",
    "sensorineural"
]

IMG_SIZE = (224, 224)

# ----------------------------
# Image to test
# ----------------------------
IMAGE_PATH = "test_mixed.png"   # Change this

# ----------------------------
# Load image
# ----------------------------
img = image.load_img(IMAGE_PATH, target_size=IMG_SIZE)
img = image.img_to_array(img)
img = np.expand_dims(img, axis=0)
img = preprocess_input(img)

# ----------------------------
# Predict
# ----------------------------
type_pred, threshold_pred = model.predict(img)

# ----------------------------
# Classification Result
# ----------------------------
predicted_class = CLASS_NAMES[np.argmax(type_pred)]
confidence = np.max(type_pred) * 100

print("\n========== RESULT ==========")
print("Predicted Class :", predicted_class)
print("Confidence      : {:.2f}%".format(confidence))

# ----------------------------
# Convert thresholds back to dB
# ----------------------------
thresholds = threshold_pred[0] * 65.0 + 55.0

thresholds = np.clip(thresholds, -10, 120)

print("\nPredicted Thresholds (dB HL)\n")

print("Right Ear AC :", np.round(thresholds[0:6],1))
print("Right Ear BC :", np.round(thresholds[6:12],1))
print("Left Ear AC  :", np.round(thresholds[12:18],1))
print("Left Ear BC  :", np.round(thresholds[18:24],1))