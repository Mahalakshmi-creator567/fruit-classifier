import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load trained model
model = load_model("fruit_model.h5")

# Class names (same order as your training folders — alphabetical)
class_names = ["Apple", "avocado", "Banana", "cherry", "kiwi", "mango",
               "orange", "pinenapple", "strawberries", "watermelon"]

# Load image
img = image.load_img("test.jpeg", target_size=(100, 100))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

# Predict
prediction = model.predict(img_array)
predicted_class = class_names[np.argmax(prediction)]
confidence = np.max(prediction) * 100

print("Predicted Fruit:", predicted_class)
print(f"Confidence: {confidence:.2f}%")