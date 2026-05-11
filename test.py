import numpy as np
import cv2
import tensorflow as tf
import matplotlib.pyplot as plt

# Load trained model
model = tf.keras.models.load_model( "model\\brain_tumor_model.keras")

# Labels
labels = ['glioma', 'meningioma', 'pituitary', 'notumor']

# Image size used during training
IMG_SIZE = 150


def predict_image(image_path):

    # Read image
    img = cv2.imread(image_path)

    # Resize image
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    # IMPORTANT: Do NOT normalize because training didn't normalize
    img_input = np.expand_dims(img_resized, axis=0)

    # Prediction
    prediction = model.predict(img_input)

    # Get class index
    predicted_index = np.argmax(prediction)

    predicted_class = labels[predicted_index]
    confidence = np.max(prediction)

    print("Predicted Class:", predicted_class)
    print("Confidence:", round(confidence * 100, 2), "%")

    # Print probability of each class (very useful for debugging)
    print("\nClass Probabilities:")
    for i, label in enumerate(labels):
        print(f"{label}: {prediction[0][i]*100:.2f}%")

    # Show image
    plt.imshow(cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB))
    plt.title(f"{predicted_class} ({confidence*100:.2f}%)")
    plt.axis("off")
    plt.show()


# IMAGE PATH
predict_image("C:\\Users\\mehta\\Downloads\\Te-aug-me_10.jpg")