import cv2
import numpy as np

IMG_SIZE = 150

def preprocess_image(image):

    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

    # DO NOT NORMALIZE
    # model was trained with raw pixels

    image = np.expand_dims(image, axis=0)

    return image