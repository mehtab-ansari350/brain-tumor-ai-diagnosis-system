import numpy as np

classes = ['glioma','meningioma','pituitary','notumor']

def predict_tumor(model, image):

    # image already has shape (1,150,150,3)
    prediction = model.predict(image)

    class_index = np.argmax(prediction)

    label = classes[class_index]

    confidence = float(np.max(prediction))

    return label, confidence