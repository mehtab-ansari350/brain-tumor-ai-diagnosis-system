# Repository Guidelines

## Project Structure & Module Organization
This is a Streamlit-based AI application for brain tumor MRI classification. The architecture separates UI, model inference, and utility functions:

- **`app.py`**: The primary entry point for the Streamlit web interface.
- **`utils/`**: Contains modularized logic for the application:
    - `preprocess.py`: Handles image resizing to 150x150.
    - `predict.py`: Manages model inference using TensorFlow/Keras.
    - `gradcam.py` & `xai_utils.py`: Implements Grad-CAM for Explainable AI (XAI) visualizations.
    - `llm_suggestion.py`: Integrates with the Groq API for generating AI-powered medical context and chatbot responses.
- **`model/`**: Stores pre-trained models (`brain_tumor_model.keras` and `brain_tumor_model.h5`).
- **`test.py`**: A standalone CLI script used to verify model predictions on local image files.
- **`notebook/`**: Contains the original development and training notebooks.

## Build, Test, and Development Commands
The project uses standard Python tooling:

- **Install dependencies**: `pip install -r requirements.txt`
- **Run the application**: `streamlit run app.py`
- **Run model test**: `python test.py`

## Coding Style & Naming Conventions
Follow standard Python PEP 8 conventions where applicable:
- **Naming**: Use `snake_case` for functions and variables, and `UPPER_CASE` for constants (e.g., `IMG_SIZE`).
- **Image Preprocessing**: **CRITICAL:** Do not normalize image pixel values (0-255 range) as the model was trained on raw pixel data.
- **TensorFlow**: The project uses Keras 3.x and TensorFlow 2.19.0.

## Testing Guidelines
- **Functional Testing**: Use `test.py` to validate model predictions. Modify the image path at the end of the file to test specific samples.
- **UI Testing**: Run the Streamlit app locally to verify the end-to-end flow, including image upload, Grad-CAM visualization, and chatbot interaction.

## Commit & Pull Request Guidelines
- Follow descriptive commit messages. While no strict format is enforced, maintain clarity on what features or fixes are being added.
