import streamlit as st
import tensorflow as tf
import numpy as np
import cv2

from utils.preprocess import preprocess_image
from utils.predict import predict_tumor
from utils.gradcam import make_gradcam_heatmap, overlay_heatmap
from utils.llm_suggestion import get_ai_suggestion, get_chatbot_answer
from utils.xai_utils import make_gradcam_heatmap, overlay_heatmap


# -----------------------------
# PAGE STATE
# -----------------------------
if "page" not in st.session_state:
    st.session_state.page = "home"


# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Brain Tumor Detection AI",
    page_icon="🧠",
    layout="wide"
)


# -----------------------------
# TOP BAR
# -----------------------------
top_col1, top_col2 = st.columns([8,2])

with top_col2:
    if st.button("💬 Chat with AI"):
        st.session_state.page = "chatbot"
        st.rerun()


# -----------------------------
# CUSTOM CSS THEME
# -----------------------------
st.markdown(
    """
    <style>

    /* Background */
    .stApp {
        background: linear-gradient(135deg,#0f172a,#1e293b,#111827);
        color: white;
    }

    /* Title */
    h1 {
        color:#a5b4fc;
        text-align:center;
        font-size:48px;
    }

    /* Sub headers */
    h2,h3 {
        color:#c7d2fe;
    }

    /* Upload box */
    section[data-testid="stFileUploader"]{
        background:#1e293b;
        padding:20px;
        border-radius:15px;
        border:1px solid #334155;
    }

    /* Prediction card */
    .prediction-card{
        background:#1e293b;
        padding:25px;
        border-radius:15px;
        border:1px solid #334155;
        box-shadow:0px 0px 20px rgba(0,0,0,0.4);
    }

    /* Suggestion card */
    .suggestion-card{
        background:#111827;
        padding:25px;
        border-radius:15px;
        border:1px solid #334155;
        box-shadow:0px 0px 20px rgba(0,0,0,0.4);
    }

    /* Button */
    .stButton>button{
        background:#6366f1;
        color:white;
        border-radius:10px;
        padding:10px 20px;
        border:none;
    }

    </style>
    """,
    unsafe_allow_html=True
)



# =====================================================
# HOME PAGE (Brain Tumor Detection)
# =====================================================

if st.session_state.page == "home":

    # -----------------------------
    # HEADER
    # -----------------------------
    st.title("🧠 Brain Tumor MRI Classification AI")

    st.markdown(
    """
    <center>
    Upload an <b>MRI Scan</b> to detect brain tumor type using <b>Deep Learning</b>.
    </center>
    """,
    unsafe_allow_html=True
    )

    st.markdown("<br>",unsafe_allow_html=True)



    # -----------------------------
    # LOAD MODEL
    # -----------------------------
    model = tf.keras.models.load_model("model/brain_tumor_model.keras")



    # -----------------------------
    # FILE UPLOAD
    # -----------------------------
    uploaded_file = st.file_uploader(
        "Upload MRI Image",
        type=["jpg", "png", "jpeg"]
    )



    if uploaded_file:

        # Convert uploaded file to image
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, 1)



        # -----------------------------
        # PREPROCESS
        # -----------------------------
        processed = preprocess_image(image)



        # -----------------------------
        # PREDICTION
        # -----------------------------
        label, confidence = predict_tumor(model, processed)



        st.markdown("<br>",unsafe_allow_html=True)



        # -----------------------------
        # PREDICTION CARD
        # -----------------------------
        st.markdown('<div class="prediction-card">',unsafe_allow_html=True)

        st.subheader("Prediction Result")

        col1,col2 = st.columns(2)

        with col1:
            st.metric("Tumor Type",label)

        with col2:
            st.metric("Confidence",f"{confidence*100:.2f}%")

        st.markdown('</div>',unsafe_allow_html=True)



        # -----------------------------
        # Explainable AI (Grad-CAM)
        # -----------------------------
        st.markdown("<br>",unsafe_allow_html=True)
        st.subheader("Explainable AI (Grad-CAM)")


        try:

            last_conv_layer = None

            for layer in reversed(model.layers):
                if isinstance(layer, tf.keras.layers.Conv2D):
                    last_conv_layer = layer.name
                    break


            if last_conv_layer:

                grad_input = processed


                heatmap = make_gradcam_heatmap(
                    grad_input,
                    model,
                    last_conv_layer
                )


                result = overlay_heatmap(
                    heatmap,
                    image
                )



                # -----------------------------
                # IMAGE LAYOUT
                # -----------------------------
                col1,col2 = st.columns(2)


                with col1:
                    st.image(
                        image,
                        caption="Uploaded MRI Scan",
                        use_container_width=True
                    )


                with col2:
                    st.image(
                        result,
                        caption="Tumor Region Highlighted",
                        use_container_width=True
                    )


            else:
                st.warning("No convolution layer found.")



        except Exception as e:
            st.error(f"GradCAM Error: {e}")



        # -----------------------------
        # AI MEDICAL SUGGESTION
        # -----------------------------
        st.markdown("<br>",unsafe_allow_html=True)

        st.subheader("AI Medical Suggestions")



        with st.spinner("Generating AI suggestions..."):

            suggestion = get_ai_suggestion(label)



        st.markdown('<div class="suggestion-card">',unsafe_allow_html=True)

        st.write(suggestion)

        st.markdown('</div>',unsafe_allow_html=True)



# =====================================================
# CHATBOT PAGE
# =====================================================

elif st.session_state.page == "chatbot":

    st.title("🤖 Brain Tumor AI Assistant")

    if st.button("⬅ Back to Detection"):
        st.session_state.page = "home"
        st.rerun()

    st.write("Ask anything about brain tumors, MRI scans, treatments, or neurological diseases.")


    # -----------------------------
    # CHAT MEMORY
    # -----------------------------
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []


    # -----------------------------
    # DISPLAY CHAT HISTORY
    # -----------------------------
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])


    # -----------------------------
    # CHAT INPUT
    # -----------------------------
    user_input = st.chat_input("Ask about tumors, MRI scans, treatments...")

    if user_input:

        st.session_state.chat_history.append({
            "role": "user",
            "content": user_input
        })

        with st.chat_message("user"):
            st.write(user_input)

        with st.spinner("AI Doctor thinking..."):
            ai_reply = get_chatbot_answer(user_input)

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": ai_reply
        })

        with st.chat_message("assistant"):
            st.write(ai_reply)