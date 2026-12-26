import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.vgg16 import preprocess_input

CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary']

@st.cache_resource
def get_model():
    import os, urllib.request
    if not os.path.exists('model.keras'):
        url = 'https://github.com/siddramunawar/brain-tumor-app/releases/download/v1/model.keras'
        urllib.request.urlretrieve(url, 'model.keras')
    return load_model('model.keras', custom_objects={'preprocess_input': preprocess_input}, safe_mode=False, compile=False)

st.title("Brain Tumor Detection")
st.caption("For educational use only. Not a medical diagnosis.")
file = st.file_uploader("Upload MRI image", type=['jpg', 'jpeg', 'png'])

if file:
    img = Image.open(file).convert('RGB')
    st.image(img, width=300)
    if st.button("Analyze Image"):
        with st.spinner("Analyzing..."):
            x = np.array(img.resize((224, 224), Image.NEAREST), dtype='float32')[None]
            p = get_model()(x, training=False).numpy()[0]
        i = int(p.argmax())
        st.success(f"{CLASSES[i]} ({p[i]*100:.2f}%)")
        for c, v in zip(CLASSES, p):
            st.progress(float(v), text=f"{c}: {v*100:.2f}%")
