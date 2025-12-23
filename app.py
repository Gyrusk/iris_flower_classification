import streamlit as st
import pandas as pd
import pickle

# --- 1. Page Configuration ---
st.set_page_config(page_title="Iris Classifier", page_icon="🪻", layout="centered")

# --- 2. Minimalist Purple Theme CSS ---
st.markdown("""
    <style>
    /* Background color */
    .stApp { background-color: #FBF9FF; }
    
    /* Title styling */
    h1 { color: #6A1B9A; text-align: center; font-weight: 700; margin-bottom: 0px; }
    p { text-align: center; color: #4A148C; font-size: 1.1rem; }

    /* Input card styling */
    [data-testid="stVerticalBlock"] > div:nth-child(2) {
        background-color: #ffffff;
        padding: 2.5rem;
        border-radius: 20px;
        box-shadow: 0 10px 25px rgba(106, 27, 154, 0.05);
        border: 1px solid #E1BEE7;
    }

    /* Purple Button */
    .stButton>button {
        width: 100%;
        border-radius: 12px;
        height: 3.5em;
        background-color: #7B1FA2;
        color: white;
        border: none;
        font-weight: 600;
        font-size: 18px;
        margin-top: 10px;
    }
    .stButton>button:hover { background-color: #4A148C; color: white; border: none; }
    
    /* Result Display */
    .result-box {
        text-align: center;
        background-color: #F3E5F5;
        padding: 20px;
        border-radius: 15px;
        border: 2px dashed #9C27B0;
        margin-top: 25px;
    }
    .result-text {
        font-size: 24px;
        font-weight: 700;
        color: #4A148C;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 3. Load Model ---
@st.cache_resource
def load_resource():
    try:
        with open('model.pkl', 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        st.error("Model file not found! Run 'python train_model.py' first.")
        return None

data = load_resource()

if data:
    model = data['model']
    target_names = data['target_names']

    # --- 4. Header ---
    st.markdown("<h1>🪻 Iris Species Identifier</h1>", unsafe_allow_html=True)
    st.markdown("<p>Enter flower dimensions to classify the species</p>", unsafe_allow_html=True)

    # --- 5. Inputs ---
    with st.container():
        col1, col2 = st.columns(2)
        with col1:
            s_len = st.number_input("Sepal Length (cm)", 4.0, 8.0, 5.8)
            s_wid = st.number_input("Sepal Width (cm)", 2.0, 4.5, 3.0)
        with col2:
            p_len = st.number_input("Petal Length (cm)", 1.0, 7.0, 4.3)
            p_wid = st.number_input("Petal Width (cm)", 0.1, 2.5, 1.3)
        
        predict_btn = st.button("Identify Flower")

    # --- 6. Results ---
    if predict_btn:
        features = [[s_len, s_wid, p_len, p_wid]]
        prediction = model.predict(features)[0]
        species = target_names[prediction].capitalize()

        st.markdown(f"""
            <div class='result-box'>
                <div style='font-size: 40px;'>🪻</div>
                <div class='result-text'>Species: {species}</div>
            </div>
            """, unsafe_allow_html=True)

# --- 7. Footer ---
st.markdown("<br><center><small style='color: #9C27B0;'>Minimalist Iris ML App • Hackathon Edition</small></center>", unsafe_allow_html=True)