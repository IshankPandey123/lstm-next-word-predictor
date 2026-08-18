import streamlit as st
import numpy as np
import pickle
import textwrap
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Next Word Predictor",
    page_icon="📝",
    layout="wide"
)


# --------------------------------------------------
# Custom CSS
# --------------------------------------------------
st.markdown("""
<style>

    /* Main background */
    .stApp {
        background-color: #ffffff;
        color: #111111;
    }

    /* Remove default top padding */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1100px;
    }

    /* Header */
    .top-header {
        background-color: #111111;
        color: white;
        padding: 18px 35px;
        border-radius: 12px;
        margin-bottom: 50px;
    }

    .top-title {
        font-size: 24px;
        font-weight: 600;
        margin: 0;
    }

    .top-subtitle {
        font-size: 14px;
        color: #bdbdbd;
        margin-top: 4px;
    }

    /* Main title */
    .main-title {
        text-align: center;
        font-size: 48px;
        font-weight: 700;
        color: #111111;
        margin-bottom: 8px;
    }

    .main-subtitle {
        text-align: center;
        font-size: 20px;
        color: #666666;
        margin-bottom: 8px;
    }

    .description {
        text-align: center;
        color: #777777;
        font-size: 16px;
        margin-bottom: 35px;
    }

    /* Input card */
    .input-card {
        background: #ffffff;
        border: 1px solid #dddddd;
        border-radius: 14px;
        padding: 28px;
        box-shadow: 0 3px 12px rgba(0,0,0,0.05);
        margin-bottom: 25px;
    }

    .input-label {
        font-size: 17px;
        font-weight: 600;
        color: #111111;
        margin-bottom: 10px;
    }

    /* Prediction card */
    .prediction-card {
        background: #fafafa;
        border: 1px solid #dcdcdc;
        border-radius: 14px;
        padding: 30px;
        margin-top: 30px;
        text-align: center;
    }

    .prediction-label {
        text-align: left;
        font-size: 17px;
        font-weight: 600;
        color: #111111;
    }

    .prediction-word {
        font-size: 48px;
        font-weight: 700;
        color: #111111;
        margin-top: 20px;
    }

    /* Model information */
    .info-container {
        display: flex;
        justify-content: space-between;
        border: 1px solid #dddddd;
        border-radius: 14px;
        padding: 22px 35px;
        margin-top: 25px;
        background: white;
    }

    .info-item {
        flex: 1;
        text-align: center;
        border-right: 1px solid #dddddd;
    }

    .info-item:last-child {
        border-right: none;
    }

    .info-label {
        color: #777777;
        font-size: 14px;
    }

    .info-value {
        color: #111111;
        font-size: 18px;
        font-weight: 600;
        margin-top: 5px;
    }

    /* Footer */
    .footer {
        background: #111111;
        color: #aaaaaa;
        text-align: center;
        padding: 18px;
        border-radius: 12px;
        margin-top: 45px;
        font-size: 14px;
    }

    /* Button */
    .stButton > button {
        background-color: #111111;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 28px;
        font-size: 16px;
        font-weight: 500;
        transition: 0.2s;
    }

    .stButton > button:hover {
        background-color: #333333;
        color: white;
    }

    /* Text input */
    .stTextInput > div > div > input {
        border: 1px solid #cccccc;
        border-radius: 8px;
        padding: 14px;
        font-size: 16px;
        color: #111111;
        background-color: #ffffff;
    }

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# Load the LSTM Model
# --------------------------------------------------
@st.cache_resource
def load_lstm_model():
    return load_model('next_word_lstm.h5')


@st.cache_resource
def load_tokenizer():
    with open('tokenizer.pickle', 'rb') as handle:
        return pickle.load(handle)


model = load_lstm_model()
tokenizer = load_tokenizer()


# --------------------------------------------------
# Function to predict the next word
# --------------------------------------------------
def predict_next_word(model, tokenizer, text, max_sequence_len):

    token_list = tokenizer.texts_to_sequences([text])[0]

    if len(token_list) >= max_sequence_len:
        token_list = token_list[-(max_sequence_len - 1):]

    token_list = pad_sequences(
        [token_list],
        maxlen=max_sequence_len - 1,
        padding='pre'
    )

    predicted = model.predict(token_list, verbose=0)

    predicted_word_index = np.argmax(predicted, axis=1)[0]

    for word, index in tokenizer.word_index.items():
        if index == predicted_word_index:
            return word

    return None


# --------------------------------------------------
# Header
# --------------------------------------------------
st.markdown(textwrap.dedent("""
<div class="top-header">
    <div class="top-title">Next Word Predictor</div>
    <div class="top-subtitle">LSTM Neural Network with Early Stopping</div>
</div>
""").strip(), unsafe_allow_html=True)


# --------------------------------------------------
# Main Heading
# --------------------------------------------------
st.markdown(textwrap.dedent("""
<div class="main-title">
    Next Word Prediction
</div>

<div class="main-subtitle">
    LSTM Neural Network with Early Stopping
</div>

<div class="description">
    Enter a sequence of words and let the model predict what comes next.
</div>
""").strip(), unsafe_allow_html=True)


# --------------------------------------------------
# Input Section
# --------------------------------------------------
st.markdown(textwrap.dedent("""
<div class="input-card">
    <div class="input-label">
        Enter your text
    </div>
</div>
""").strip(), unsafe_allow_html=True)

input_text = st.text_input(
    "",
    "To be or not to",
    label_visibility="collapsed"
)


# --------------------------------------------------
# Prediction Button
# --------------------------------------------------
button_col1, button_col2, button_col3 = st.columns([2, 1, 2])

with button_col2:
    predict_button = st.button(
        "Predict Next Word",
        use_container_width=True
    )


# --------------------------------------------------
# Prediction
# --------------------------------------------------
if predict_button:

    max_sequence_len = model.input_shape[1] + 1

    next_word = predict_next_word(
        model,
        tokenizer,
        input_text,
        max_sequence_len
    )

    # Prediction result
    prediction_html = f"""
    <div class="prediction-card">
        <div class="prediction-label">
            Predicted Next Word
        </div>
        <div class="prediction-word">
            "{next_word}"
        </div>
    </div>
    """
    st.markdown(textwrap.dedent(prediction_html).strip(), unsafe_allow_html=True)


# --------------------------------------------------
# Model Information
# --------------------------------------------------
info_html = f"""
<div class="info-container">
    <div class="info-item">
        <div class="info-label">Model</div>
        <div class="info-value">LSTM</div>
    </div>
    <div class="info-item">
        <div class="info-label">Dataset</div>
        <div class="info-value">Hamlet</div>
    </div>
    <div class="info-item">
        <div class="info-label">Sequence Length</div>
        <div class="info-value">{model.input_shape[1]}</div>
    </div>
</div>
"""
st.markdown(textwrap.dedent(info_html).strip(), unsafe_allow_html=True)


# --------------------------------------------------
# Footer
# --------------------------------------------------
st.markdown(textwrap.dedent("""
<div class="footer">
    Built with Streamlit &nbsp; • &nbsp; Powered by TensorFlow & Keras
</div>
""").strip(), unsafe_allow_html=True)