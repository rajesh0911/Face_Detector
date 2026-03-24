import os
import cv2
import numpy as np
import librosa
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Concatenate, Conv1D, GlobalAveragePooling1D
from tensorflow.keras.models import Model
from tensorflow.keras.applications import ResNet50

# --- INSTALL (run once in Colab) ---
# !pip install tensorflow opencv-python librosa matplotlib

# --- CONFIG ---
IMG_SIZE = 224
MAX_TEXT_LEN = 100
VOCAB_SIZE = 5000
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# --- AUDIO FUNCTION ---
def load_audio_features(path):
    try:
        y, sr = librosa.load(path, duration=5.0)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)

        if mfcc.shape[1] < 100:
            mfcc = np.pad(mfcc, ((0, 0), (0, 100 - mfcc.shape[1])))
        else:
            mfcc = mfcc[:, :100]

        return mfcc.T

    except Exception as e:
        print(f"⚠️ Audio Error: {e}")
        return np.zeros((100, 40))


# --- MODEL ---
visual_in = Input(shape=(IMG_SIZE, IMG_SIZE, 3))
resnet = ResNet50(weights='imagenet', include_top=False, pooling='avg')(visual_in)
visual_feat = Dense(256, activation='relu')(resnet)

text_in = Input(shape=(MAX_TEXT_LEN,))
text_embed = Embedding(VOCAB_SIZE, 128)(text_in)
text_feat = LSTM(128)(text_embed)

audio_in = Input(shape=(100, 40))
audio_conv = Conv1D(64, 3, activation='relu')(audio_in)
audio_feat = GlobalAveragePooling1D()(audio_conv)

merged = Concatenate()([visual_feat, text_feat, audio_feat])
x = Dense(128, activation='relu')(merged)
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=[visual_in, text_in, audio_in], outputs=output)
model.compile(optimizer='adam', loss='binary_crossentropy')

print("✅ Model ready!")

# --- ANALYZE FUNCTION ---
def analyze_content(file_path):
    ext = os.path.splitext(file_path)[1].lower()

    img_input = np.zeros((1, 224, 224, 3))
    audio_input = np.zeros((1, 100, 40))
    text_input = np.zeros((1, 100))

    if ext in ['.jpg', '.jpeg', '.png']:
        print("📸 Image detected")
        img = cv2.imread(file_path)

        if img is None:
            print("❌ Failed to read image")
            return

        img = cv2.resize(img, (224, 224)) / 255.0
        img_input = np.expand_dims(img, axis=0)

    elif ext in ['.wav', '.mp3']:
        print("🎵 Audio detected")
        audio_data = load_audio_features(file_path)
        audio_input = np.expand_dims(audio_data, axis=0)

    else:
        print("⚠️ Unsupported format")

    prediction = model.predict([img_input, text_input, audio_input])[0][0]

    fake = prediction * 100
    real = 100 - fake

    plt.figure(figsize=(6, 4))
    plt.bar(['Authentic', 'Fake'], [real, fake])
    plt.title(f"Fake: {fake:.1f}%")
    plt.ylim(0, 100)
    plt.show()


# --- FILE UPLOAD (COLAB FIX) ---
from google.colab import files

uploaded = files.upload()

path = list(uploaded.keys())[0]

# --- RUN ---
analyze_content(path)