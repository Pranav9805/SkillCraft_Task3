import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
import pickle
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, roc_curve, auc

st.title("Cat vs Dog Image Classifier — SVM Evaluation Dashboard")

@st.cache_resource
def load_model_scaler():
    with open("svm_model.pkl", "rb") as f:
        svm = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    model = MobileNetV2(weights="imagenet", include_top=False, pooling="avg", input_shape=(128, 128, 3))
    return model, svm, scaler

model, svm, scaler = load_model_scaler()

def extract_features(image, image_size=(128, 128)):
    img = image.convert('RGB')
    img = img.resize(image_size)
    arr = img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    feature = model.predict(arr, verbose=0)
    return feature.flatten().reshape(1, -1)

labels = ["Cat", "Dog"]

st.header("Upload and Predict")

uploaded_files = st.file_uploader("Choose image(s)...", type=['png', 'jpg', 'jpeg'], accept_multiple_files=True)
pred_counts = [0, 0]
pred_conf_list = []

if uploaded_files:
    for idx, uploaded_file in enumerate(uploaded_files):
        image = Image.open(uploaded_file)
        st.image(image, caption=f'Uploaded Image {idx+1}', use_column_width=True)
        features = extract_features(image)
        features_scaled = scaler.transform(features)
        pred = svm.predict(features_scaled)
        pred_label = labels[pred[0]]
        pred_counts[pred[0]] += 1

        # Show prediction confidence if available
        if hasattr(svm, "predict_proba"):
            prob = svm.predict_proba(features_scaled)[0]
            conf = np.max(prob)
            pred_conf_list.append(conf)
            st.write(f"Prediction: **{pred_label}** (Confidence: {conf*100:.2f}%)")
        else:
            pred_conf_list.append(None)
            st.write(f"Prediction: **{pred_label}**")

    # Pie chart of predictions
    st.subheader("Pie Chart: Predictions (Uploaded Images)")
    fig, ax = plt.subplots()
    ax.pie(pred_counts, labels=labels, autopct='%1.1f%%', startangle=90, colors=['#66b3ff','#ff9999'])
    ax.axis('equal')
    st.pyplot(fig)

    # Prediction confidence bar plot
    if pred_conf_list and None not in pred_conf_list:
        st.subheader("Prediction Confidence (Uploaded Images)")
        fig, ax = plt.subplots()
        ax.bar(range(1, len(pred_conf_list) + 1), pred_conf_list, color='#4caf50')
        ax.set_ylabel("Confidence")
        ax.set_xlabel("Image Index")
        plt.ylim(0, 1.02)
        st.pyplot(fig)

st.header("SVM Classifier Test Evaluation (Full Test Set)")

with open("metrics.pkl", "rb") as f:
    metrics = pickle.load(f)

# Accuracy
st.subheader("Test Accuracy")
st.write(f"**Test Accuracy:** {metrics['accuracy']*100:.2f}%")

# Class Distribution
st.subheader("Class Distribution (Bar Chart)")
counts = metrics['class_counts']
st.bar_chart({labels[i]: counts[i] for i in range(len(labels))})

# Confusion Matrix Heatmap
st.subheader("Confusion Matrix (Heatmap)")
cm = metrics['confusion_matrix']
fig, ax = plt.subplots()
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(np.arange(len(labels)))
ax.set_yticks(np.arange(len(labels)))
ax.set_xticklabels(labels)
ax.set_yticklabels(labels)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
st.pyplot(fig)

# Classification Report
st.subheader("Classification Report")
if 'y_test' in metrics and 'y_pred' in metrics:
    y_test = np.array(metrics['y_test'])
    y_pred = np.array(metrics['y_pred'])
    report = classification_report(y_test, y_pred, target_names=labels, output_dict=True)
    st.table(pd.DataFrame(report).transpose())
else:
    st.info("Classification report not available. Please save y_test and y_pred in metrics.pkl.")

# ROC Curve
st.subheader("ROC Curve")
if 'y_test' in metrics and 'y_score' in metrics:
    y_test = np.array(metrics['y_test'])
    y_score = np.array(metrics['y_score'])
    fpr, tpr, thresholds = roc_curve(y_test, y_score)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, color='navy', lw=2, label=f'ROC (AUC = {roc_auc:.2f})')
    ax.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('SVM ROC Curve')
    ax.legend(loc="lower right")
    st.pyplot(fig)
else:
    st.info("ROC curve not available. Please save y_score in metrics.pkl during training.")
