import os
import random
import numpy as np
import cv2
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
import pickle

def extract_cnn_features(folder, max_images=1000, image_size=(128, 128)):
    features = []
    labels = []
    categories = {'cats': 0, 'dogs': 1}
    model = MobileNetV2(weights="imagenet", include_top=False, pooling="avg", input_shape=(128, 128, 3))

    for category in categories:
        path = os.path.join(folder, category)
        all_images = os.listdir(path)
        selected_images = random.sample(all_images, min(max_images, len(all_images)))
        for img_name in selected_images:
            img_path = os.path.join(path, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, image_size)
            arr = img_to_array(img)
            arr = np.expand_dims(arr, axis=0)
            arr = preprocess_input(arr)
            feature = model.predict(arr, verbose=0)
            features.append(feature.flatten())
            labels.append(categories[category])
    return np.array(features), np.array(labels)

train_folder = 'dataset_subset/train'
test_folder = 'dataset_subset/test'

print("Extracting CNN features for training data...")
X_train, y_train = extract_cnn_features(train_folder)
print("Extracting CNN features for test data...")
X_test, y_test = extract_cnn_features(test_folder)

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train SVM (IMPORTANT: probability=True)
print("Training SVM...")
svm = SVC(kernel='linear', probability=True)
svm.fit(X_train_scaled, y_train)

# Predict and evaluate
print("Predicting on test set...")
y_pred = svm.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f"Test Accuracy with CNN features: {accuracy * 100:.2f}%")

# Save SVM and scaler
with open('svm_model.pkl', 'wb') as f:
    pickle.dump(svm, f)
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# Get y_score for ROC curve and confidence
if hasattr(svm, 'decision_function'):
    y_score = svm.decision_function(X_test_scaled)
else:
    y_score = svm.predict_proba(X_test_scaled)[:, 1]

# Save metrics for all Streamlit graphs
cm = confusion_matrix(y_test, y_pred)
class_counts = np.bincount(y_test)
metrics = {
    'accuracy': accuracy,
    'confusion_matrix': cm,
    'class_counts': class_counts,
    'y_test': y_test,
    'y_pred': y_pred,
    'y_score': y_score
}
with open('metrics.pkl', 'wb') as f:
    pickle.dump(metrics, f)
