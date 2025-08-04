# #1
# import os
# import mediapipe as mp
# import cv2
# import matplotlib.pyplot as plt
# import pickle
# import pandas as pd
# import numpy as np
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score
# import shutil
# import random
# from tensorflow.keras.preprocessing.image import ImageDataGenerator
# import json
#
# #2
# mp_hands = mp.solutions.hands
# mp_drawing = mp.solutions.drawing_utils
# mp_drawing_styles = mp.solutions.drawing_styles
# hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.9)
#
# #3
# #Tạo tập dữ liệu mới: 3000 ảnh mỗi lớp, bỏ lớp "Space"
# original_train_dir = "/kaggle/input/american-sign-language/ASL_Dataset/Train"
# filtered_train_dir = "/kaggle/working/Train_3000_2"
# os.makedirs(filtered_train_dir, exist_ok=True)
# target_per_class = 3000
#
# for label in sorted(os.listdir(original_train_dir)):
#     if label == "Space":
#         continue
#
#     label_path = os.path.join(original_train_dir, label)
#     if not os.path.isdir(label_path):
#         continue
#
#     target_label_dir = os.path.join(filtered_train_dir, label)
#     os.makedirs(target_label_dir, exist_ok=True)
#
#     all_images = [f for f in os.listdir(label_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
#     selected_images = random.sample(all_images, min(target_per_class, len(all_images)))
#
#     for img_name in selected_images:
#         shutil.copy(os.path.join(label_path, img_name), os.path.join(target_label_dir, img_name))
#
#     print(f" {label}: {len(selected_images)} ảnh đã sao chép")
#
# #4
# train_dir = '/kaggle/working/Train_3000_2'
#
# train_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.15)
#
# train_generator = train_datagen.flow_from_directory(
#     train_dir,
#     target_size=(224, 224),
#     batch_size=32,
#     class_mode='categorical',
#     subset='training'
# )
#
# #5
# data_dir = '/kaggle/working/Train_3000_2'
# data = []
# labels = []
#
# for label in sorted(os.listdir(data_dir)):
#     class_path = os.path.join(data_dir, label)
#
#     for img_name in os.listdir(class_path):
#         img_path = os.path.join(class_path, img_name)
#         img = cv2.imread(img_path)
#         img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#
#         results = hands.process(img_rgb)
#
#         if results.multi_hand_landmarks:
#             for hand_landmarks in results.multi_hand_landmarks:
#                 data_aux = []
#                 for point in hand_landmarks.landmark:
#                     data_aux.append(point.x)
#                     data_aux.append(point.y)
#
#                 data.append(data_aux)
#                 labels.append(label)
#
#     print(f"Đã xử lý xong label: {label} – Tổng số ảnh: {len(os.listdir(class_path))}")
#
#
# #6
# data_dir = '/kaggle/working/Train_3000_2'
#
# for label in sorted(os.listdir(data_dir)):
#     class_path = os.path.join(data_dir, label)
#     first_img = os.listdir(class_path)[0]
#     img_path = os.path.join(class_path, first_img)
#
#     img = cv2.imread(img_path)
#     img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#
#     results = hands.process(img_rgb)
#     if results.multi_hand_landmarks:
#         for hand_landmarks in results.multi_hand_landmarks:
#             mp_drawing.draw_landmarks(
#                 img_rgb,
#                 hand_landmarks,
#                 mp_hands.HAND_CONNECTIONS,
#                 mp_drawing_styles.get_default_hand_landmarks_style(),
#                 mp_drawing_styles.get_default_hand_connections_style()
#             )
#
#     plt.figure()
#     plt.title(label)
#     plt.imshow(img_rgb)
#     plt.axis('off')
#     plt.show()
#
# hands.close()
#
# #7
# with open('data.pickle', 'wb') as f:
#     pickle.dump({'data': data, 'labels': labels}, f)
#
# #8
# X_train, X_test, y_train, y_test = train_test_split(np.array(data), labels, test_size=0.15, random_state=22, shuffle=True)
#
# #9
# model = RandomForestClassifier(random_state=22)
# model.fit(X_train, y_train)
#
# #10
# pred = model.predict(X_test)
# accuracy = accuracy_score(y_test, pred)
# print(f"Accuracy: {accuracy:.4f}")
#
# #11
# from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
# import matplotlib.pyplot as plt
# import seaborn as sns
# import numpy as np
#
# # --- Confusion Matrix ---
# cm = confusion_matrix(y_test, pred)
# labels = sorted(set(y_test))  # Danh sách nhãn lớp
#
# plt.figure(figsize=(10, 8))
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
# plt.xlabel('Predicted')
# plt.ylabel('Actual')
# plt.title('Confusion Matrix')
# plt.show()
#
# # --- Classification Report ---
# print("Classification Report:")
# print(classification_report(y_test, pred))
#
# # --- Feature Importance ---
# importances = model.feature_importances_
# indices = np.argsort(importances)[::-1]
#
# plt.figure(figsize=(12, 6))
# plt.title("Top 20 Important Features")
# plt.bar(range(20), importances[indices[:20]], align='center')
# plt.xlabel("Feature Index")
# plt.ylabel("Importance Score")
# plt.show()
#
# #12
# with open('model.p', 'wb') as f:
#     pickle.dump({'model': model}, f)
#
# #13
# with open('class_indices.json', 'w') as f:
#     json.dump(train_generator.class_indices, f)