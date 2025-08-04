import cv2
import mediapipe as mp
import numpy as np
import pickle
import json

# Load mô hình đã huấn luyện và class indices
model_dict = pickle.load(open("model.p", "rb"))
model = model_dict["model"]

with open("class_indices.json", "r") as f:
    labels_dict = json.load(f)

# Chuyển từ index -> label
index_to_label = {v: k for k, v in labels_dict.items()}

# Khởi tạo MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5,
)
mp_drawing = mp.solutions.drawing_utils

# Mở webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # lật ảnh để giống gương
    h, w, c = frame.shape

    # Xử lý ảnh với MediaPipe
    results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Lấy danh sách tọa độ landmark
            landmark_list = []
            for lm in hand_landmarks.landmark:
                landmark_list.append(lm.x)
                landmark_list.append(lm.y)

            # Chuyển về numpy array và reshape
            data = np.array(landmark_list).reshape(1, -1)

            # Dự đoán bằng mô hình

            prediction = model.predict(data)
            predicted_label = model.predict(data)[0]


            # Hiển thị kết quả
            cv2.putText(frame, f"Sign: {predicted_label}", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

            # Vẽ tay
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Hand Sign Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
