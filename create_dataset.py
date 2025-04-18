import os
import pickle
import mediapipe as mp
import cv2

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

# Directory containing training images
DATA_DIR = './data'

# Lists to hold features and labels
data = []
labels = []

# Loop over each class folder
for label in os.listdir(DATA_DIR):
    class_dir = os.path.join(DATA_DIR, label)
    
    # Loop over each image in the folder
    for img_file in os.listdir(class_dir):
        img_path = os.path.join(class_dir, img_file)
        img = cv2.imread(img_path)
        if img is None:
            continue  # Skip unreadable images

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        # If a hand is detected
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                x_coords = [lm.x for lm in hand_landmarks.landmark]
                y_coords = [lm.y for lm in hand_landmarks.landmark]

                # Normalize landmarks by subtracting min x/y to shift to origin
                data_aux = []
                for lm in hand_landmarks.landmark:
                    data_aux.append(lm.x - min(x_coords))
                    data_aux.append(lm.y - min(y_coords))

                data.append(data_aux)
                labels.append(label)

# Save dataset to a pickle file
with open('data.pickle', 'wb') as f:
    pickle.dump({'data': data, 'labels': labels}, f)
