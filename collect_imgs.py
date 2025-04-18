import os
import cv2


DATA_DIR = './data'


os.makedirs(DATA_DIR, exist_ok=True)


NUM_CLASSES = 33
IMAGES_PER_CLASS = 100


cap = cv2.VideoCapture(0)


for class_id in range(NUM_CLASSES):
    class_path = os.path.join(DATA_DIR, str(class_id))
    os.makedirs(class_path, exist_ok=True)

    print(f'\nCollecting data for class {class_id}')

    
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        cv2.putText(frame, 'Ready? Press "Q" to start...', (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        cv2.imshow('frame', frame)

        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

    
    for img_num in range(IMAGES_PER_CLASS):
        ret, frame = cap.read()
        if not ret:
            continue
        cv2.imshow('frame', frame)
        cv2.imwrite(os.path.join(class_path, f'{img_num}.jpg'), frame)
        cv2.waitKey(25)


cap.release()
cv2.destroyAllWindows()
