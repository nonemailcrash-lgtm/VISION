import cv2
import numpy as np
import pyautogui
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

screen_w, screen_h = pyautogui.size()

base_options = python.BaseOptions(model_asset_path="face_landmarker.task")
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)
detector = vision.FaceLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

LEFT_EYE = [33, 133]
BLINK_TOP = 159
BLINK_BOTTOM = 145

def dist(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

timestamp = 0

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    results = detector.detect_for_video(mp_image, timestamp)
    timestamp += 33

    if results.face_landmarks:
        face = results.face_landmarks[0]

        left = face[LEFT_EYE[0]]
        right = face[LEFT_EYE[1]]

        x = int((left.x + right.x) / 2 * w)
        y = int((left.y + right.y) / 2 * h)

        screen_x = np.interp(x, [0, w], [0, screen_w])
        screen_y = np.interp(y, [0, h], [0, screen_h])
        pyautogui.moveTo(screen_x, screen_y)

        blink = dist((face[BLINK_TOP].x, face[BLINK_TOP].y),
                     (face[BLINK_BOTTOM].x, face[BLINK_BOTTOM].y))

        if blink < 0.004:
            pyautogui.click()

    cv2.imshow("Eye Mouse", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
