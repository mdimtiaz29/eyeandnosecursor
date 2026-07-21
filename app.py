import cv2
import mediapipe as mp
import pyautogui
import time
import winsound

# Variables
last_action = 0
prev_x = 0
prev_y = 0

# Camera
cam = cv2.VideoCapture(0)

# Face Mesh
face_mesh = mp.solutions.face_mesh.FaceMesh(
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Screen size
screen_w, screen_h = pyautogui.size()

while True:
    success, frame = cam.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    frame_h, frame_w, _ = frame.shape

    if results.multi_face_landmarks:

        landmarks = results.multi_face_landmarks[0].landmark

        # ==========================
        # CURSOR MOVEMENT (NOSE)
        # ==========================
        nose = landmarks[1]

        x = int(nose.x * frame_w)
        y = int(nose.y * frame_h)

        cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

        sensitivity = 2.5

        screen_x = screen_w * min(
            max((nose.x - 0.5) * sensitivity + 0.5, 0),
            1
        )

        screen_y = screen_h * min(
            max((nose.y - 0.5) * sensitivity + 0.5, 0),
            1
        )

        # Smooth movement
        curr_x = prev_x + (screen_x - prev_x) / 5
        curr_y = prev_y + (screen_y - prev_y) / 5

        pyautogui.moveTo(curr_x, curr_y)

        prev_x = curr_x
        prev_y = curr_y

        # ==========================
        # EYE BLINK DETECTION
        # ==========================
        left = [landmarks[145], landmarks[159]]
        right = [landmarks[374], landmarks[386]]

        left_distance = abs(left[0].y - left[1].y)
        right_distance = abs(right[0].y - right[1].y)

        # Draw eye landmarks
        for landmark in left:
            lx = int(landmark.x * frame_w)
            ly = int(landmark.y * frame_h)
            cv2.circle(frame, (lx, ly), 3, (0, 255, 255), -1)

        for landmark in right:
            rx = int(landmark.x * frame_w)
            ry = int(landmark.y * frame_h)
            cv2.circle(frame, (rx, ry), 3, (255, 0, 0), -1)

        current_time = time.time()

        if current_time - last_action > 1:

            # LEFT CLICK
            if left_distance < 0.008 and right_distance > 0.012:
                pyautogui.click()
                winsound.Beep(1000, 150)
                print("LEFT CLICK")
                last_action = current_time

            # RIGHT CLICK
            elif right_distance < 0.008 and left_distance > 0.012:
                pyautogui.rightClick()
                winsound.Beep(800, 150)
                print("RIGHT CLICK")
                last_action = current_time

            # DOUBLE CLICK
            elif left_distance < 0.008 and right_distance < 0.008:
                pyautogui.doubleClick()
                winsound.Beep(1200, 150)
                winsound.Beep(1200, 150)
                print("DOUBLE CLICK")
                last_action = current_time

        # Debug values
        cv2.putText(
            frame,
            f"L:{left_distance:.4f} R:{right_distance:.4f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    cv2.imshow("Eye Controlled Mouse", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cam.release()
cv2.destroyAllWindows()