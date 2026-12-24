
import cv2
import mediapipe as mp

from src.feature_extraction import extract_hand_features


# =====================================
# 1. MEDIAPIPE TASKS API CONFIGURATION
# =====================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode


# Configure hand detector
options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="models/hand_landmarker.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)


# =====================================
# 2. DRAW HAND LANDMARKS
# =====================================

def draw_hand_landmarks(frame, hand_landmarks):

    height, width, _ = frame.shape

    # Draw connections between landmarks
    connections = (
        mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
    )

    for connection in connections:

        start = hand_landmarks[connection.start]
        end = hand_landmarks[connection.end]

        x1 = int(start.x * width)
        y1 = int(start.y * height)

        x2 = int(end.x * width)
        y2 = int(end.y * height)

        cv2.line(
            frame,
            (x1, y1),
            (x2, y2),
            (255, 255, 255),
            2
        )

    # Draw green landmark points
    for landmark in hand_landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        cv2.circle(
            frame,
            (x, y),
            5,
            (0, 255, 0),
            -1
        )


# =====================================
# 3. START WEBCAM
# =====================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot access webcam")
    exit()

print("NeuroNarrator started!")
print("Press P to print landmark features")
print("Press Q to quit")


# =====================================
# 4. CREATE HAND DETECTOR
# =====================================

with HandLandmarker.create_from_options(options) as detector:

    last_timestamp = -1

    while True:

        # Capture webcam frame
        ret, frame = cap.read()

        if not ret:
            print("Error: Cannot read frame")
            break

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Convert frame to MediaPipe image
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Generate increasing timestamp
        timestamp_ms = max(
            int(cap.get(cv2.CAP_PROP_POS_MSEC)),
            last_timestamp + 1
        )

        last_timestamp = timestamp_ms

        # Detect hands
        results = detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        # Store extracted features
        features = []

        # =====================================
        # 5. PROCESS DETECTED HANDS
        # =====================================

        for hand_landmarks in results.hand_landmarks:

            # Draw hand skeleton
            draw_hand_landmarks(
                frame,
                hand_landmarks
            )

            # Extract 63 numerical features
            features = extract_hand_features(
                hand_landmarks
            )

            # Display feature count
            cv2.putText(
                frame,
                f"Features: {len(features)}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

        # =====================================
        # 6. DISPLAY WEBCAM
        # =====================================

        cv2.imshow(
            "NeuroNarrator - Hand Detection",
            frame
        )

        # Read keyboard input once per frame
        key = cv2.waitKey(1) & 0xFF

        # Print extracted features when P is pressed
        if key == ord('p'):

            if features:
                print("Extracted features:", features)
                print("Total features:", len(features))
            else:
                print("No hand detected!")

        # Exit when Q is pressed
        if key == ord('q'):
            break


# =====================================
# 7. RELEASE RESOURCES
# =====================================

cap.release()
cv2.destroyAllWindows()

print("NeuroNarrator stopped!")
