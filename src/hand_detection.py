
import cv2
import mediapipe as mp

# MediaPipe Tasks API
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


# Function to draw hand skeleton
def draw_hand_landmarks(frame, hand_landmarks):

    height, width, _ = frame.shape

    # Draw connections
    connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

    for connection in connections:
        start = hand_landmarks[connection.start]
        end = hand_landmarks[connection.end]

        x1, y1 = int(start.x * width), int(start.y * height)
        x2, y2 = int(end.x * width), int(end.y * height)

        cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)

    # Draw green landmark points
    for landmark in hand_landmarks:
        x = int(landmark.x * width)
        y = int(landmark.y * height)

        cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)


# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot access webcam")
    exit()

print("NeuroNarrator hand detection started!")

# Create detector
with HandLandmarker.create_from_options(options) as detector:

    last_timestamp = -1

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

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

        # Draw hand skeleton
        for hand_landmarks in results.hand_landmarks:
            draw_hand_landmarks(frame, hand_landmarks)

        # Display output
        cv2.imshow("NeuroNarrator - Hand Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
