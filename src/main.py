
import cv2

# 1. Access the default webcam
cap = cv2.VideoCapture(0)

# 2. Check whether webcam opened successfully
if not cap.isOpened():
    print("Error: Cannot access webcam")
    exit()

print("Webcam started! Press 'q' to quit.")

# 3. Capture video continuously
while True:
    ret, frame = cap.read()

    # 4. Check whether frame was captured
    if not ret:
        print("Error: Cannot read frame")
        break

    # 5. Display the captured frame
    cv2.imshow("NeuroNarrator - Live Webcam", frame)

    # 6. Exit when user presses q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 7. Release webcam and close windows
cap.release()
cv2.destroyAllWindows()
