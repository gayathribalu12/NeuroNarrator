
import cv2
import mediapipe as mp
import numpy as np

from src.feature_extraction import extract_frame_features


BaseOptions = mp.tasks.BaseOptions
Vision = mp.tasks.vision
RunningMode = Vision.RunningMode


def extract_video_sequence(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    hand_options = Vision.HandLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path="models/hand_landmarker.task"
        ),
        running_mode=RunningMode.VIDEO,
        num_hands=2
    )

    pose_options = Vision.PoseLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path="models/pose_landmarker_lite.task"
        ),
        running_mode=RunningMode.VIDEO,
        num_poses=1
    )

    face_options = Vision.FaceLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path="models/face_landmarker.task"
        ),
        running_mode=RunningMode.VIDEO,
        num_faces=1
    )

    sequence = []
    frame_index = 0

    try:
        with Vision.HandLandmarker.create_from_options(hand_options) as hand_detector, \
             Vision.PoseLandmarker.create_from_options(pose_options) as pose_detector, \
             Vision.FaceLandmarker.create_from_options(face_options) as face_detector:

            while True:

                success, frame = cap.read()

                if not success:
                    break

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                timestamp_ms = int(frame_index * 1000 / fps)

                hand_results = hand_detector.detect_for_video(
                    mp_image, timestamp_ms
                )

                pose_results = pose_detector.detect_for_video(
                    mp_image, timestamp_ms
                )

                face_results = face_detector.detect_for_video(
                    mp_image, timestamp_ms
                )

                frame_features = extract_frame_features(
                    hand_results,
                    pose_results,
                    face_results
                )

                sequence.append(frame_features)
                frame_index += 1

    finally:
        cap.release()

    return np.array(sequence, dtype=np.float32)
