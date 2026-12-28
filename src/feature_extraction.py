
def extract_hand_features(hand_landmarks):
    """Extract x, y, z from 21 hand landmarks."""

    if hand_landmarks is None or len(hand_landmarks) != 21:
        raise ValueError("Expected exactly 21 hand landmarks.")

    features = []

    for landmark in hand_landmarks:
        features.extend([landmark.x, landmark.y, landmark.z])

    return features


def extract_frame_features(hand_results, pose_results, face_results):
    """
    Extract a fixed-size feature vector from one video frame.

    Both hands: 126 features
    Body pose:   99 features
    Face:       1434 features

    Total:      1659 features
    """

    features = []

    # 1. Both hands (63 features each)
    left_hand = [0.0] * 63
    right_hand = [0.0] * 63

    if hand_results.hand_landmarks:
        for index, landmarks in enumerate(hand_results.hand_landmarks):

            hand_features = extract_hand_features(landmarks)

            if hand_results.handedness and index < len(hand_results.handedness):
                label = hand_results.handedness[index][0].category_name

                if label == "Left":
                    left_hand = hand_features
                elif label == "Right":
                    right_hand = hand_features

    features.extend(left_hand)
    features.extend(right_hand)

    # 2. Body pose (33 landmarks × 3)
    pose_features = [0.0] * 99

    if pose_results.pose_landmarks:
        pose_features = []

        for landmark in pose_results.pose_landmarks[0]:
            pose_features.extend([
                landmark.x,
                landmark.y,
                landmark.z
            ])

    features.extend(pose_features)

    # 3. Face (478 landmarks × 3)
    face_features = [0.0] * 1434

    if face_results.face_landmarks:
        face_features = []

        for landmark in face_results.face_landmarks[0]:
            face_features.extend([
                landmark.x,
                landmark.y,
                landmark.z
            ])

    features.extend(face_features)

    return features
