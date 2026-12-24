
def extract_hand_features(hand_landmarks):
    """
    Extract x, y, z coordinates from 21 hand landmarks.
    Returns 63 numerical features.
    """

    features = []

    for landmark in hand_landmarks:
        features.append(landmark.x)
        features.append(landmark.y)
        features.append(landmark.z)

    return features
