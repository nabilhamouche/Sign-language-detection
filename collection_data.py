import os
import cv2
import mediapipe as mp
import numpy as np
import pickle

# Define the directory to store the data
DATA_DIR = './data'  # Replace with your data directory
ACTIONS = ['hello', 'thank you', 'goodbye']  # Add your actions here
SEQUENCE_LENGTH = 30  # Number of frames per sequence
NO_SEQUENCES = 30  # Number of sequences per action

# Initialize MediaPipe Holistic model
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
holistic = mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Function to perform MediaPipe detection
def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert to RGB
    image.flags.writeable = False  # Image is no longer writeable
    results = model.process(image)  # Make prediction
    image.flags.writeable = True  # Image is now writeable
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)  # Convert back to BGR
    return image, results

# Function to extract keypoints from results
def extract_keypoints(results):
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33 * 4)
    face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(468 * 3)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21 * 3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21 * 3)
    return np.concatenate([pose, face, lh, rh])

# Function to draw styled landmarks
def draw_styled_landmarks(image, results):
    # Draw face landmarks
    if results.face_landmarks:
        mp_drawing.draw_landmarks(image, results.face_landmarks, mp_holistic.FACEMESH_TESSELATION)
    # Draw pose landmarks
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
    # Draw left hand landmarks
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
    # Draw right hand landmarks
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

# Initialize lists to store data
sequences = []  # To store sequences of keypoints
labels = []  # To store corresponding labels

# Loop through actions
for action in ACTIONS:
    action_dir = os.path.join(DATA_DIR, action)
    if not os.path.exists(action_dir):
        print(f"Directory for action '{action}' not found. Skipping...")
        continue

    print(f'Collecting data for action: {action}')

    # Loop through sequences (videos)
    for sequence in range(NO_SEQUENCES):
        sequence_dir = os.path.join(action_dir, str(sequence))
        if not os.path.exists(sequence_dir):
            print(f"Sequence {sequence} for action '{action}' not found. Skipping...")
            continue

        sequence_keypoints = []  # To store keypoints for the current sequence

        # Loop through frames in the sequence
        for frame_num in range(SEQUENCE_LENGTH):
            frame_path = os.path.join(sequence_dir, f'{frame_num}.jpg')
            if not os.path.exists(frame_path):
                print(f"Frame {frame_num} in sequence {sequence} for action '{action}' not found. Skipping...")
                break

            # Read the frame
            frame = cv2.imread(frame_path)
            if frame is None:
                print(f"Error: Could not read frame {frame_path}")
                continue

            # Perform MediaPipe detection
            image, results = mediapipe_detection(frame, holistic)

            # Draw landmarks on the frame (for visualization only)
            draw_styled_landmarks(image, results)

            # Extract keypoints
            keypoints = extract_keypoints(results)
            sequence_keypoints.append(keypoints)


        # Add the sequence to the dataset
        if len(sequence_keypoints) == SEQUENCE_LENGTH:
            sequences.append(sequence_keypoints)
            labels.append(ACTIONS.index(action))

# Release OpenCV windows
cv2.destroyAllWindows()

# Convert lists to numpy arrays
sequences = np.array(sequences)
labels = np.array(labels)

# Save data to a pickle file
data = {
    'sequences': sequences,
    'labels': labels
}

with open('data.pickle', 'wb') as f:
    pickle.dump(data, f)

print("Data collection complete. Keypoints and labels saved to data.pickle.")