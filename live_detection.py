import tensorflow as tf
import cv2
import mediapipe as mp
import numpy as np
from sklearn.preprocessing import StandardScaler

# Load the trained model
model = tf.keras.models.load_model('action_recognition_model.h5')

# Define the actions and colors for visualization
actions = ['hello', 'thank you', 'goodbye']
colors = [(245, 117, 16), (117, 245, 16), (16, 117, 245)]

# Function to visualize probabilities
def prob_viz(res, actions, input_frame, colors):
    output_frame = input_frame.copy()
    for num, prob in enumerate(res):
        cv2.rectangle(output_frame, (0, 60 + num * 40), (int(prob * 100), 90 + num * 40), colors[num], -1)
        cv2.putText(output_frame, actions[num], (0, 85 + num * 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
    return output_frame

# Initialize MediaPipe Holistic model
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results

def draw_styled_landmarks(image, results):
    if results.face_landmarks:
        mp_drawing.draw_landmarks(image, results.face_landmarks, mp_holistic.FACEMESH_TESSELATION)
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

def extract_keypoints(results):
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33 * 4)
    face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(468 * 3)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21 * 3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21 * 3)
    return np.concatenate([pose, face, lh, rh])

sequence = []
predictions = []
threshold = 0.3
display_action = "Waiting..."  # Default display text

cap = cv2.VideoCapture(0)

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        image, results = mediapipe_detection(frame, holistic)
        draw_styled_landmarks(image, results)
        
        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
        sequence = sequence[-30:]

        if len(sequence) == 30:
            sequence_array = np.array(sequence)
            
            if sequence_array.ndim == 2:
                sequence_array = np.expand_dims(sequence_array, axis=0)  # Ensure 3D shape

            num_sequences, sequence_length, num_keypoints = sequence_array.shape
            sequences_reshaped = sequence_array.reshape(-1, num_keypoints)

            scaler = StandardScaler()
            sequences_normalized = scaler.fit_transform(sequences_reshaped)
            sequences_normalized = sequences_normalized.reshape(num_sequences, sequence_length, num_keypoints)

            res = model.predict(sequences_normalized)[0]

            predicted_action = actions[np.argmax(res)]
            predictions.append(np.argmax(res))

            # Smooth predictions by checking stability over last few frames
            if len(predictions) > 10:
                most_common_prediction = np.bincount(predictions[-10:]).argmax()
                if most_common_prediction == np.argmax(res) and res[most_common_prediction] > threshold:
                    display_action = actions[most_common_prediction]

            # Keep display text fixed for readability
            cv2.rectangle(image, (0, 0), (640, 40), (245, 117, 16), -1)
            cv2.putText(image, display_action, (20, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow('OpenCV Feed', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
