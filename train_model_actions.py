import pickle 
import numpy as np 
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import Sequential,Model
from tensorflow.keras.layers import LSTM, Dense, Dropout,Input

# Load data from pickle file
with open('data.pickle', 'rb') as f:
    data = pickle.load(f)

ACTIONS = ['hello', 'thank you', 'goodbye'] 

sequences = data['sequences']  # Shape: (num_sequences, sequence_length, num_keypoints)
labels = data['labels']        # Shape: (num_sequences,)


# Reshape sequences for normalization
num_sequences, sequence_length, num_keypoints = sequences.shape
sequences_reshaped = sequences.reshape(-1, num_keypoints)  # Flatten sequences for normalization

# Normalize keypoints
scaler = StandardScaler()
sequences_normalized = scaler.fit_transform(sequences_reshaped)

# Reshape back to original shape
sequences_normalized = sequences_normalized.reshape(num_sequences, sequence_length, num_keypoints)

x_train,x_test,y_train,y_test=train_test_split(sequences_normalized,labels,test_size=0.2,random_state=42)


def LSTM_Model():
    input_shape = (sequence_length, num_keypoints)
    inputs = Input(shape=input_shape)

# Add LSTM layers
    x = LSTM(64, return_sequences=True)(inputs)
    x = LSTM(128, return_sequences=True)(x)
    #x = Dropout(0.2)(x)
    x = LSTM(64, return_sequences=False)(x)
    #x = Dropout(0.2)(x)

    # Add a dense layer
    x = Dense(64, activation='relu')(x)
    x = Dense(32, activation='relu')(x)

    # Output layer
    
    outputs = Dense(len(ACTIONS), activation='softmax')(x)

    # Create the model
    model = Model(inputs, outputs)
    return model

model=LSTM_Model()

# Compile the model
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

history = model.fit(
    x_train, y_train,
    epochs=1000,
    batch_size=32,
    validation_data=(x_test, y_test)
)
# Evaluate the model
loss, accuracy = model.evaluate(x_test, y_test)
print(f"Test Loss: {loss}")
print(f"Test Accuracy: {accuracy * 100:.2f}%")

# Save the model
model.save('action_recognition_model.h5')
print("Model saved as action_recognition_model.h5")

# Load the model
#model = tf.keras.models.load_model('action_recognition_model.h5')    
    
    



