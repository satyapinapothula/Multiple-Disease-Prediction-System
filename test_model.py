import pickle
import numpy as np

# Load saved model
loaded_model = pickle.load(
    open("saved_models/diabetes_model.sav", "rb")
)

# Example patient data
input_data = (6,148,72,35,0,33.6,0.627,50)

# Convert to numpy array
input_data_as_numpy_array = np.asarray(input_data)

# Reshape array
input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)

# Prediction
prediction = loaded_model.predict(input_data_reshaped)

print(prediction)

if prediction[0] == 0:
    print("The person is NOT diabetic")
else:
    print("The person is diabetic")