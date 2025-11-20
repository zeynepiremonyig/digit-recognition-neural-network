import pandas as pd # To read and process data
from tensorflow.keras.utils import to_categorical # To convert labels
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout, BatchNormalization

# --------------------------------------------
# PART 1 DATA PREPARATION
# --------------------------------------------

# Read data from file
train_df = pd.read_csv("mnist_train.csv")
test_df = pd.read_csv("mnist_test.csv")

#Separate visual data and labels
X_train = train_df.iloc[:, 1:].values  # Visual data (from column 1)
y_train = train_df.iloc[:, 0].values   # Labels (column 0)

X_test = test_df.iloc[:, 1:].values
y_test = test_df.iloc[:, 0].values

# Normalize data (bring to 0-1 range)
X_train = X_train / 255.0
X_test = X_test / 255.0

# One-hot encode tags
y_train = to_categorical(y_train, num_classes=10)
y_test = to_categorical(y_test, num_classes=10)

# --------------------------------------------
# PART 2 - MODEL ARCHITECTURE
# --------------------------------------------

# Create the model (an ordered model)
model = Sequential()

# Hidden layer: 128 neurons, ReLU activation function
model.add(Dense(256, activation='relu', input_shape=(784,)))   # more neurons
model.add(BatchNormalization())                                # normalization
model.add(Dropout(0.3))                                        # temporarily shut down 30%

# Output layer: 10 neurons, softmax activation
model.add(Dense(10, activation='softmax'))

# --------------------------------------------
# PART 3 - MODEL COMPILE & TRAIN
# --------------------------------------------

# 1. Build the model (identify learning rules)
model.compile(
    optimizer='adam',                      # Optimization algorithm (most used)
    loss='categorical_crossentropy',       # Loss function (suitable for multi-class classification)
    metrics=['accuracy']                   # Evaluation criterion (accuracy rate)
)

# Train model (fit)
model.fit(
    X_train, y_train,                      # Education data
    epochs=10,                             # Return all data 10 times (epoch)
    batch_size=32,                         # Use 32 samples per step
    validation_split=0.1,                  # Allocate 10% for validation
    verbose=2                              # Show every step of the training on screen
)

# --------------------------------------------
# PART 4 - MODEL EVALUATION
# --------------------------------------------

# Evaluate the model on test data
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=2)
# Print results on screen
print("\n🔍 TEST RESULTS")
print(f"✅ Accuracy: {test_accuracy:.4f}")
print(f"❌ Loss: {test_loss:.4f}")


import matplotlib.pyplot as plt

# Let's draw the first 5 examples
plt.figure(figsize=(10, 2))
for i in range(5):
    plt.subplot(1, 5, i+1)
    plt.imshow(X_train[i].reshape(28, 28), cmap='gray')
    plt.title(f"{y_train[i].argmax()}")
    plt.axis('off')
plt.suptitle("First 5 Education Visuals")
plt.show()

