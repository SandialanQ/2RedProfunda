# Red Densa en Keras - Tarea

from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt
import numpy as np

# Carga de datos
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalizar y aplanar
x_train = x_train.reshape(-1, 784).astype("float32") / 255.0
x_test = x_test.reshape(-1, 784).astype("float32") / 255.0

# One-hot encoding
y_train = keras.utils.to_categorical(y_train, 10)
y_test = keras.utils.to_categorical(y_test, 10)

# Parte (a): Red equivalente a la tarea anterior
model_a = keras.Sequential([
    layers.Input(shape=(784,)),
    layers.Dense(30, activation="sigmoid"),
    layers.Dense(10, activation="sigmoid")
])

model_a.compile(
    loss="mean_squared_error",
    optimizer=keras.optimizers.SGD(learning_rate=3.0),
    metrics=["accuracy"]
)

history_a = model_a.fit(
    x_train, y_train,
    epochs=30,
    batch_size=10,
    validation_data=(x_test, y_test),
    verbose=2
)

# Parte (b): Experimentos de mejora (sin regularización)

# Experimento 1 más neuronas
model_b1 = keras.Sequential([
    layers.Input(shape=(784,)),
    layers.Dense(64, activation="sigmoid"),
    layers.Dense(10, activation="sigmoid")
])

model_b1.compile(
    loss="categorical_crossentropy",
    optimizer="sgd",
    metrics=["accuracy"]
)

history_b1 = model_b1.fit(
    x_train, y_train,
    epochs=20,
    batch_size=32,
    validation_data=(x_test, y_test),
    verbose=2
)

# Experimento 2 más capas y ReLU
model_b2 = keras.Sequential([
    layers.Input(shape=(784,)),
    layers.Dense(128, activation="relu"),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax")
])

model_b2.compile(
    loss="categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

history_b2 = model_b2.fit(
    x_train, y_train,
    epochs=20,
    batch_size=32,
    validation_data=(x_test, y_test),
    verbose=2
)

# Experimento 3 optimizador RMSprop
model_b3 = keras.Sequential([
    layers.Input(shape=(784,)),
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax")
])

model_b3.compile(
    loss="categorical_crossentropy",
    optimizer="rmsprop",
    metrics=["accuracy"]
)

history_b3 = model_b3.fit(
    x_train, y_train,
    epochs=20,
    batch_size=32,
    validation_data=(x_test, y_test),
    verbose=2
)
# Parte (c): Regularizaciones en la mejor red (supongamos model_b2)

def build_model_with_regularization(reg=None, dropout=None):
    model = keras.Sequential([
        layers.Input(shape=(784,)),
        layers.Dense(128, activation="relu", kernel_regularizer=reg),
    ])
    if dropout:
        model.add(layers.Dropout(dropout))
    model.add(layers.Dense(10, activation="softmax"))
    
    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"]
    )
    return model

# 1. L1

model_c1 = build_model_with_regularization(regularizers.l1(0.001))
history_c1 = model_c1.fit(x_train, y_train, epochs=20, batch_size=32, validation_data=(x_test, y_test), verbose=2)

# 2. L2


model_c2 = build_model_with_regularization(regularizers.l2(0.001))
history_c2 = model_c2.fit(x_train, y_train, epochs=20, batch_size=32, validation_data=(x_test, y_test), verbose=2)

# 3. L1-L2


model_c3 = build_model_with_regularization(regularizers.l1_l2(l1=0.001, l2=0.001))
history_c3 = model_c3.fit(x_train, y_train, epochs=20, batch_size=32, validation_data=(x_test, y_test), verbose=2)

# 4. Dropout


model_c4 = build_model_with_regularization(None, dropout=0.5)
history_c4 = model_c4.fit(x_train, y_train, epochs=20, batch_size=32, validation_data=(x_test, y_test), verbose=2)

# 5. Dropout + L1-L2


model_c5 = build_model_with_regularization(regularizers.l1_l2(l1=0.001, l2=0.001), dropout=0.5)
history_c5 = model_c5.fit(x_train, y_train, epochs=20, batch_size=32, validation_data=(x_test, y_test), verbose=2)

# Función para graficar accuracy y pérdida

def plot_history(history, title):
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(history.history['accuracy'], label='train')
    plt.plot(history.history['val_accuracy'], label='val')
    plt.title(f'{title} - Accuracy')
    plt.legend()
    
    plt.subplot(1,2,2)
    plt.plot(history.history['loss'], label='train')
    plt.plot(history.history['val_loss'], label='val')
    plt.title(f'{title} - Loss')
    plt.legend()
    plt.show()

# Ejemplo de graficado
plot_history(history_a, "Parte (a)")