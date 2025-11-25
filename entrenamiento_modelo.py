# -*- coding: utf-8 -*-
"""
ARCHIVO 1: ENTRENAMIENTO DEL MODELO
Ejecutar UNA SOLA VEZ para crear modelo_neumonia.h5
"""
import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models

# ----------------------------------------------------------
# 1. RUTAS CORREGIDAS - SOLO TRAIN Y TEST
# ----------------------------------------------------------
base_dir = r"C:\Users\juanf\OneDrive\Escritorio\Deteccion de Neumonia\Dataset\chest_xray"
train_dir = os.path.join(base_dir, "train")
test_dir  = os.path.join(base_dir, "test")

print("Rutas cargadas:")
print(f"Train: {train_dir} - Existe: {os.path.exists(train_dir)}")
print(f"Test: {test_dir} - Existe: {os.path.exists(test_dir)}")

# ----------------------------------------------------------
# 2. PREPROCESAMIENTO - CREAR VALIDACIÓN DESDE TRAIN
# ----------------------------------------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,  # 20% para validación
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1./255)

# Generadores de datos1
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(150, 150),
    batch_size=32,
    class_mode="binary",
    subset='training'  # 80% para entrenamiento
)

val_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(150, 150),
    batch_size=32,
    class_mode="binary",
    subset='validation'  # 20% para validación
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(150, 150),
    batch_size=32,
    class_mode="binary"
)

print(f"\nImágenes de entrenamiento: {train_generator.samples}")
print(f"Imágenes de validación: {val_generator.samples}")
print(f"Imágenes de test: {test_generator.samples}")

# ----------------------------------------------------------
# 3. MODELO CNN
# ----------------------------------------------------------
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation="relu", input_shape=(150,150,3)),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(64, (3,3), activation="relu"),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(128, (3,3), activation="relu"),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(128, (3,3), activation="relu"),
    layers.MaxPooling2D(2,2),
    layers.Flatten(),
    layers.Dense(512, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(1, activation="sigmoid")
])

model.compile(
    loss="binary_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

model.summary()

# ----------------------------------------------------------
# 4. ENTRENAMIENTO CON CALLBACKS
# ----------------------------------------------------------
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

callbacks = [
    EarlyStopping(patience=5, restore_best_weights=True),
    ReduceLROnPlateau(factor=0.2, patience=3)
]

print("\nIniciando entrenamiento...")
history = model.fit(
    train_generator,
    epochs=20,
    validation_data=val_generator,
    callbacks=callbacks
)

# ----------------------------------------------------------
# 5. EVALUACIÓN EN TEST
# ----------------------------------------------------------
print("\nEvaluando en conjunto de test...")
test_loss, test_acc = model.evaluate(test_generator)
print(f"Precisión en test: {test_acc:.4f}")

# ----------------------------------------------------------
# 6. GUARDAR MODELO
# ----------------------------------------------------------
model.save("modelo_neumonia.h5")
print("Modelo guardado como modelo_neumonia.h5")

# ----------------------------------------------------------
# 7. GRÁFICAS DE EVOLUCIÓN
# ----------------------------------------------------------
import matplotlib.pyplot as plt

# Gráfica de precisión
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Precisión Entrenamiento')
plt.plot(history.history['val_accuracy'], label='Precisión Validación')
plt.title('Precisión del Modelo')
plt.xlabel('Época')
plt.ylabel('Precisión')
plt.legend()

# Gráfica de pérdida
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Pérdida Entrenamiento')
plt.plot(history.history['val_loss'], label='Pérdida Validación')
plt.title('Pérdida del Modelo')
plt.xlabel('Época')
plt.ylabel('Pérdida')
plt.legend()

plt.tight_layout()
plt.savefig('evolucion_entrenamiento.png')
plt.show()