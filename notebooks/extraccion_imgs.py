# seleccionar 10 deportes
# con sus 100 imagenes para train
# imagenes test = carpetas de validation + test de los mismo deportes

# seleccionar 10 deportes
# con sus 100 imagenes para train
# imagenes test = carpetas de validation + test de los mismo deportes

import os
import shutil
from pathlib import Path

dataset_path = Path("./datos/train")

# train_path = Path("subset/train")

classes = ["boxing", "motorcycle racing", "water polo", "skydiving", "surfing", 
           "olympic wrestling", "formula 1 racing", "polo", "football", "giant slalom"]

"""
# Número de clases y de imágenes por clase
NUM_CLASSES = 10
IMAGES_PER_CLASS = 100

# --- CREAR CARPETA DE SALIDA ---
train_path.mkdir(parents=True, exist_ok=True)

# --- PROCESAR CADA CLASE ---
for cls in classes:
    src_dir = dataset_path / cls
    dst_dir = train_path / cls
    dst_dir.mkdir(parents=True, exist_ok=True)
    
    # Listar imágenes
    images = sorted([f for f in os.listdir(src_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    selected_images = images[:IMAGES_PER_CLASS]
    
    # Copiar las imágenes seleccionadas
    for img in selected_images:
        src_file = src_dir / img
        dst_file = dst_dir / img
        shutil.copy2(src_file, dst_file)
    
    print(f"Copiadas {len(selected_images)} imágenes de {cls}")

print("\n✅ Dataset reducido creado en:", train_path.resolve())
"""

val_path = Path("./datos/valid")
test_path = Path("./datos/test")

IMAGES_TRAIN = 100
IMAGES_VAL = 5
IMAGES_TEST = 5

test_output = Path("subset/test")
train_output = Path("subset/train")


test_output.mkdir(parents=True, exist_ok=True)

print("\n=== CREANDO DATASET DE TEST ===")
for cls in classes:
    dst_dir = test_output / cls
    dst_dir.mkdir(parents=True, exist_ok=True)

    # Tomar 5 de validation
    val_dir = val_path / cls
    if val_dir.exists():
        val_images = sorted([f for f in os.listdir(val_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        selected_val = val_images[:IMAGES_VAL]
        for img in selected_val:
            shutil.copy2(val_dir / img, dst_dir / img)
        print(f"📸 {len(selected_val)} imágenes copiadas desde validation/{cls}")
    else:
        print(f"⚠️  Carpeta validation no encontrada para {cls}")

    # Tomar 5 de test
    test_dir = test_path / cls
    if test_dir.exists():
        test_images = sorted([f for f in os.listdir(test_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        selected_test = test_images[:IMAGES_TEST]
        for img in selected_test:
            shutil.copy2(test_dir / img, dst_dir / img)
        print(f"📸 {len(selected_test)} imágenes copiadas desde test/{cls}")
    else:
        print(f"⚠️  Carpeta test no encontrada para {cls}")

print("\n🏁 Dataset creado exitosamente en:")
print(f" - {train_output.resolve()}")
print(f" - {test_output.resolve()}")