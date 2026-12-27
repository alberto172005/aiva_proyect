import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# Cargar los datos, el modelo y las clases
with open("../data/raw/v1.1/mvtec_screws.json") as f:
    data = json.load(f)

with open("../models/classes.json", "r") as f:
    classes = json.load(f)

model = load_model("../models/best_model.keras")

# Obtener los bounding boxes de los objetos detectados en la imagen
def recortar_pieza(img, bbox):
    row, col, w, h, phi = bbox

    # Enderezamos la pieza girando la imagen alrededor de su centro
    M = cv2.getRotationMatrix2D((col, row), -np.degrees(phi), 1.0)
    rot = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT)

    # Recorte alrededor del centro (un poco más grande para no cortar la pieza)
    w, h = int(w + 10), int(h + 10)
    x, y = int(col - w / 2), int(row - h / 2)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(rot.shape[1], x + w), min(rot.shape[0], y + h)
    recorte = rot[y0:y1, x0:x1]

    # Todas las imágenes a 224x224 para la CNN
    return cv2.resize(recorte, (224, 224))

def clasificar_piezas(img, anotaciones):
    # BGR -> RGB y normalización igual que en entrenamiento
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    X = np.array([recortar_pieza(img_rgb, a['bbox']) for a in anotaciones], dtype='float32') / 255.0

    # Clasificar cada pieza de la imagen
    probs = model.predict(X)
    preds = [classes[i] for i in probs.argmax(axis=1)]

    return preds, probs

# Ejemplo de uso

# Cargar una imagen cualquiera
img = cv2.imread("../data/raw/v1.1/images/screws_200.png")

# Comprobar las predicciones con las etiquetas de la imagen 200 (he utilizado una imagen de test para no utilizar una imagen que haya visto el modelo durante el entrenamiento). 
# Además, he intentado buscar una imagen en la que se haya cometido algún error de clasificación para ver cómo se ve el resultado en la imagen.
nombres = {c['id']: c['name'] for c in data['categories']}
anotaciones = [a for a in data['annotations'] if a['image_id'] == 200]

preds, probs = clasificar_piezas(img, anotaciones)

img_resultado = img.copy()
aciertos = 0
for a, pred, prob in zip(anotaciones, preds, probs):
    real = nombres[a['category_id']]
    ok = (pred == real)
    aciertos += ok

    row, col, w, h, phi = a['bbox']
    pts = cv2.boxPoints(((col, row), (w, h), -np.degrees(phi))).astype(int)
    color = (0, 255, 0) if ok else (0, 0, 255)
    cv2.polylines(img_resultado, [pts], True, color, 4)

print(f"Aciertos: {aciertos}/{len(anotaciones)}")

plt.figure(figsize=(12, 9))
plt.imshow(cv2.cvtColor(img_resultado, cv2.COLOR_BGR2RGB))
plt.title(f"Imagen 200: {aciertos}/{len(anotaciones)} aciertos")
plt.axis('off')
plt.tight_layout()
plt.show()

