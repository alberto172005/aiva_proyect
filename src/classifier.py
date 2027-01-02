import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

def cargar_modelo(file_data, file_clases, file_modelo):
    # Cargar los dtos, el modelo y las clases
    with open(file_data) as f:
        data = json.load(f)

    with open(file_clases, "r") as f:
        classes = json.load(f)

    model = load_model(file_modelo)

    return data, classes, model


def recortar_pieza(img, bbox):
    # Obtener los bounding boxes de los objetos detectados en la imagen
    row, col, w, h, phi = bbox

    # Enderezar la pieza girando la imagen alrededor de su centro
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

def clasificar_piezas(img, anotaciones, model, classes):
    # BGR -> RGB y normalización igual que en entrenamiento
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    X = np.array([recortar_pieza(img_rgb, a['bbox']) for a in anotaciones], dtype='float32') / 255.0

    # Clasificar cada pieza de la imagen
    probs = model.predict(X)
    preds = [classes[i] for i in probs.argmax(axis=1)]

    return preds, probs

def visualizar_resultados(img, anotaciones, preds, probs, nombres):
    # Visualizar resultados de la clasificación con una imagen de ejemplo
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
        cv2.putText(img_resultado, pred, (int(col - w / 2), max(15, int(row - h / 2) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    plt.figure(figsize=(12, 9))
    plt.imshow(cv2.cvtColor(img_resultado, cv2.COLOR_BGR2RGB))
    plt.title(f"Aciertos: {aciertos}/{len(anotaciones)}")
    plt.axis('off')
    plt.tight_layout()
    plt.show()

