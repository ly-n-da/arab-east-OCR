import cv2
import numpy as np
import pytesseract
from PIL import Image
import os
import re
import codecs

# --- CONFIGURATION ---
IMAGE_PATH = "C:/Users/Cli/Downloads/AR.jpeg"
EAST_MODEL_PATH = "C:/Users/Cli/Downloads/frozen_east_text_detection.pb"
MIN_CONFIDENCE = 0.2  # Réduit pour détecter plus de régions
LANG = 'ara'  # Langue pour Tesseract

# --- FONCTIONS AMÉLIORÉES ---

def preprocess_for_ocr(image):
    """Prétraitement optimisé pour l'OCR du texte arabe."""
    # Conversion en niveaux de gris
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Amélioration du contraste avec CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    
    # Réduction du bruit
    gray = cv2.medianBlur(gray, 3)
    
    # Binarisation adaptative
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                  cv2.THRESH_BINARY, 11, 2)
    
    # Dilatation légère pour connecter les caractères arabes
    kernel = np.ones((2, 2), np.uint8)
    processed = cv2.dilate(binary, kernel, iterations=1)
    
    return processed

def decode_predictions(scores, geometry):
    """Fonction inchangée pour décoder les prédictions du modèle EAST."""
    (numRows, numCols) = scores.shape[2:4]
    rects = []
    confidences = []
    for y in range(0, numRows):
        scoresData = scores[0, 0, y]
        xData0 = geometry[0, 0, y]
        xData1 = geometry[0, 1, y]
        xData2 = geometry[0, 2, y]
        xData3 = geometry[0, 3, y]
        anglesData = geometry[0, 4, y]
        for x in range(0, numCols):
            if scoresData[x] < MIN_CONFIDENCE:
                continue
            (offsetX, offsetY) = (x * 4.0, y * 4.0)
            angle = anglesData[x]
            cos = np.cos(angle)
            sin = np.sin(angle)
            h = xData0[x] + xData2[x]
            w = xData1[x] + xData3[x]
            endX = int(offsetX + (cos * xData1[x]) + (sin * xData2[x]))
            endY = int(offsetY - (sin * xData1[x]) + (cos * xData2[x]))
            startX = int(endX - w)
            startY = int(endY - h)
            rects.append((startX, startY, endX, endY))
            confidences.append(scoresData[x])
    return (rects, confidences)

def ocr_with_multiple_configs(image, lang='ara'):
    """
    Tente l'OCR avec plusieurs configurations (PSM) et retourne le meilleur résultat.
    Inclut des modes pour le texte vertical.
    """
    # Prétraiter l'image pour de meilleurs résultats
    processed_img = preprocess_for_ocr(image)
    
    # Différents modes de segmentation de page (PSM) à essayer
    # PSM 5 est crucial pour le texte vertical.
    configs = [
        (r'--oem 3 --psm 6', 'Bloc de texte uniforme'),
        (r'--oem 3 --psm 4', 'Colonne unique de texte'),
        (r'--oem 3 --psm 3', 'Page entièrement automatique'),
        (r'--oem 3 --psm 5', 'Bloc de texte vertical uniforme'), # Très important ici
        (r'--oem 3 --psm 11', 'Texte épars'),
    ]
    
    best_result = ""
    best_config_name = ""
    
    for config, name in configs:
        try:
            text = pytesseract.image_to_string(processed_img, config=config, lang=lang)
            # Nettoyer le texte : remplacer les espaces multiples par un seul et enlever les espaces aux extrémités
            cleaned_text = re.sub(r'\s+', ' ', text).strip()
            
            # Heuristique : on considère que le meilleur résultat est le plus long et le plus structuré
            if len(cleaned_text) > len(best_result):
                best_result = cleaned_text
                best_config_name = name
        except Exception as e:
            # print(f"Erreur avec la configuration '{name}': {e}")
            continue
            
    # print(f"Meilleur résultat obtenu avec la configuration : {best_config_name}")
    return best_result

def extract_text_comprehensive(image, boxes, rects, rW, rH):
    """Extraction de texte complète utilisant plusieurs approches."""
    all_detected_text = []
    
    # Approche 1: Utiliser les boîtes détectées par EAST
    if len(boxes) > 0:
        for i in boxes.flatten():
            (startX, startY, endX, endY) = rects[i]
            startX = int(startX * rW)
            startY = int(startY * rH)
            endX = int(endX * rW)
            endY = int(endY * rH)
            
            # Agrandir légèrement la région pour s'assurer que tout le texte est inclus
            startX = max(0, startX - 5)
            startY = max(0, startY - 5)
            endX = min(image.shape[1], endX + 5)
            endY = min(image.shape[0], endY + 5)
            
            roi = image[startY:endY, startX:endX]
            
            # Utiliser notre fonction améliorée pour l'OCR
            text = ocr_with_multiple_configs(roi, LANG)
            if text:
                all_detected_text.append(text)
                cv2.rectangle(image, (startX, startY), (endX, endY), (0, 255, 0), 2)
    
    # Approche 2: OCR sur l'image entière
    print("Tentative d'OCR sur l'image entière...")
    full_text = ocr_with_multiple_configs(image, LANG)
    if full_text and full_text not in all_detected_text:
        all_detected_text.append(full_text)
    
    # Approche 3: OCR sur l'image pivotée (pour le texte vertical)
    print("Tentative d'OCR sur l'image pivotée...")
    rotated_image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    rotated_text = ocr_with_multiple_configs(rotated_image, LANG)
    if rotated_text and rotated_text not in all_detected_text:
        all_detected_text.append(rotated_text)
    
    return all_detected_text, image

# --- SCRIPT PRINCIPAL ---

# Charger l'image originale
image = cv2.imread(IMAGE_PATH)
if image is None:
    print(f"Erreur : Impossible de charger l'image à l'emplacement {IMAGE_PATH}")
    exit()

print("Début de l'extraction de texte...")

# Approche multi-échelle pour la détection de texte
all_boxes = []
all_rects = []
all_confidences = []

# Essayons différentes échelles pour la détection
for scale in [0.8, 1.0, 1.2]:
    scaled_image = cv2.resize(image, None, fx=scale, fy=scale)
    (scaledH, scaledW) = scaled_image.shape[:2]
    (newW, newH) = (320, 320)
    rW = scaledW / float(newW)
    rH = scaledH / float(newH)
    
    # Redimensionner pour le modèle EAST
    resized_image = cv2.resize(scaled_image, (newW, newH))
    blob = cv2.dnn.blobFromImage(resized_image, 1.0, (newW, newH), 
                                (123.68, 116.78, 103.94), swapRB=True, crop=False)
    
    # Détecter le texte avec EAST
    net = cv2.dnn.readNet(EAST_MODEL_PATH)
    net.setInput(blob)
    (scores, geometry) = net.forward(["feature_fusion/Conv_7/Sigmoid", "feature_fusion/concat_3"])
    (rects, confidences) = decode_predictions(scores, geometry)
    
    # Appliquer NMS (Non-Maximum Suppression)
    boxes = cv2.dnn.NMSBoxes(rects, confidences, MIN_CONFIDENCE, 0.4)
    
    # Ajouter les résultats à nos listes
    if len(boxes) > 0:
        for i in boxes.flatten():
            # Ajuster les coordonnées à l'échelle originale
            (startX, startY, endX, endY) = rects[i]
            startX = int(startX * rW / scale)
            startY = int(startY * rH / scale)
            endX = int(endX * rW / scale)
            endY = int(endY * rH / scale)
            
            all_rects.append((startX, startY, endX, endY))
            all_confidences.append(confidences[i])

# Appliquer NMS sur toutes les boîtes détectées
if all_rects:
    boxes = cv2.dnn.NMSBoxes(all_rects, all_confidences, MIN_CONFIDENCE, 0.3)
else:
    boxes = []

# Extraire le texte avec plusieurs approches
all_detected_text, result_image = extract_text_comprehensive(image.copy(), boxes, all_rects, 1.0, 1.0)

# Afficher le texte extrait dans la console (avec gestion d'encodage)
print("\n--- Texte extrait (aperçu) ---")
for text in all_detected_text:
    try:
        print(text)
    except UnicodeEncodeError:
        # Si l'impression échoue, afficher une représentation hexadécimale
        print(f"[Texte non affichable: {text.encode('utf-8').hex()}]")
print("----------------------------")

# Sauvegarder le texte extrait dans un fichier avec l'encodage UTF-8 (correction de l'erreur d'encodage)
output_filename = "texte_arabe_complet.txt"
try:
    # Utilisation de codecs pour garantir l'encodage UTF-8
    with codecs.open(output_filename, "w", encoding="utf-8") as f:
        # Joindre toutes les lignes de texte trouvées avec un saut de ligne
        f.write("\n".join(all_detected_text))
    print(f"\nOpération terminée ! Le texte a été sauvegardé dans le fichier : {output_filename}")
except Exception as e:
    print(f"Erreur lors de l'écriture dans le fichier : {e}")
    
    # Solution de secours : essayer avec errors='ignore'
    try:
        with open(output_filename, "w", encoding="utf-8", errors='ignore') as f:
            f.write("\n".join(all_detected_text))
        print(f"\nOpération terminée avec errors='ignore' ! Le texte a été sauvegardé dans le fichier : {output_filename}")
    except Exception as e2:
        print(f"Erreur même avec errors='ignore' : {e2}")

# Afficher l'image pour vérification
cv2.imshow("Détection et Lecture de Texte Arabe", result_image)
cv2.waitKey(0)
cv2.destroyAllWindows()