<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <title>OCR Arabe Avancé – EAST + Tesseract</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        body {
            font-family: Arial, Helvetica, sans-serif;
            background-color: #f5f7fa;
            color: #333;
            margin: 0;
            padding: 0;
            line-height: 1.6;
        }
        header {
            background-color: #1f2933;
            color: white;
            padding: 30px;
            text-align: center;
        }
        section {
            max-width: 1000px;
            margin: 25px auto;
            background: white;
            padding: 25px;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        }
        h1, h2, h3 {
            color: #1f2933;
        }
        ul {
            padding-left: 20px;
        }
        pre, code {
            background: #eef2f7;
            padding: 12px;
            border-radius: 6px;
            overflow-x: auto;
        }
        .tag {
            display: inline-block;
            background: #2563eb;
            color: white;
            padding: 4px 10px;
            border-radius: 5px;
            font-size: 12px;
            margin-right: 5px;
        }
        footer {
            background: #1f2933;
            color: white;
            text-align: center;
            padding: 15px;
            margin-top: 40px;
        }
    </style>
</head>

<body>

<header>
    <h1>📄 OCR Arabe Avancé</h1>
    <p>Détection de texte avec EAST + Reconnaissance Arabe via Tesseract</p>
    <span class="tag">Python</span>
    <span class="tag">OpenCV</span>
    <span class="tag">OCR Arabe</span>
    <span class="tag">Deep Learning</span>
</header>

<section>
    <h2>📌 Description</h2>
    <p>
        Ce projet implémente un <strong>système avancé de détection et reconnaissance
        de texte arabe</strong> à partir d’images.
        Il combine le modèle <strong>EAST (Efficient and Accurate Scene Text Detector)</strong>
        pour la localisation du texte et <strong>Tesseract OCR</strong> pour la lecture,
        avec des techniques de prétraitement optimisées pour l’arabe.
    </p>
</section>

<section>
    <h2>🚀 Fonctionnalités</h2>
    <ul>
        <li>Détection de texte avec le modèle EAST (OpenCV DNN)</li>
        <li>Reconnaissance OCR en langue arabe (Tesseract)</li>
        <li>Prétraitement avancé (CLAHE, binarisation adaptative, dilatation)</li>
        <li>OCR multi-configurations (PSM multiples)</li>
        <li>Support du texte arabe horizontal et vertical</li>
        <li>Détection multi-échelle pour améliorer la précision</li>
        <li>Suppression des doublons avec Non-Maximum Suppression (NMS)</li>
        <li>Sauvegarde du texte extrait en UTF-8</li>
        <li>Affichage visuel des zones détectées</li>
    </ul>
</section>

<section>
    <h2>🛠️ Technologies utilisées</h2>
    <ul>
        <li>Python 3</li>
        <li>OpenCV (cv2 + DNN)</li>
        <li>Tesseract OCR</li>
        <li>NumPy</li>
        <li>Pillow (PIL)</li>
    </ul>
</section>

<section>
    <h2>📦 Installation</h2>

    <h3>1️⃣ Installer Python</h3>
    <p>
        Télécharger Python 3.8+ depuis :
        <a href="https://www.python.org/downloads/" target="_blank">
            https://www.python.org/downloads/
        </a>
    </p>

    <h3>2️⃣ Installer les bibliothèques Python</h3>
    <pre><code>pip install opencv-python numpy pillow pytesseract</code></pre>

    <h3>3️⃣ Installer Tesseract OCR</h3>
    <ul>
        <li>Télécharger Tesseract OCR</li>
        <li>Installer la langue arabe (<code>ara</code>)</li>
        <li>Configurer la variable d’environnement PATH</li>
    </ul>

    <h3>4️⃣ Télécharger le modèle EAST</h3>
    <p>
        Télécharger le fichier :
        <code>frozen_east_text_detection.pb</code>
        et mettre à jour son chemin dans le script.
    </p>
</section>

<section>
    <h2>⚙️ Configuration</h2>
    <pre><code>
IMAGE_PATH = "C:/Users/Cli/Downloads/AR.jpeg"
EAST_MODEL_PATH = "C:/Users/Cli/Downloads/frozen_east_text_detection.pb"
MIN_CONFIDENCE = 0.2
LANG = "ara"
    </code></pre>
</section>

<section>
    <h2>▶️ Exécution</h2>
    <pre><code>python main.py</code></pre>
    <p>
        Le programme :
        <ul>
            <li>Détecte les zones de texte</li>
            <li>Applique plusieurs stratégies OCR</li>
            <li>Affiche les résultats visuellement</li>
            <li>Sauvegarde le texte extrait dans un fichier</li>
        </ul>
    </p>
</section>

<section>
    <h2>📂 Résultats</h2>
    <ul>
        <li>📄 Fichier texte : <code>texte_arabe_complet.txt</code></li>
        <li>🖼️ Image affichée avec rectangles de détection</li>
        <li>🖥️ Texte affiché dans la console</li>
    </ul>
</section>

<section>
    <h2>📄 Licence</h2>
    <p>
        Projet à usage éducatif et industriel.  
        Licence libre ou propriétaire selon vos besoins.
    </p>
</section>

<footer>
    <p>© 2026 – OCR Arabe Avancé | EAST + Tesseract</p>
</footer>

</body>
</html>
