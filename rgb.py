import os
from PIL import Image

# Mets bien le chemin absolu vers ton dossier "dataset_asl" ou "dataset_actions"
dataset_path = "./dataset/"

print(f"Analyse du dossier : {dataset_path}")
compteur = 0

# Parcours tous les sous-dossiers et fichiers
for root, dirs, files in os.walk(dataset_path):
    for file in files:
        if file.lower().endswith(('.png', '.jpg', '.jpeg')):
            filepath = os.path.join(root, file)
            try:
                # Ouvre l'image avec Pillow
                img = Image.open(filepath)
                
                # Si l'image n'est pas déjà en mode RGB (ex: elle est en 'L' pour Luminance/Grayscale)
                if img.mode != 'RGB':
                    rgb_img = img.convert('RGB')
                    rgb_img.save(filepath)
                    compteur += 1
                    
            except Exception as e:
                print(f"Impossible de convertir {file} : {e}")

print(f"Terminé ! {compteur} images ont été converties en RGB.")