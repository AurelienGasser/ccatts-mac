from transformers import DetrImageProcessor, DetrForObjectDetection
import torch
from PIL import Image, ImageDraw, ImageFont

# 1. Chargement du modèle et du processeur depuis Hugging Face
# "facebook/detr-resnet-50" est le standard robuste.
print("Chargement du modèle DETR...")
processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")

# 2. Chargement de l'image
image_path = "ttt5.jpeg"  # Ton fichier
try:
    image = Image.open(image_path).convert("RGB")
except Exception as e:
    print(f"Erreur : Impossible d'ouvrir l'image. Vérifie le chemin. ({e})")
    exit()

# 3. Préparation et Inférence
inputs = processor(images=image, return_tensors="pt")

print("Analyse de l'image en cours...")
with torch.no_grad():
    outputs = model(**inputs)

# 4. Post-traitement
# On convertit les sorties brutes (logits) en boîtes de délimitation concrètes
# On filtre tout ce qui est en dessous de 90% de confiance (0.9) pour être strict
target_sizes = torch.tensor([image.size[::-1]])
results = processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=0.9)[0]

# 5. Affichage et Dessin
draw = ImageDraw.Draw(image)
# On essaie de charger une police, sinon défaut
try:
    font = ImageFont.truetype("arial.ttf", 20)
except:
    font = ImageFont.load_default()

print(f"\n--- Résultats DETR ---")
found_cat = False

for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
    box = [round(i, 2) for i in box.tolist()]
    label_name = model.config.id2label[label.item()]

    print(f"Détecté : {label_name} | Confiance : {round(score.item(), 3)} | Box : {box}")

    # On dessine la boîte
    # Rouge pour tout le monde, Vert si c'est un chat (pour le mettre en évidence si trouvé)
    color = "red"
    if label_name == 'cat':
        found_cat = True
        color = "green"
        print(">>> 🐱 CHAT DÉTECTÉ ! <<<")

    # Dessin du rectangle et du texte
    draw.rectangle(box, outline=color, width=3)
    draw.text((box[0], box[1]), f"{label_name} {round(score.item(), 2)}", fill=color, font=font)

if not found_cat:
    print("\n✅ Succès : DETR n'a PAS détecté de chat (Hallucination évitée).")
else:
    print("\n⚠️ DETR a aussi détecté un chat. L'illusion visuelle est très forte.")

# 6. Sauvegarde
output_filename = "resultat_detr.jpg"
image.save(output_filename)
print(f"Image sauvegardée sous : {output_filename}")
