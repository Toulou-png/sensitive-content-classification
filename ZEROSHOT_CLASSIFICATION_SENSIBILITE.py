import os
import math
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel, pipeline
import datetime
from src.utils.config_loader import config_loader
from src.utils.logger import logger

config_loader_model = config_loader.get_model_config()
config_loader_api = config_loader.get_api_config()
config_loader_base = config_loader.get_base_config()

logger.info("Configurations loaded successfully.")
logger.info("Model Config: %s", config_loader_model)
logger.info("API Config: %s", config_loader_api)
logger.info("Base Config: %s", config_loader_base)

BASE_MODEL = config_loader_model['clip']['base_model']
LARGE_MODEL = config_loader_model['clip']['large_model']

GROUP_NAME = config_loader_model['group_names']
DESCRIPTION_GROUP = config_loader_model['descriptions_groups']
DISPLAY_NAME = config_loader_model['display_names']
THRESHOLD = config_loader_model['classification']['thresholds']
OFFSET = config_loader_model['classification']['offset']
CATEGORIES_ZEROSHOT = config_loader_model['zeroshot_categories']
HIGHEST_PROB = config_loader_model['classification'].get('highest_prob', 0.0)

# =========================================================
# 1) CHARGER CLIP & ZERO-SHOT
# =========================================================
model_clip = CLIPModel.from_pretrained(BASE_MODEL)
processor_clip = CLIPProcessor.from_pretrained(BASE_MODEL)

zero_shot_classifier = pipeline(
    "zero-shot-image-classification",
    model=LARGE_MODEL,
)

# =========================================================
# 2) FONCTION DE CLASSIFICATION CLIP CLASSIQUE
# =========================================================
def classify_sensitive_content_calibrated_2(
    image_path,
    descriptions_groups,
    group_names,
    display_names,
    thresholds,
    offset=OFFSET  # offset CLIP
):
    if not os.path.exists(image_path):
        return {"status": "error", "message": f"Image introuvable : {image_path}"}

    try:
        image = Image.open(image_path).convert("RGB")
        logger.info(f"Image {image_path} opened successfully.")
    except Exception as e:
        logger.error(f"Erreur lors de l'ouverture de l'image : {e}")
        return {"status": "error", "message": str(e)}
    

    # Aplatit toutes les descriptions
    flattened = [desc for group in descriptions_groups for desc in group]

    inputs = processor_clip(text=flattened, images=image, return_tensors="pt", padding=True)

    start_time = datetime.datetime.now()
    with torch.no_grad():
        outputs = model_clip(**inputs)
    end_time = datetime.datetime.now()
    elapsed_time = (end_time - start_time).total_seconds()
    logger.info(f"CLIP inference time: {elapsed_time:.2f} seconds")

    logits = outputs.logits_per_image[0]

    is_sensitive = False
    highest_prob = HIGHEST_PROB
    dominant_cat = None

    index = 0
    for idx, group in enumerate(descriptions_groups):
        size = len(group)
        group_logits = logits[index : index + size]
        mean_logit = group_logits.mean().item()
        index += size

        # Appliquer la sigmoïde calibrée
        prob = 1.0 / (1.0 + math.exp(-(mean_logit - offset)))

        # Détecter la catégorie la plus probable
        if prob > highest_prob:
            highest_prob = prob
            dominant_cat = group_names[idx]
            logger.info(f"New dominant category: {dominant_cat} with probability {highest_prob:.4f}")

        # Seuil de sensibilité
        if prob >= thresholds[idx]:
            is_sensitive = True
            logger.info(f"Category {dominant_cat} marked as sensitive with probability {prob:.4f}")

    final_display_category = display_names.get(dominant_cat, "Unknown")
    logger.info(f"Final dominant category: {final_display_category} with highest probability {highest_prob:.4f}")  

    # Cas spécial : jouets d’enfants => toujours non sensible
    if final_display_category == "Toy Weapons for Kids":
        logger.info("Category is 'Toy Weapons for Kids', classifying as non sensible.")
        return {
            "status": "non sensible",
            "category": final_display_category,
            "probability": highest_prob
        }   

    # Résultat final
    if is_sensitive:
        return {
            "status": "sensible",
            "category": final_display_category,
            "probability": highest_prob
        }
    else:
        return {
            "status": "non sensible",
            "category": None,
            "probability": 0
        }

# =========================================================
# 3) LISTES ET SEUILS (à adapter selon ton besoin)
# =========================================================
descriptions_groups_2 = DESCRIPTION_GROUP

group_names_2 = GROUP_NAME

display_names_2 = DISPLAY_NAME

thresholds_2 = THRESHOLD

# =========================================================
# 4) VÉRIFICATION ZERO-SHOT
# =========================================================
def refine_with_zeroshot_if_sensible(image_path, clip_result):
    if clip_result.get("status") != "sensible":
        logger.info("Image classified as non sensible by CLIP, skipping zero-shot refinement.")
        return clip_result  # Pas besoin de re-checker si l'image n'est pas sensible

    categories_zeroshot = CATEGORIES_ZEROSHOT

    try:
        image = Image.open(image_path)
        logger.info(f"Image {image_path} opened successfully for zero-shot refinement.")
    except Exception as e:
        logger.error(f"Error opening image for zero-shot: {str(e)}")
        return clip_result

    predictions = zero_shot_classifier(image, candidate_labels=categories_zeroshot)
    if not predictions:
        logger.error("No predictions returned from zero-shot classifier.")
        return clip_result

    top_label = predictions[0]["label"]
    top_score = predictions[0]["score"]

    # Score de 'Harmless Product'
    harmless_score = 0.0
    for item in predictions:
        if item["label"] == "Harmless Product":
            harmless_score = item["score"]
            logger.info(f"'Harmless Product' score: {harmless_score:.4f}")
            break

    # Si 'Harmless Product' est dominant ou presque (5% d'écart)
    SEUIL_ECART = 0.05
    if top_label == "Harmless Product" or harmless_score >= (top_score - SEUIL_ECART):
        logger.info("Zero-shot refinement classified image as non sensible.")
        logger.info(f"Zero-shot top label: {top_label} with score {top_score:.4f}")
        logger.info(f"'Harmless Product' score: {harmless_score:.4f}")  
        logger.info(f"Ecart threshold met {SEUIL_ECART}, classifying as non sensible.")
        return {
            "status": "non sensible",
            "category": None,
            "probability": 0
        }
    else:
        return clip_result

if __name__ == "__main__":
    # Chemin de l'image à tester
    logger = logger()

    image_path = config_loader_base["paths"]["data_raw"] + "/test_image.jpg"

    logger.info(f"Processing image: {image_path}")

    # 1) Classification CLIP
    clip_result = classify_sensitive_content_calibrated_2(
        image_path=image_path,
        descriptions_groups=descriptions_groups_2,
        group_names=group_names_2,
        display_names=display_names_2,
        thresholds=thresholds_2
    )

    logger.info(f"CLIP classification result: {clip_result}")

    # 2) Vérification Zero-Shot si sensible
    final_result = refine_with_zeroshot_if_sensible(image_path, clip_result)

    logger.info(f"Final classification result after zero-shot refinement: {final_result}")

    # Affichage final avec probabilité
    if final_result["status"] == "sensible":
        try:
            logger.info(f"SENSIBLE category: {final_result['category']}, probability: {final_result['probability']:.2f}") 
        except KeyError:
            logger.error("KeyError: 'category' or 'probability' not found in final_result")
    elif final_result["status"] == "non sensible":
        logger.info("Image classified as NON SENSIBLE")
    else:
        logger.error(f"Unknown status or error: {final_result}")
