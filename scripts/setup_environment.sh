#!/bin/bash

echo "Setting up MLOps Sensitive Content environment..."

# Création de l'environnement conda
conda env create -f environment.yml

# Activation de l'environnement
conda activate mlops-sensitive-content

# Initialisation DVC
dvc init

# Téléchargement des modèles (optionnel)
echo "Downloading CLIP models..."
python -c "
from transformers import CLIPModel, CLIPProcessor
CLIPModel.from_pretrained('openai/clip-vit-base-patch32')
CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
print('Models downloaded successfully')
"

echo "Setup completed!"