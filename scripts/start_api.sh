#!/bin/bash

# Activation de l'environnement
conda activate mlops-sensitive-content

# Lancement de l'API
echo "Starting Sensitive Content API..."
python -m src.api.app