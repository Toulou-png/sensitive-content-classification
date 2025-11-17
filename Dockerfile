FROM python:3.9-slim

WORKDIR /app

# Installation des dépendances système
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    wget \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copie des requirements
COPY requirements.txt .

# Installation des dépendances Python
RUN pip install --no-cache-dir -r requirements.txt

# Copie du code source
COPY . .

# Création des dossiers nécessaires
RUN mkdir -p logs data/raw data/processed models

# Exposition du port
EXPOSE 8000

# Variables d'environnement
ENV PYTHONPATH=/app
ENV ENVIRONMENT=production

# Commande de lancement
CMD ["python", "-m", "src.api.app"]