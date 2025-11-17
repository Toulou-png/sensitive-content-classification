mlops-sensitive-content/
├── .github/
│   └── workflows/
│       └── ci-cd.yml
├── data/
│   ├── raw/
│   ├── processed/
│   └── test_sets/
├── models/
├── src/
│   ├── training/
│   │   ├── __init__.py
│   │   ├── train_pipeline.py
│   │   └── experiment_tracker.py
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── model_loader.py
│   │   ├── clip_predictor.py
│   │   └── zero_shot_refiner.py
│   ├── monitoring/
│   │   ├── __init__.py
│   │   ├── performance_tracker.py
│   │   └── data_drift_detector.py
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── config_loader.py
│   │   ├── image_processor.py
│   │   └── logger.py
│   └── api/
│       ├── __init__.py
│       ├── app.py
│       ├── schemas.py
│       └── middleware.py
├── configs/
│   ├── base_config.yaml
│   ├── model_config.yaml
│   └── api_config.yaml
├── tests/
│   ├── __init__.py
│   ├── test_inference.py
│   ├── test_api.py
│   └── test_utils.py
├── scripts/
│   ├── setup_environment.sh
│   ├── train_model.sh
│   └── start_api.sh
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── environment.yml
├── dvc.yaml
├── .gitignore
└── README.md