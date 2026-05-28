import os
from pathlib import Path
import logging

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s]: %(message)s'
)

project_name = "image_captioning"

list_of_files = [

    f"src/{project_name}/__init__.py",
    f"src/{project_name}/model/__init__.py",
    f"src/{project_name}/model/base_captioner.py",
    f"src/{project_name}/model/blip_captioner.py",
    f"src/{project_name}/model/blip2_captioner.py",
    f"src/{project_name}/pipeline/__init__.py",
    f"src/{project_name}/pipeline/preprocessor.py",
    f"src/{project_name}/pipeline/postprocessor.py",
    f"src/{project_name}/config/__init__.py",
    f"src/{project_name}/config/settings.py",
    f"src/{project_name}/utils/__init__.py",
    f"src/{project_name}/utils/logger.py",
    f"src/{project_name}/utils/device.py",

    f"app/__init__.py",
    f"app/gradio_app.py",
    f"app/components/__init__.py",
    f"app/components/ui_components.py",

    f"tests/__init__.py",
    f"tests/test_preprocessor.py",
    f"tests/test_blip_captioner.py",
    f"tests/conftest.py",

    f"notebooks/exploration.ipynb",

    f"examples/sample_batch.csv",

    f"scripts/batch_caption.py",

    f".github/workflows/ci.yaml",
    f".env.example",
    f"pyproject.toml",
    f"requirements.txt",
    f"requirements-dev.txt"
    
]

for filepath in list_of_files:
    filepaht = Path(filepath)
    filedir, filename = os.path.split(filepath)


    if filedir != "":
        os.makedirs(filedir, exist_ok=True)
        logging.info(f"Creating directory:{filedir} for the file:{filename}")
    
    if (not os.path.exists(filepaht)) or (os.path.getsize(filepaht)==0):
        with open(filepaht, "w") as f:
            pass
            logging.info(f"Creating empty file: {filepath}")
    else:
        logging.info(f"{filename} is already exists")
        