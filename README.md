# Image Captioning

> AI-powered image captioning using BLIP and BLIP-2 - upload any image and get a human-readable description in seconds.

![Python](https://img.shields.io/badge/Python-3.10+-blue
)
![License](https://img.shields.io/badge/License-MIT-green
)
![Framework](https://img.shields.io/badge/Framework-Gradio-orange
)
![Models](https://img.shields.io/badge/Models-BLIP%20%7C%20BLIP--2-purple)

---
## What is this ?
This project uses state-of-the-art vision-language models to automatically generate text captions for images. You upload a photo, and the model describes what it sees - e.g. *"A golden retriever running on a bench at sunset."*

It supports two models:
- **BLIP** - fast and lightweight, greate for everyday uses
- **BLIP-2** - more powerful and descriptive, needs more GPU memory
---

---

## Demo
```
Input: 🐶 [photo of a dog in a park]
Output: "A brown dog playing with a ball in a green park."
```
Run the app and you get a browser UI like this:

![image](images/sample-one.png)

![image](images/sample-two.png)

---
## Features

- 🚀 **Two model backends** - BLIP (fast) and BLIP-2 (high quality)
- 💻 **Gradio web UI** - drag-and-drop image upload in your browser
- ⚡️ **Auto device detection** - runs on CUDA, Apple MPS or CPU automatically
- 📦 **Barch captioning** - caption hundreds of images via CLI
- ⚙️ **Configurable** - controll caption length, beam width and more via `.env`
- 💉 **Tested** - unit tests with pytest, type-checked with mypy


---

## Requirements

- Python 3.10 or higher
- pip
- (Optional) NVIDIA GPU with CUDA for faster inference

---
## Inatallation

### 1. Clone the repository

```bash
git clone https://github.com/Chamika-Dilshan-Anuruddha/blip-image-captioning.git
cd blip-image-captioning
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv

# windows
venv\Scripts\activate

# macOS/ Linux
source venv/bin/activate
```

### 3. Install the package
```bash
pip install -e .
```

`e.` means "editable mode" - the project installs from your local files so any code change take effect immediately without reinstalling.

`pip install -e .` registered `image_captioning` into the virtual environment itself.

`image_captioning` package is now treated excatly the same way as those third-party libraries - Python has not idea one came from PyPI and the other came from local `src/` folder


### 4. (Optional) Install dev dependencies

Only needed if you want to run tests, lint, or use Jupyter notebooks.

```bash
pip install - r requirements-dev.txt
```

### 5. Set up environment variables
```bash
cp .env.example .env
```
Edit `.env` to change settings (see [Configuration](#configuration) below)

---
## Usage

### Run the web app

```bash
python -m app.gradio_app
```

Then open **http//localhost:7860** in your browser, upload, and image and click **Generate Caption**.

![image](images/sample-three.png)

---

### Batch captioning via CLI

Caption all images in a folder and save results to a CSV:

```bash
python scripts/batch_caption.py --input examples/ --output results.csv
```

caption using BLIP-2:
```bash
python scripts/batch_caption.py --input examples/ --model blip2 --output results.csv
```

Caption images listed in a CSV file:
```bash
python scripts/batch_caption.py --input examples/sample_batch.csv --output results.csv
```

CLI options:
| Flag | Default | Description |
|---|---|---|
| `--input` | required | Folder of images or CSV with paths |
| `--output` | `results.csv` | Where to save captions |
| `--model` | `blip` | `blip` or `blip2` |
| `--device` | auto | Force `cuda`,`mps,` or `cpu` |
| `--max-tokens` | `15` | Maximum caption length |
| `--num-beams` | `4` | Beam serch width (heigher = better qualiy) |

---

### Use as a Python library
```python
from image_captioning.model import BLIPCaptioner
from PIL import Image

# Load captioner (model downloads automatically on first use)
captioner = BLIPCaptioner()

# From  a PIL image
image = Image.open("../examples/dog.jpg")
caption = captioner.generate_caption(image)
print(caption) # "Puppy running in the grass with a frisbee."

# Directly from a file paht
caption = captioner.caption_from_path("../examples/city.jpg")
print(caption) # "There are many cars and buses driving down the street."

# Batch captioning
images = [Image.open(p) for p in ["../examples/dog.jpg", "../examples/city.jpg"]]
caption = captioner.caption_batch(images)
print(caption)
```

---

## Peoject Structure
```bash
image-captioning/
|
|-- src/
|    |-- image_captioning/        # Core library (installable package)
|          |-- model/             # BLI and BLIP-2 model wrappers
|          |-- pipeline/          # Image pre/post processing
|          |-- config/            # Settings via .env / pydantic
|          |-- utils/             # Logger and device detection
| 
|-- app/
|    |-- gradio_app.py            # Web UI entry point
|    |-- components/              # Reusable Gradio UI blocks
|
| 
|-- tests/                        # Pytest unity test
|-- scripts/            
|     |-- batch_caption.py        #  CLI for bulk captioning
|-- examples/                     # Sample images for testing
|-- notebooks/                    # Jupyter exploration notebooks
```

---

## Configuration
Copy `.evn.example` to `.evn` and edit as needed:

```env
# Which model to use by default: "blip" or "blip2"
MODEL_NAME=blip

# Force a device("cuda", "mps","cpu"). Leave blank for auto-detection.
DEVICE=

#Caption generation settings
MAX_NEW_TOKENS=15
NUM_BEAMS=4
MIN_LENGTH=5
REPETITION_PENALTY=1.5

#Gradio web UI settings
CRADIO_SERVER_PORT=7860
GRADIO_SHARE=false
GRADIO_THEME=soft

# Logging verbosity: DEBUG, INFO, WARING, ERROR
LOG_LEVEL=INFO
```
---

## Running Tests

```bash
# Run all fast unit tests
pytest

# Run with converage report
pytest --conv

# Run a specific test file
pytest tests/test_preprocessor.py

# Also run slow integration tests (downloads real model weights)
pytest --run-slow

```

---

## How It works
```
User uploads image
       |
       V
  Preprocessor      <- resize, convert to RGB, pad if needed
       |
       V
  BLIP / BLIP-2     <- Vision encoder + language model generates token IDs
       |
       V
  PostProcessor     <- decode tokens, capitalise, clean up punctuation
       |
       V
  Caption string    <- "A dog running on a beach."
```

---
## Models
| Model | Size | Speed | Quality | VRAM |
|---|---|---|---|---|
|BLIP (large) | ~900 MB | Fast | Good | ~2 GB |
|BLIP-2 (OPT-2.7B) | ~5 MB | Slow | Excellent | ~6 GB |

Models are downloaded automatically from HuggingFace on the first use and cached in `~/.chache/huggingface/`.

---
## Trouble shooting
**`ModuleNotFoundError: No module named 'image_captioning'`**
-> Run `pip install -e .` from the project root.

**First run is very slow**
-> Normal - model weights are being downloaded. Subsequent runs use the local cache.

**CUDA out of memory with BLIP-2**
-> Ser `Device=cpu` in .env or switch to `MODEL_NAME=blip`.

**Port 7860 already in user**
-> Set `GRADIO_SERVER_PORT=7861` in `.env`.

---
##  License

This project is licensed under the MIT License - see [LICENSE](LICENSE) for details.

---
## Acknowledgements

- [BLIP](https://github.com/salesforce/BLIP) and [BLIP-2](https://github.com/salesforce/LAVIS) by Salesforce Research
- [HuggingFace Transformers](https://github.com/huggingface/transformers)
- [Gradio](https://www.gradio.app/) for the web UI