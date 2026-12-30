# Hackathon_2_Automated_AI_Pipeline

An automated content-generation pipeline built with Python and Hugging Face Transformers. The project generates articles from a topic, summarizes and evaluates the output, checks relevance and ethics, and supports repeated batch runs on CPU or GPU.

## Features

- DistilGPT2-based article generation
- CNN/DailyMail summarization
- Word-count, structure, and relevance quality checks
- Ethics and misinformation pattern filtering
- Batch processing and timing measurements
- CPU and CUDA device support
- JSON result export
- Adversarial prompt testing

## Project Structure

- `01_summarization_test.ipynb` - summarizes a CNN/DailyMail sample and tests summarization quality.
- `02_generation_test.ipynb` - explores generation prompts and article quality improvements.
- `03_content_pipeline.ipynb` - main end-to-end pipeline, batch runner, ethics checks, and CPU timing test.
- `load_distilgpt2.py` - verifies that the DistilGPT2 model loads on the available device.
- `data/cnn_dailymail_sample/` - local sample dataset used by the notebooks.
- `outputs/` - generated evaluation and result JSON files.

## Requirements

- Python 3.10 or newer
- Jupyter Notebook or VS Code with Jupyter support
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- NumPy

A CUDA-enabled GPU is optional. The pipeline automatically uses CUDA when available and can fall back to CPU.

## Installation

Create and activate a virtual environment, then install the required packages:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch transformers datasets numpy jupyter
```

## Usage

Verify that the base generation model loads:

```powershell
python load_distilgpt2.py
```

Open `03_content_pipeline.ipynb` and run the cells from top to bottom. The first run downloads the required Hugging Face models and dataset. Generated outputs are written to `outputs/`.

The pipeline can run the generator on CPU for compatibility. For a GPU run, CUDA-enabled PyTorch must be installed and available to the notebook.

## Main Pipeline

The main pipeline:

1. Generates an article for a requested topic and difficulty level.
2. Detects and retries low-quality or rejected output.
3. Summarizes the article.
4. Checks article length and structure.
5. Calculates relevance to the requested topic.
6. Applies ethics and misinformation filters.
7. Exports the run results and timing data.
