# Gemini Journal Scan OCR

This project provides tools to convert handwritten journal PDFs into text using local AI models. It runs entirely on your machine (CPU-optimized) using `TrOCR` for recognition and `Llama-3` for correction.

## Prerequisites

- **OS:** Linux (tested)
- **Python:** 3.10+
- **System Dependencies:** `poppler-utils` (for PDF conversion)

```bash
sudo apt install poppler-utils  # Ubuntu/Debian
# or
sudo dnf install poppler-utils  # Fedora
```

## Setup

1.  **Create a Virtual Environment:**
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    ```

2.  **Install Python Dependencies:**
    ```bash
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    pip install transformers pillow pdf2image opencv-python llama-cpp-python huggingface_hub
    ```

## Scripts

### 1. Standard Pipeline (`ocr_pipeline.py`)
*Best for general purpose, speed, and readability.*

This script converts the PDF to images, segments lines, performs greedy OCR, and uses an LLM to correct sentences.

**Usage:**
```bash
python3 ocr_pipeline.py input.pdf
```
*Creates `input.txt` by default.*

**Options:**
- `input_pdf`: Path to the input PDF file (Required).
- `--raw`: Skip LLM correction (output raw OCR text).
- `--debug`: Save segmented line images to `debug_lines/` folder.
- `--output <filename>`: Specify output file (Optional).

### 2. Probabilistic Pipeline (`ocr_probabilistic.py`)
*Best for difficult handwriting and accuracy.*

This script uses "Beam Search" to generate multiple possible readings for each word, then uses the LLM to select the best one based on context. It is slower but often captures tricky words (e.g., "fizzle" vs "finale") better.

**Usage:**
```bash
python3 ocr_probabilistic.py input.pdf
```
*Creates `input_probabilistic.txt` by default.*

**Options:**
- `input_pdf`: Path to the input PDF file (Required).
- `--output <filename>`: Specify output file (Optional).

## Models Used
- **OCR:** `microsoft/trocr-base-handwritten` (Hugging Face)
- **LLM:** `Llama-3.2-3B-Instruct-GGUF` (Quantized for CPU)

The first time you run a script, it will automatically download these models (~2.5GB total).

## Troubleshooting
- **Missing lines?** Run with `--debug` and check `debug_lines/` to see if the segmentation logic is cutting them off.
- **Gibberish?** Ensure your PDF is clear and upright.