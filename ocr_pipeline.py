import os
import cv2
import numpy as np
import torch
import argparse
from pdf2image import convert_from_path
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from llama_cpp import Llama
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps

# Configuration
LLM_REPO = "bartowski/Llama-3.2-3B-Instruct-GGUF"
LLM_FILE = "Llama-3.2-3B-Instruct-Q4_K_M.gguf"

def download_llm():
    print(f"Downloading LLM: {LLM_FILE} from {LLM_REPO}...")
    model_path = hf_hub_download(repo_id=LLM_REPO, filename=LLM_FILE)
    print(f"Model downloaded to: {model_path}")
    return model_path

def load_ocr_model():
    print("Loading TrOCR model...")
    processor = TrOCRProcessor.from_pretrained('microsoft/trocr-base-handwritten')
    model = VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-base-handwritten')
    return processor, model

def segment_lines(pil_image, page_num=0, debug_dir=None):
    """
    Segment a page into text lines using horizontal projection profile.
    Handles merged lines by splitting them based on minimum ink density.
    """
    img = np.array(pil_image)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
    # Use adaptive thresholding
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 11, 2)
    
    proj = np.sum(thresh, axis=1)
    height, width = gray.shape
    
    # 1. Initial candidates
    candidates = []
    start_y = None
    min_height = 10 
    has_ink = proj > (width * 0.002) 
    
    for y, is_ink in enumerate(has_ink):
        if is_ink and start_y is None:
            start_y = y
        elif not is_ink and start_y is not None:
            if y - start_y >= min_height:
                candidates.append((start_y, y))
            start_y = None
            
    if start_y is not None and (height - start_y) >= min_height:
        candidates.append((start_y, height))

    if not candidates:
        return []

    # 2. Analyze heights
    heights = [y2 - y1 for y1, y2 in candidates]
    median_h = np.median(heights)
    print(f"    Median line height: {median_h:.1f} px")

    # 3. Process and Split
    final_lines_coords = []
    
    for y1, y2 in candidates:
        h = y2 - y1
        # If line is significantly taller than median (likely 2 lines merged)
        if h > 1.8 * median_h:
            print(f"    Detected merged line (h={h}), attempting split...")
            
            # Look for split point in the middle 20-80%
            search_y1 = y1 + int(h * 0.2)
            search_y2 = y1 + int(h * 0.8)
            
            if search_y2 > search_y1:
                # Find row with minimum ink in this region
                local_proj = proj[search_y1:search_y2]
                split_offset = np.argmin(local_proj)
                split_y = search_y1 + split_offset
                
                print(f"      Splitting at y={split_y}")
                final_lines_coords.append((y1, split_y))
                final_lines_coords.append((split_y, y2))
            else:
                final_lines_coords.append((y1, y2))
        else:
            final_lines_coords.append((y1, y2))

    # 4. Extract Images
    lines = []
    for i, (y1, y2) in enumerate(final_lines_coords):
        pad = 5
        y1_pad = max(0, y1 - pad)
        y2_pad = min(height, y2 + pad)
        line_img = img[y1_pad:y2_pad, :]
        line_pil = Image.fromarray(line_img)
        
        # Add border
        line_pil = ImageOps.expand(line_pil, border=10, fill='white')
        lines.append(line_pil)
        
        if debug_dir:
            os.makedirs(debug_dir, exist_ok=True)
            fname = os.path.join(debug_dir, f"p{page_num}_line_{i+1:03d}.jpg")
            line_pil.save(fname)
            
    return lines

def ocr_lines(lines, processor, model):
    texts = []
    print(f"Recognizing {len(lines)} lines...")
    for i, line_img in enumerate(lines):
        pixel_values = processor(images=line_img, return_tensors="pt").pixel_values
        generated_ids = model.generate(pixel_values)
        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        texts.append(generated_text)
        if (i + 1) % 5 == 0:
            print(f"  Processed {i + 1}/{len(lines)} lines")
    return texts

def correct_text_with_llm(text_chunk, llm):
    prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a helpful assistant that corrects OCR (Optical Character Recognition) text from a handwritten journal. 
Fix typos, broken words, and punctuation errors. 
Maintain the original meaning and style strictly. 
Do not add any commentary, just output the corrected text.
Watch out for merged words (e.g., 'birthdayfully' -> 'birthday fully').
If text seems to be valid words but disjointed, PRESERVE it. Do not truncate the end of the text.
Output the full text, do not summarize or cut short.

<|eot_id|><|start_header_id|>user<|end_header_id|>

Correct the following text:
{text_chunk}

<|eot_id|><|start_header_id|>assistant<|end_header_id|>"""
    output = llm(
        prompt,
        max_tokens=len(text_chunk.split()) * 2 + 300,
        stop=["<|eot_id|>"],
        echo=False,
        temperature=0.3
    )
    return output['choices'][0]['text'].strip()

def main():
    parser = argparse.ArgumentParser(description="OCR Journal processing")
    parser.add_argument("input_pdf", help="Path to the input PDF file")
    parser.add_argument("--raw", action="store_true", help="Skip LLM correction and output raw OCR text")
    parser.add_argument("--output", type=str, help="Output file name (default: <input_filename>.txt)")
    parser.add_argument("--debug", action="store_true", help="Save segmented line images for debugging")
    args = parser.parse_args()

    # Determine output filename
    if args.output:
        output_file = args.output
    else:
        base_name = os.path.splitext(os.path.basename(args.input_pdf))[0]
        output_file = f"{base_name}.txt"

    # 1. Setup
    llm = None
    if not args.raw:
        llm_path = download_llm()
        llm = Llama(model_path=llm_path, n_ctx=4096, verbose=False)
    else:
        print("Skipping LLM setup (Raw mode enabled).")

    processor, ocr_model = load_ocr_model()
    
    # 2. Convert PDF
    print(f"Converting {args.input_pdf} to images...")
    try:
        pages = convert_from_path(args.input_pdf, dpi=300)
    except Exception as e:
        print(f"Error converting PDF: {e}")
        return

    full_text = []

    # 3. Process Pages
    for p_idx, page in enumerate(pages):
        print(f"\nProcessing Page {p_idx + 1}...")
        
        debug_dir = "debug_lines" if args.debug else None
        line_imgs = segment_lines(page, page_num=p_idx+1, debug_dir=debug_dir)
        print(f"  Found {len(line_imgs)} lines.")
        
        if not line_imgs:
            continue
            
        raw_lines = ocr_lines(line_imgs, processor, ocr_model)
        page_raw_text = "\n".join(raw_lines)
        
        if args.raw:
            print(f"  Raw Output (Preview):\n  {page_raw_text[:100]}...")
            full_text.append(f"--- Page {p_idx + 1} (Raw) ---\n{page_raw_text}\n")
        else:
            print("  Correcting with LLM...")
            corrected_text = correct_text_with_llm(page_raw_text, llm)
            full_text.append(f"--- Page {p_idx + 1} ---\n{corrected_text}\n")

    # 4. Save
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(full_text))
    
    print(f"\nDone! Saved to {output_file}")

if __name__ == "__main__":
    main()
