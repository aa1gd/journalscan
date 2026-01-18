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
    if os.path.exists(LLM_FILE): # Check local cache first roughly
        return LLM_FILE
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
    Segment a page into text lines. (Reusing the improved logic from ocr_pipeline.py)
    """
    img = np.array(pil_image)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 11, 2)
    proj = np.sum(thresh, axis=1)
    height, width = gray.shape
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

    if not candidates: return []

    heights = [y2 - y1 for y1, y2 in candidates]
    median_h = np.median(heights)
    
    final_lines_coords = []
    for y1, y2 in candidates:
        h = y2 - y1
        if h > 1.8 * median_h:
            search_y1 = y1 + int(h * 0.2)
            search_y2 = y1 + int(h * 0.8)
            if search_y2 > search_y1:
                local_proj = proj[search_y1:search_y2]
                split_offset = np.argmin(local_proj)
                split_y = search_y1 + split_offset
                final_lines_coords.append((y1, split_y))
                final_lines_coords.append((split_y, y2))
            else:
                final_lines_coords.append((y1, y2))
        else:
            final_lines_coords.append((y1, y2))

    lines = []
    for i, (y1, y2) in enumerate(final_lines_coords):
        pad = 5
        y1_pad = max(0, y1 - pad)
        y2_pad = min(height, y2 + pad)
        line_img = img[y1_pad:y2_pad, :]
        line_pil = Image.fromarray(line_img)
        line_pil = ImageOps.expand(line_pil, border=10, fill='white')
        lines.append(line_pil)
            
    return lines

def ocr_lines_with_hypotheses(lines, processor, model, num_candidates=3):
    """
    Returns a list of lists: [[opt1, opt2, opt3], [opt1, opt2, opt3], ...]
    """
    all_hypotheses = []
    print(f"Recognizing {len(lines)} lines with Beam Search (Top {num_candidates})...")
    
    for i, line_img in enumerate(lines):
        pixel_values = processor(images=line_img, return_tensors="pt").pixel_values
        
        # Generate multiple sequences (Beam Search)
        generated_ids = model.generate(
            pixel_values,
            num_beams=5, # Search wider than we output
            num_return_sequences=num_candidates,
            output_scores=True
        )
        
        candidates = processor.batch_decode(generated_ids, skip_special_tokens=True)
        # Deduplicate while preserving order
        unique_candidates = []
        seen = set()
        for c in candidates:
            if c not in seen:
                unique_candidates.append(c)
                seen.add(c)
        
        all_hypotheses.append(unique_candidates)
        
        if (i + 1) % 5 == 0:
            print(f"  Processed {i + 1}/{len(lines)} lines")
            
    return all_hypotheses

def select_best_with_llm(hypotheses_list, llm):
    """
    Iterates through lines, maintaining a running context to pick the best hypothesis.
    """
    final_text = []
    context_window = [] # Keep last 2 lines as string context
    
    print("Refining with LLM...")
    
    for i, options in enumerate(hypotheses_list):
        # Optimization: If only 1 unique option, or all options are very similar, skip LLM
        if len(options) == 1:
            best_choice = options[0]
        else:
            print(f"    Options: {options}")
            
            # Construct Prompt
            context_str = "\n".join(context_window[-3:]) # Last 3 lines
            options_str = "\n".join([f"{idx+1}. {opt}" for idx, opt in enumerate(options)])
            
            prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are an expert handwriting analyst. 
Your task is to select the ONE option that best fits the context (grammar, flow, meaning).
If they are all similar, pick the one with correct spelling.
Output ONLY the text of the selected option. Do not explain.

<|eot_id|><|start_header_id|>user<|end_header_id|>

Previous Context:
{context_str}

Possible Transcriptions for the next line:
{options_str}

<|eot_id|><|start_header_id|>assistant<|end_header_id|>"""

            output = llm(
                prompt,
                max_tokens=100,
                stop=["<|eot_id|>"], # Removed newline stop
                echo=False,
                temperature=0.1 
            )
            
            # Extract result
            response = output['choices'][0]['text'].strip()
            
            if response:
                best_choice = response
            else:
                best_choice = options[0] # Fallback
        
        print(f"    Selected: '{best_choice}'")
        final_text.append(best_choice)
        context_window.append(best_choice)
        
        if (i+1) % 5 == 0:
            print(f"  Refined {i+1}/{len(hypotheses_list)}")
            
    return "\n".join(final_text)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_pdf", help="Path to the input PDF file")
    parser.add_argument("--output", type=str, help="Output file name (default: <input>_probabilistic.txt)")
    args = parser.parse_args()

    # Determine output filename
    if args.output:
        output_file = args.output
    else:
        base_name = os.path.splitext(os.path.basename(args.input_pdf))[0]
        output_file = f"{base_name}_probabilistic.txt"

    # 1. Setup
    llm_path = download_llm()
    llm = Llama(model_path=llm_path, n_ctx=4096, verbose=False)
    processor, ocr_model = load_ocr_model()
    
    # 2. Convert PDF
    print(f"Converting {args.input_pdf} to images...")
    try:
        pages = convert_from_path(args.input_pdf, dpi=300)
    except Exception as e:
        print(f"Error converting PDF: {e}")
        return

    full_output = []

    # 3. Process Pages
    for p_idx, page in enumerate(pages):
        print(f"\nProcessing Page {p_idx + 1}...")
        
        # Segment
        line_imgs = segment_lines(page, page_num=p_idx+1)
        if not line_imgs: continue
            
        # OCR with Hypotheses
        hypotheses = ocr_lines_with_hypotheses(line_imgs, processor, ocr_model)
        
        # LLM Selection
        page_text = select_best_with_llm(hypotheses, llm)
        full_output.append(f"--- Page {p_idx + 1} ---\n{page_text}\n")

    # 4. Save
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(full_output))
    
    print(f"\nDone! Saved to {output_file}")

if __name__ == "__main__":
    main()
