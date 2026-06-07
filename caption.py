import os
import sys
from pathlib import Path
from PIL import Image
import torch

def caption_images(folder_path):
    """Auto-caption images using BLIP for LoRA training"""
    
    print("Loading BLIP captioning model...")
    from transformers import BlipProcessor, BlipForConditionalGeneration
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-large",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)
    
    # Supported image extensions
    extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    image_files = [f for f in Path(folder_path).iterdir() if f.suffix.lower() in extensions]
    
    print(f"\nFound {len(image_files)} images to caption\n")
    
    for i, img_path in enumerate(image_files):
        txt_path = img_path.with_suffix('.txt')
        
        # Skip if caption already exists
        if txt_path.exists():
            print(f"[{i+1}/{len(image_files)}] Skipping {img_path.name} (caption exists)")
            continue
        
        try:
            image = Image.open(img_path).convert('RGB')
            
            # Generate base caption
            inputs = processor(image, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=80,
                    num_beams=5,
                    temperature=1.0
                )
            base_caption = processor.decode(out[0], skip_special_tokens=True)
            
            # Determine if this is a "wheels on" or "wheels off" image
            # based on filename hints
            filename_lower = img_path.name.lower()
            is_bare = any(w in filename_lower for w in [
                'bare', 'off', 'removed', 'without', 'no_wheel', 'nowheel', 'hub', 'after'
            ])
            is_with_wheels = any(w in filename_lower for w in [
                'before', 'with', 'wheel', 'rim', 'tire'
            ])
            
            # Build training caption with trigger word
            if is_bare:
                caption = f"WHEELREMOVAL, car with wheels removed, bare brake hub visible, {base_caption}"
            elif is_with_wheels:
                caption = f"car with wheels, {base_caption}"
            else:
                # Let user decide — add both options
                caption = f"WHEELREMOVAL, {base_caption}"
            
            # Save caption
            with open(txt_path, 'w') as f:
                f.write(caption)
            
            print(f"[{i+1}/{len(image_files)}] {img_path.name}")
            print(f"    Caption: {caption}\n")
            
        except Exception as e:
            print(f"[{i+1}/{len(image_files)}] ERROR on {img_path.name}: {e}")
    
    print("\n✓ Captioning complete!")
    print(f"  Review captions in {folder_path}")
    print("  Make sure 'WHEELREMOVAL' trigger word is on all bare-hub images")
    print("  and NOT on images with wheels on")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python caption.py <path_to_image_folder>")
        print("Example: python caption.py C:\\Users\\Hrinca\\wheel_lora\\img\\10_wheelremoval")
        sys.exit(1)
    
    folder = sys.argv[1]
    if not os.path.isdir(folder):
        print(f"Error: folder not found: {folder}")
        sys.exit(1)
    
    caption_images(folder)
