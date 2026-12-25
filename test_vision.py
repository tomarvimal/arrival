"""Test if the model can actually see and describe images."""
from pathlib import Path
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "Qwen/Qwen3-VL-4B-Instruct"

print(f"Loading model: {MODEL}")
model = AutoModelForImageTextToText.from_pretrained(MODEL, torch_dtype="auto", device_map="auto")
processor = AutoProcessor.from_pretrained(MODEL)
print("Model loaded!\n")

# Test images
test_images = [
    "images/red_star.png",
    "images/blue_circle.png",
    "images/green_square.png",
    "images/yellow_triangle.png",
]

prompt = "What color is this shape? What shape is it? Answer in format: Color: [color], Shape: [shape]"

print("=" * 60)
print("TESTING MODEL'S VISUAL UNDERSTANDING")
print("=" * 60)

for img_path in test_images:
    path = Path(img_path)
    if not path.exists():
        print(f"Missing: {img_path}")
        continue

    # Build message
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": str(path)},
            {"type": "text", "text": prompt}
        ]
    }]

    # Process
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt"
    ).to(model.device)

    # Generate
    output_ids = model.generate(**inputs, max_new_tokens=50, do_sample=False)
    new_ids = output_ids[:, inputs["input_ids"].shape[1]:]
    reply = processor.batch_decode(new_ids, skip_special_tokens=True)[0].strip()

    expected = path.stem.replace("_", " ")  # e.g., "red star"
    print(f"\nImage: {path.stem}")
    print(f"Expected: {expected}")
    print(f"Model says: {reply}")
    print("-" * 40)

print("\n" + "=" * 60)
print("TEST COMPLETE")
print("=" * 60)
