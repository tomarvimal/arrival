"""The two model calls: speaker and listener with emergent communication."""
import os
from functools import lru_cache

# Full symbol set - agents develop their own associations through memory
SYMBOLS = "αβγδεζηθ"  # 8 symbols: 4 for colors + 4 for shapes (enough for our task)
MODEL = os.environ.get("MODEL", "Qwen/Qwen3-VL-4B-Instruct")

# Sampling parameters for exploration
TEMPERATURE = 1.2  # Higher randomness to get varied symbol choices


def image_block(path):
    return {"type": "image", "image": str(path)}


@lru_cache(maxsize=1)
def load_model():
    from transformers import AutoModelForImageTextToText, AutoProcessor
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, dtype="auto", device_map="auto")
    return model, AutoProcessor.from_pretrained(MODEL)


def ask_model(content, max_tokens=50, use_sampling=False):
    """Query the model with optional sampling for exploration."""
    model, processor = load_model()
    inputs = processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=True,
        add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(model.device)

    if use_sampling:
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=TEMPERATURE,
            top_k=50  # Allow top 50 tokens to be sampled
        )
    else:
        output_ids = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)

    new_ids = output_ids[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(new_ids, skip_special_tokens=True)[0].strip()


def speaker(target_path, attempts=3, memory=None):
    """Speaker sees image, describes it, then encodes with symbols.

    Uses memory to prefer symbols that worked before for this color/shape.
    Uses sampling to explore different symbol choices.
    """
    # Get memory context if available
    context = ""
    if memory:
        colour, shape = target_path.stem.split("_")
        context = memory.get_speaker_context(colour, shape)

    # Chain-of-thought prompt: describe then encode
    prompt = (f"{context}"
              f"You play a signalling game. Another player must pick this image out of five.\n\n"
              f"Step 1: What color is this shape? What shape is it?\n"
              f"Step 2: Send 2 symbols from: {SYMBOLS}\n"
              f"  - First symbol for the COLOR\n"
              f"  - Second symbol for the SHAPE\n"
              f"  - Be consistent: use the same symbol for the same feature\n\n"
              f"Answer format:\n"
              f"Color: [color], Shape: [shape]\n"
              f"Symbols: [2 symbols]")

    for _ in range(attempts):
        # Use sampling for exploration
        reply = ask_model([image_block(target_path), {"type": "text", "text": prompt}],
                         max_tokens=60, use_sampling=True)

        # Extract symbols from response
        if "Symbols:" in reply:
            symbols_part = reply.split("Symbols:")[-1].strip()
            message = "".join(c for c in symbols_part if c in SYMBOLS)[:2]
        else:
            message = "".join(c for c in reply if c in SYMBOLS)[:2]

        if len(message) == 2:
            return message

    raise ValueError(f"Speaker never gave a valid message. Last reply: {reply!r}")


def listener(message, candidate_paths, attempts=3, memory=None):
    """Listener sees symbols and images, uses memory to decode.

    Memory provides hints about what each symbol typically means.
    """
    # Get memory context if available
    context = ""
    if memory:
        context = memory.get_listener_context(message)

    # Build content with images
    content = []
    for number, path in enumerate(candidate_paths, start=1):
        content += [{"type": "text", "text": f"Image {number}:"}, image_block(path)]

    # Simple prompt - just ask which image matches
    if context:
        prompt = (f"{context}\n"
                  f"The speaker sent: {message}\n"
                  f"Which image (1-5) does this refer to?\n"
                  f"Reply with just the number.")
    else:
        prompt = (f"The speaker sent: {message}\n"
                  f"The first symbol is for COLOR, second for SHAPE.\n"
                  f"Which image (1-5) matches? Reply with just the number.")

    content.append({"type": "text", "text": prompt})

    for _ in range(attempts):
        reply = ask_model(content, max_tokens=10, use_sampling=False)
        digit = "".join(c for c in reply if c.isdigit())[:1]
        if digit in {"1", "2", "3", "4", "5"}:
            return int(digit) - 1

    raise ValueError(f"Listener never gave a valid pick. Last reply: {reply!r}")
