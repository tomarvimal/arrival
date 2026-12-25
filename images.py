"""Make 16 images: 4 shapes x 4 colours."""
import math
from pathlib import Path
from PIL import Image, ImageDraw

SHAPES = ["circle", "square", "triangle", "star"]
COLOURS = {"red": (220, 40, 40), "blue": (40, 90, 220),
           "green": (30, 160, 70), "yellow": (240, 200, 20)}


def star_points(center, outer_radius, inner_radius):
    points = []
    for point_index in range(10):
        radius = outer_radius if point_index % 2 == 0 else inner_radius
        angle = -math.pi / 2 + point_index * math.pi / 5
        points.append((center + radius * math.cos(angle),
                       center + radius * math.sin(angle)))
    return points


def draw_image(shape_name, colour_name):
    image = Image.new("RGB", (224, 224), "white")
    draw = ImageDraw.Draw(image)
    fill = COLOURS[colour_name]
    if shape_name == "circle":
        draw.ellipse((52, 52, 172, 172), fill=fill)
    elif shape_name == "square":
        draw.rectangle((57, 57, 167, 167), fill=fill)
    elif shape_name == "triangle":
        draw.polygon([(112, 45), (45, 170), (179, 170)], fill=fill)
    else:
        draw.polygon(star_points(112, 75, 32), fill=fill)
    return image


def make_all_images(folder="images", force=False):
    """Generate all shape/colour images.

    Args:
        folder: Output directory
        force: If True, regenerate even if images exist

    Returns:
        List of image paths
    """
    Path(folder).mkdir(exist_ok=True)
    paths = []
    for colour_name in COLOURS:
        for shape_name in SHAPES:
            path = Path(folder) / f"{colour_name}_{shape_name}.png"
            # Only generate if missing or forced
            if force or not path.exists():
                draw_image(shape_name, colour_name).save(path)
            paths.append(path)
    return paths


if __name__ == "__main__":
    print(f"Saved {len(make_all_images())} images")