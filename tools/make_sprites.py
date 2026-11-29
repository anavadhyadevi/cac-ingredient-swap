"""Turn emoji into small pixel-art food sprites (26x26 PNG, limited palette, dark outline).

    python tools/make_sprites.py            # writes assets/sprites/*.png

The finished PNGs are committed, so the demo never needs this script or the emoji font.
Emoji glyphs come from Noto Color Emoji (Apache 2.0).
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"
OUT = Path(__file__).resolve().parent.parent / "assets" / "sprites"
SIZE = 26            # final sprite size in pixels (shown 4x bigger with crisp edges)
INNER = 22           # food area, leaving 2px for the outline
COLOURS = 16
OUTLINE = (58, 38, 30, 255)

SPRITES = {
    "butter": "🧈", "milk": "🥛", "egg": "🥚", "cheese": "🧀", "chicken": "🍗", "beef": "🥩",
    "bacon": "🥓", "pork": "🍖", "fish": "🐟", "shrimp": "🦐", "tomato": "🍅", "carrot": "🥕",
    "onion": "🧅", "garlic": "🧄", "potato": "🥔", "lemon": "🍋", "apple": "🍎", "banana": "🍌",
    "orange": "🍊", "berry": "🍓", "grapes": "🍇", "coconut": "🥥", "peanut": "🥜", "nut": "🌰",
    "bread": "🍞", "pasta": "🍝", "rice": "🍚", "noodles": "🍜", "flour": "🌾", "corn": "🌽",
    "pepper": "🫑", "chili": "🌶️", "mushroom": "🍄", "broccoli": "🥦", "greens": "🥬",
    "cucumber": "🥒", "eggplant": "🍆", "avocado": "🥑", "oil": "🫒", "honey": "🍯",
    "sugar": "🍬", "salt": "🧂", "chocolate": "🍫", "vanilla": "🍦", "ginger": "🫚",
    "herbs": "🌿", "cream": "🍦", "yogurt": "🥛", "tofu": "🧊", "beans": "🫘", "peas": "🫛",
    "soup": "🍲", "wine": "🍷", "soy": "🍶", "sauce": "🥫", "pie": "🥧", "cake": "🎂",
    "cookie": "🍪", "water": "💧", "jar": "🫙", "bowl": "🥣", "mystery": "❓", "star": "⭐",
    "pot": "🍳",
}


def render(ch):
    font = ImageFont.truetype(FONT, 109)
    canvas = Image.new("RGBA", (160, 160), (0, 0, 0, 0))
    ImageDraw.Draw(canvas).text((10, 10), ch, font=font, embedded_color=True)
    canvas = canvas.crop(canvas.getbbox())
    side = max(canvas.size)
    square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    square.paste(canvas, ((side - canvas.width) // 2, (side - canvas.height) // 2))
    small = square.resize((INNER, INNER), Image.LANCZOS)
    alpha = small.getchannel("A").point(lambda a: 255 if a > 110 else 0)
    rgb = small.convert("RGB").quantize(colors=COLOURS, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).convert("RGB")
    sprite = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    food = Image.merge("RGBA", (*rgb.split(), alpha))
    sprite.paste(food, ((SIZE - INNER) // 2, (SIZE - INNER) // 2), food)
    # one-pixel dark outline around the food
    px = sprite.load()
    mask = [[px[x, y][3] > 0 for x in range(SIZE)] for y in range(SIZE)]
    for y in range(SIZE):
        for x in range(SIZE):
            if mask[y][x]:
                continue
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < SIZE and 0 <= ny < SIZE and mask[ny][nx]:
                    px[x, y] = OUTLINE
                    break
    return sprite


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, ch in SPRITES.items():
        render(ch).save(OUT / f"{name}.png")
    print(len(SPRITES), "sprites written to", OUT)
