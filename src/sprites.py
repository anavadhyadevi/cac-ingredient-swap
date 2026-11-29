"""Match an ingredient name to a pixel-art sprite from assets/sprites/."""
import base64
import re
from pathlib import Path

SPRITE_DIR = Path(__file__).resolve().parent.parent / "assets" / "sprites"

# Order matters: the first rule that matches wins, so specific names come before general ones.
RULES = [
    (r"noodle", "noodles"),
    (r"peanut", "peanut"),
    (r"coconut", "coconut"),
    (r"walnut|pecan|almond|cashew|hazelnut|pistachio|macadamia|pine nut|\bnuts?\b|nutella", "nut"),
    (r"cream cheese|cheese|parmesan|mozzarella|cheddar|feta|ricotta|romano|gruyere|velveeta", "cheese"),
    (r"broth|stock|soup|bouillon", "soup"),
    (r"tartar|baking powder|baking soda|yeast|gelatin", "jar"),
    (r"ice cream", "vanilla"),
    (r"sour cream|whipped|cream", "cream"),
    (r"yogurt", "yogurt"),
    (r"milk|half-and-half", "milk"),
    (r"butter|margarine|ghee|shortening", "butter"),
    (r"\beggs?\b", "egg"),
    (r"chicken|turkey|poultry|duck", "chicken"),
    (r"beef|steak|veal|meatball|ground beef", "beef"),
    (r"bacon", "bacon"),
    (r"\bham\b|pork|sausage|pepperoni|lamb|chorizo|prosciutto|lard|salami", "pork"),
    (r"fish|salmon|tuna|cod|anchov|tilapia", "fish"),
    (r"shrimp|crab|lobster|scallop|clam|oyster|prawn", "shrimp"),
    (r"tomato", "tomato"),
    (r"carrot", "carrot"),
    (r"onion|shallot|scallion|leek|chive", "onion"),
    (r"garlic", "garlic"),
    (r"potato|yam", "potato"),
    (r"lemon|lime", "lemon"),
    (r"apple", "apple"),
    (r"banana", "banana"),
    (r"orange|tangerine", "orange"),
    (r"berry|berries|cranberr|jam\b|jelly|preserves", "berry"),
    (r"raisin|grape|currant|\bdates?\b", "grapes"),
    (r"cake mix|cake|brownie", "cake"),
    (r"cookie|cracker|graham|biscuit", "cookie"),
    (r"\bpie\b|pie crust|pastry", "pie"),
    (r"bread|crumb|bun\b|buns|tortilla|roll\b|rolls|crouton|dough|bisquick|stuffing", "bread"),
    (r"noodle", "noodles"),
    (r"pasta|spaghetti|macaroni|penne|lasagna|orzo|linguine|fettuccine|ravioli", "pasta"),
    (r"rice|couscous|\boat|barley|quinoa|cereal|granola", "rice"),
    (r"flour|wheat|cornmeal|cornstarch|starch|semolina", "flour"),
    (r"\bcorn\b|corn kernels|hominy", "corn"),
    (r"\bsalt\b", "salt"),
    (r"black pepper|white pepper|ground pepper|^pepper$|peppercorn", "salt"),
    (r"chili|chile|cayenne|jalapeno|paprika|hot sauce|red pepper flakes|tabasco|pepper flakes", "chili"),
    (r"pepper|capsicum", "pepper"),
    (r"mushroom", "mushroom"),
    (r"broccoli|cauliflower|asparagus|artichoke", "broccoli"),
    (r"lettuce|spinach|cabbage|kale|celery|greens|arugula|salad", "greens"),
    (r"cucumber|zucchini|squash|pickle", "cucumber"),
    (r"eggplant", "eggplant"),
    (r"avocado|guacamole", "avocado"),
    (r"olive|oil\b|\boil", "oil"),
    (r"honey|syrup|molasses", "honey"),
    (r"sugar|sweetener|candy|marshmallow|frosting|icing", "sugar"),
    (r"chocolate|cocoa|cacao|chips", "chocolate"),
    (r"vanilla|extract|flavoring", "vanilla"),
    (r"ginger", "ginger"),
    (r"salt|seasoning", "salt"),
    (r"cinnamon|nutmeg|cumin|clove|turmeric|spice|curry|cardamom|allspice|mustard seed|powder", "jar"),
    (r"parsley|basil|cilantro|oregano|thyme|rosemary|sage|dill|mint|bay leaf|herb|tarragon|marjoram", "herbs"),
    (r"bean|chickpea|lentil|hummus", "beans"),
    (r"\bpeas?\b", "peas"),
    (r"tofu|tempeh|seitan", "tofu"),
    (r"wine|vinegar|beer|rum|brandy|liqueur|sherry", "wine"),
    (r"soy sauce|tamari", "soy"),
    (r"sauce|ketchup|mayonnaise|mustard|dressing|salsa|paste|worcestershire|relish", "sauce"),
    (r"water|juice|\bice\b", "water"),
]
_COMPILED = [(re.compile(p), name) for p, name in RULES]
_CACHE = {}


def sprite_name(ingredient):
    text = ingredient.lower().strip()
    for pat, name in _COMPILED:
        if pat.search(text):
            return name
    return "bowl"


def sprite_uri(name):
    """Data URI for a sprite, so the page needs no extra files."""
    if name not in _CACHE:
        path = SPRITE_DIR / f"{name}.png"
        if not path.exists():
            path = SPRITE_DIR / "bowl.png"
        _CACHE[name] = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
    return _CACHE[name]


def uri_for(ingredient):
    return sprite_uri(sprite_name(ingredient))
