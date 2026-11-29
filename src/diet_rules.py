"""Keyword-based diet rules.

These are heuristics, not nutrition science. Run `python -m src.inspect_rules`
and read the lists before trusting any number that depends on them.
"""
import re

import numpy as np

DIETS = ["none", "vegetarian", "vegan", "dairy_free", "gluten_free", "nut_free"]
DIET_ID = {d: i for i, d in enumerate(DIETS)}


def _rx(*words):
    return re.compile(r"\b(?:" + "|".join(words) + r")\b")


MEAT = _rx(
    "chicken", "beef", "pork", "bacon", "ham", "sausages?", "turkey", "lamb",
    "veal", "steaks?", "pepperoni", "salami", "hot dogs?", "duck", "venison",
    "mutton", "prosciutto", "chorizo", "ribs", "brisket", "meatballs?", "meat",
    "mince", "lard", "gelatin", "gelatine", "fish", "salmon", "tuna",
    "shrimps?", "prawns?", "crab", "crabmeat", "lobster", "anchov(?:y|ies)",
    "cod", "tilapia", "clams?", "oysters?", "scallops?", "sardines?",
    "worcestershire",
)
MEAT_OK = _rx("vegan", "vegetarian", "meatless", "imitation", "substitute", "mock")

DAIRY = _rx(
    "milk", "butter", "cheese", "cheeses", "cream", "yogurt", "yoghurt", "whey",
    "ghee", "buttermilk", "custard", "kefir", "casein", "paneer", "ricotta",
    "mozzarella", "parmesan", "cheddar", "feta", "mascarpone", "half and half",
)
DAIRY_OK = _rx(
    "coconut", "almond", "soy", "soya", "oat", "rice", "cashew", "peanut",
    "cocoa", "cacao", "shea", "apple", "cream of tartar", "vegan",
    "dairy[- ]free", "non[- ]?dairy", "butter beans?", "butter lettuce",
    "hemp", "flax",
)

EGG = _rx("eggs?", "mayonnaise", "mayo", "meringue")
EGG_OK = _rx("substitute", "replacer", "vegan", "eggless")

HONEY = _rx("honey")

GLUTEN = _rx(
    "wheat", "flour", "breads?", "breadcrumbs?", "bread crumbs?", "pasta",
    "noodles?", "spaghetti", "macaroni", "lasagn[ae]", "barley", "rye",
    "couscous", "semolina", "soy sauce", "crackers?", "cracker crumbs?",
    "tortillas?", "bulgur", "bisquick", "graham", "cake mix", "pie crusts?",
    "dough", "panko", "croutons?", "pretzels?", "orzo", "farro", "spelt",
    "seitan", "beer", "biscuits?", "rolls?", "buns?", "malt",
)
GLUTEN_OK = _rx(
    "gluten[- ]free", "rice", "almond", "coconut", "potato", "tapioca",
    "cassava", "buckwheat", "chickpea", "garbanzo", "corn tortillas?",
    "corn flour", "masa",
)

NUTS = _rx(
    "almonds?", "walnuts?", "pecans?", "cashews?", "pistachios?", "hazelnuts?",
    "peanuts?", "macadamias?", "pine nuts?", "brazil nuts?", "nuts?", "nutella",
    "filberts?",
)
NUTS_OK = _rx("nut[- ]free", "sunflower")


def _hit(rx, ok, text):
    return bool(rx.search(text)) and not (ok is not None and ok.search(text))


def is_forbidden(diet, ingredient):
    if diet == "none":
        return False
    meat = _hit(MEAT, MEAT_OK, ingredient)
    dairy = _hit(DAIRY, DAIRY_OK, ingredient)
    if diet == "vegetarian":
        return meat
    if diet == "vegan":
        return (meat or dairy or _hit(EGG, EGG_OK, ingredient)
                or bool(HONEY.search(ingredient)))
    if diet == "dairy_free":
        return dairy
    if diet == "gluten_free":
        return _hit(GLUTEN, GLUTEN_OK, ingredient)
    if diet == "nut_free":
        return _hit(NUTS, NUTS_OK, ingredient)
    raise ValueError(f"unknown diet: {diet}")


def forbidden_matrix(vocab):
    """Boolean array [n_diets, len(vocab)]; row 0 ('none') is all False."""
    m = np.zeros((len(DIETS), len(vocab)), dtype=bool)
    for j, ing in enumerate(vocab):
        for d in DIETS[1:]:
            m[DIET_ID[d], j] = is_forbidden(d, ing)
    return m
