"""
In Falsus Iota piece definitions.

Generated from the user's card_presets.json.
Coordinates are flat-top axial (q, r) offsets, normalised so that
the lexicographically smallest cell is (0, 0).

No rotations or reflections are implied; pieces may only be translated.

Naming:
    Red1 ... Red3   = Tier I
    Red4 ... Red6   = Tier II
    Red7 ... Red8   = Tier III / Extended
"""

COLOUR_CODES = {
    "Red": "#d43d55",
    "Blue": "#168ca9",
    "Green": "#168d76",
    "Yellow": "#c5a52a",
    "Purple": "#9144a8",
}

PIECES = {
    "Red1": [(0, 0)],
    "Red2": [(0, 0), (1, 0)],
    "Red3": [(0, 0), (0, 1), (1, -1)],
    "Red4": [(0, 0), (1, -1), (2, -1), (2, 0), (3, 0)],
    "Red5": [(0, 0), (0, 1), (0, 2), (1, 1), (2, 1)],
    "Red6": [(0, 0), (1, -1), (1, 0), (2, 0), (2, 1)],
    "Red7": [(0, 0), (1, -1), (2, -1), (3, -2), (4, -2), (5, -3)],
    "Red8": [(0, 0), (1, -1), (1, 0), (2, -2), (2, -1), (2, 0), (3, -2), (3, -1)],
    "Blue1": [(0, 0)],
    "Blue2": [(0, 0), (0, 1)],
    "Blue3": [(0, 0), (1, 0), (2, -1)],
    "Blue4": [(0, 0), (0, 1), (1, 0), (2, 0)],
    "Blue5": [(0, 0), (0, 1), (1, -1), (2, -1), (2, 0)],
    "Blue6": [(0, 0), (1, -1), (1, 1), (2, -1), (2, 0), (3, -1)],
    "Blue7": [(0, 0), (1, 0), (2, -1), (3, -1), (4, -2), (5, -2)],
    "Blue8": [(0, 0), (0, 1), (1, -1), (1, 1), (2, -1), (2, 0)],
    "Green1": [(0, 0)],
    "Green2": [(0, 0), (0, 1)],
    "Green3": [(0, 0), (1, -1), (2, -1)],
    "Green4": [(0, 0), (0, 1), (1, 0), (1, 1)],
    "Green5": [(0, 0), (0, 3), (1, 0), (1, 1), (1, 2)],
    "Green6": [(0, 0), (0, 1), (0, 2), (1, -1), (1, 1)],
    "Green7": [(0, 0), (1, -1), (2, -2), (3, -3), (4, -4), (5, -5)],
    "Green8": [(0, 0), (0, 1), (1, -1), (1, 0), (1, 1), (2, -1), (2, 0)],
    "Yellow1": [(0, 0)],
    "Yellow2": [(0, 0), (1, -1)],
    "Yellow3": [(0, 0), (0, 1), (1, 0)],
    "Yellow4": [(0, 0), (1, -1), (1, 0), (2, -1)],
    "Yellow5": [(0, 0), (0, 1), (1, -1), (1, 0), (2, -1)],
    "Yellow6": [(0, 0), (0, 1), (1, -1), (1, 0), (1, 1), (2, 0)],
    "Yellow7": [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5)],
    "Yellow8": [(0, 0), (0, 1), (1, -1), (1, 0), (1, 1), (2, -1), (2, 0), (3, -1)],
    "Purple1": [(0, 0)],
    "Purple2": [(0, 0), (1, -1)],
    "Purple3": [(0, 0), (0, 1), (0, 2)],
    "Purple4": [(0, 0), (0, 1), (1, -1), (1, 0), (2, -2)],
    "Purple5": [(0, 0), (1, -1), (2, -1), (3, -1), (4, -2)],
    "Purple6": [(0, 0), (1, 0), (2, -1), (3, -2), (4, -2)],
    "Purple7": [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0)],
    "Purple8": [(0, 0), (1, -2), (1, -1), (1, 0), (1, 1), (1, 2), (2, 0)],
}

# Tier I and Tier II pieces (Base).
BASE_PIECES = {
    name: shape for name, shape in PIECES.items()
    if int(name[len(name.rstrip("0123456789")):]) <= 6
}

# Tier III pieces (Extended).
EXTENDED_PIECES = {
    name: shape for name, shape in PIECES.items()
    if int(name[len(name.rstrip("0123456789")):]) >= 7
}

# Convenience lookup by colour.
PIECES_BY_COLOUR = {
    colour: {
        f"{colour}{index}": PIECES[f"{colour}{index}"]
        for index in range(1, 9)
    }
    for colour in COLOUR_CODES
}

VALIDATION_CELL_COUNTS = {'Red': [1, 2, 3, 5, 5, 5, 6, 8], 'Blue': [1, 2, 3, 4, 5, 6, 6, 6], 'Green': [1, 2, 3, 4, 5, 5, 6, 7], 'Yellow': [1, 2, 3, 4, 5, 6, 6, 8], 'Purple': [1, 2, 3, 5, 5, 5, 6, 7]}
