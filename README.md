# In Falsus Hexagonal Puzzle Editor — prototype

## Requirements
- Python 3.10+
- PySide6

Install:
```bash
python -m pip install PySide6
```

Run:
```bash
python main.py
```

## Current prototype
- Flat-top hexagonal canvas using axial coordinates.
- Colour palette and eraser.
- Left-click / left-drag to paint.
- Right-click / right-drag to erase.
- Middle-drag to pan.
- Mouse wheel to zoom.
- Undo / redo.
- Save and load painted boards as JSON.

## Notes
This is the first editor milestone. Region metadata, piece inventory, penalty/Iota settings,
database presets and solving are intentionally not implemented yet.
The saved file stores logical axial coordinates and colours, not screen pixels.
