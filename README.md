# In Falsus — Hexagonal Puzzle Editor

A small PySide6 desktop prototype for manually defining In Falsus puzzle boards.

## Requirements

- Python 3.10+
- PySide6

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## Controls

- **S** — Paint mode. Left-click/drag colours playable cells; right-click/drag erases colour.
- **D** — Pan mode. Left-click/drag moves the canvas.
- **A** — Bounds mode. Left-click/drag adds playable cells; right-click/drag removes them.
- **Mouse wheel** — Zoom.
- **Ctrl+Z / Ctrl+Y** — Undo / redo.
- **Ctrl+S / Ctrl+O** — Save / open board JSON.

The board starts entirely out-of-bounds. Use Bounds mode to sketch one or more playable islands, then use Paint mode to colour cells within them. Removing a playable cell also clears its colour.

## Board format

Version 2 JSON stores painted cells separately from the playable-cell coordinate set. This allows disconnected playable islands and uncoloured playable cells. Version 1 files are still supported; their painted cells are treated as playable.
