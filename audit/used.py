"""neural/film.py as it was at 21:55 on 2026-12-22, so these tests don't change while Claude edits the live file."""
import importlib.util, sys
from pathlib import Path
import neural.memory
_s = importlib.util.spec_from_file_location("neural.film_2155", Path(__file__).with_name("film_2155.py")); _m = importlib.util.module_from_spec(_s); sys.modules[_s.name] = _m; _s.loader.exec_module(_m)
SKY, Film, Recall, Walker, levels = _m.SKY, _m.Film, _m.Recall, _m.Walker, _m.levels
