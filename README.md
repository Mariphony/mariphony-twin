# mariphony-twin

Ocean acoustic digital twin, emerging noise footprint simulator, and ecological risk engine for the **Mariphony** ecosystem (FastAPI on port `8003`).

## Modules

1. **`src/mariphony_twin/vessels/non_ais_mapper.py`**: AIS + passive-acoustic fusion to quantify the unmapped non-AIS "dark fleet" and export coastal noise-gap grids (dB re 1 uPa^2/Hz) and GeoJSON.
2. **`src/mariphony_twin/sources/emerging_noise.py`**: Source-level and `mariphony-physics`-backed spatial propagation models for `DeepSeaMiningSource`, `FloatingOffshoreWindSource`, `AquacultureDeterrentSource`, and `AutonomousMarineDroneSource`.
3. **`src/mariphony_twin/ecology/pcod.py`**: Stochastic 20-year Monte Carlo Population Consequences of Disturbance (PCoD) bioenergetic simulator with life-history presets (`ziphiidae`, `baleen_whale`, `vocal_teleost`, `benthic_crustacean`).
4. **`src/mariphony_twin/ecology/multi_stressor.py`**: Cumulative multi-stressor risk cube (acoustic, thermal, acidification, hypoxia, fishing) + 4-tier Lotka-Volterra marine food-web cascade solver.
5. **`api/main.py`**: FastAPI service on port `8003` exposing `/health`, `/v1/vessels/non-ais-gap`, `/v1/sources/footprint`, `/v1/ecology/pcod`, and `/v1/ecology/multi-stressor-cascade`.

## Quickstart

```bash
uv sync --extra dev
uv run ruff format . && uv run ruff check . && uv run mypy src tests && uv run pytest
uv run uvicorn api.main:app --host 0.0.0.0 --port 8003
```
