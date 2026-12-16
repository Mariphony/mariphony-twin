# Copilot Instructions for `mariphony-twin`

`mariphony-twin` is the ocean acoustic digital twin and ecological simulation engine for the Mariphony ecosystem, running a FastAPI service on port `8003`.

## Mandatory Pre-Commit Verification

Run all four checks before every commit:

```bash
uv run ruff format . && uv run ruff check . && uv run mypy src tests && uv run pytest
```

## Architecture

- `src/mariphony_twin/vessels/non_ais_mapper.py`: Fuses AIS vessel tracks with coastal passive-acoustic boat detections to map the unmapped "dark fleet" and compute spatial noise-gap grids (dB re 1 uPa^2/Hz) + GeoJSON.
- `src/mariphony_twin/sources/emerging_noise.py`: Parameterized acoustic source-level & propagation footprint models (`DeepSeaMiningSource`, `FloatingOffshoreWindSource`, `AquacultureDeterrentSource`, `AutonomousMarineDroneSource`) delegating seawater sound speed, Francois-Garrison absorption, and spherical-wave particle motion to `mariphony-physics`.
- `src/mariphony_twin/ecology/pcod.py`: Stochastic 20-year Monte Carlo Population Consequences of Disturbance (PCoD) bioenergetic simulator with presets for `ziphiidae`, `baleen_whale`, `vocal_teleost`, and `benthic_crustacean`.
- `src/mariphony_twin/ecology/multi_stressor.py`: Cumulative multi-stressor risk cube (acoustic + warming + acidification + hypoxia + fishing) and 4-tier Lotka-Volterra food-web cascade solver.
- `api/main.py`: FastAPI service on port `8003` with env-configurable CORS (`MARIPHONY_TWIN_CORS_ORIGINS`).

## Engineering Standards

- Strict SI units, NumPy-style docstrings, and strict `mypy` typing (`src`, `api`, `tests`).
- Never duplicate `mariphony-physics` seawater or particle-motion equations—import and call them directly.
