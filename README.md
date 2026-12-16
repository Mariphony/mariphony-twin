# mariphony-twin

**Ocean acoustic digital twin for non-AIS "dark fleet" vessel mapping, emerging industrial noise footprints, stochastic 20-year PCoD population dynamics, and 4-tier marine food-web cascades.**

Conventional ocean noise maps rely solely on commercial AIS transponders—missing coastal small-craft fleets—and evaluate single acoustic events in isolation rather than cumulative multi-stressor population consequences. `mariphony-twin` fuses AIS tracks with passive-acoustic detections, propagates emerging ocean industry footprints (deep-sea nodule mining, floating offshore wind, aquaculture deterrents, AUV/USV swarms) via `mariphony-physics`, and couples disturbance days to 20-year Monte Carlo Population Consequences of Disturbance (PCoD) and Lotka–Volterra trophic cascades via FastAPI (`:8003`).

---

## Visual Overview

### Live Ocean Twin Workspace
![Ocean Twin MapLibre + Deck.gl dark ocean map and 20-year PCoD population trajectory](docs/assets/twin-ocean-map.png)
*Live `mariphony-studio` Ocean Twin connected to `mariphony-twin :8003`: AIS vs. non-AIS dark fleet heatmaps, deep-sea mining acoustic rings, stressor zones, and 20-year stochastic PCoD trajectory.*

### Stochastic 20-Year PCoD & Multi-Stressor Food-Web Cascade
![20-year PCoD population trajectory comparing baseline vs disturbed baleen whales and Ziphiidae](docs/assets/pcod_population_trajectory.png)
*Monte Carlo PCoD simulations (`n = 300`) linking repeated acoustic foraging disruption and communication masking to energy reserve depletion, fertility decline, and quasi-extinction risk.*

![4-tier marine food-web biomass cascade under additive vs synergistic multi-stressors](docs/assets/food_web_cascade.png)
*4-tier bioenergetic Lotka–Volterra cascade (`plankton_larvae → forage_fish → benthic_invertebrates → apex_marine_mammals`) contrasting additive vs. synergistic interaction matrices across noise, warming, acidification, hypoxia, and fishing.*

---

## Architecture

```mermaid
flowchart LR
    PHY["mariphony-physics<br/>Spreading + F–G Absorption"] --> SRC["sources/emerging_noise.py<br/>Deep-Sea Mining · Wind · Aquaculture · Drones"]
    AIS["AIS Tracks +<br/>Acoustic Detections"] --> VES["vessels/non_ais_mapper.py<br/>Dark-Fleet Coastal Noise Gap Grid"]
    SRC & VES --> PCOD["ecology/pcod.py<br/>20-yr Monte Carlo PCoD"]
    SRC & VES --> WEB["ecology/multi_stressor.py<br/>4-Tier Trophic Cascade"]
    SRC & VES & PCOD & WEB --> API["FastAPI :8003<br/>/v1/vessels · /v1/sources · /v1/ecology"]
```

---

## Quickstart & API

```bash
uv sync --extra dev
uv run pytest -q

# Start Ocean Twin FastAPI service on port 8003
uv run uvicorn api.main:app --host 127.0.0.1 --port 8003
```

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/health` | `GET` | Service readiness probe |
| `/v1/vessels/non-ais-gap` | `POST` | Fuses AIS + acoustic detections into coastal noise-gap grids (dB delta & dark-fleet fraction) |
| `/v1/sources/footprint` | `POST` | Computes GeoJSON contours + radial SPL & particle-motion profiles for emerging ocean sources |
| `/v1/ecology/pcod` | `POST` | Runs 20-year Monte Carlo PCoD trajectories (`mean`, `p05`, `p50`, `p95`, quasi-extinction probability) |
| `/v1/ecology/multi-stressor-cascade` | `POST` | Computes cumulative additive/synergistic risk index and 4-tier trophic biomass trajectories |

---

## Scientific References

| Implemented Module / Model | Reference |
| :--- | :--- |
| Deep-sea nodule mining collector, riser & midwater plume acoustics (`DeepSeaMiningSource`) | Williams, R., Erbe, C., Duncan, A., Nielsen, K., Washburn, T., & Smith, C. (2022). Noise from deep-sea mining may span vast ocean areas. *Science*, 377(6602), 157–158. https://doi.org/10.1126/science.abo2804 |
| Population Consequences of Disturbance bioenergetic framework (`ecology/pcod.py`) | Pirotta, E., Booth, C. G., Costa, D. P., Fleishman, E., Kraus, S. D., Lusseau, D., Moretti, D., New, L. F., Schick, R. S., Schwarz, L. K., Simmons, S. E., Thomas, L., Tyack, P. L., Weise, M. J., Wells, R. S., & Harwood, J. (2018). Understanding the population consequences of disturbance. *Ecology and Evolution*, 8(19), 9934–9946. https://doi.org/10.1002/ece3.4458 |
| pH-aware seawater absorption & propagation attenuation | Francois, R. E., & Garrison, G. R. (1982). *JASA*, 72(3), 896–907 (https://doi.org/10.1121/1.388170) & 72(6), 1879–1890 (https://doi.org/10.1121/1.388673); Hester, K. C., et al. (2008). *Geophysical Research Letters*, 35(19), L19601 (https://doi.org/10.1029/2008GL034913). |
| Global Anthropocene ocean soundscape & multi-stressor synthesis | Duarte, C. M., et al. (2021). The soundscape of the Anthropocene ocean. *Science*, 371(6529), eaba4658. https://doi.org/10.1126/science.aba4658 |

---

## Mariphony Ecosystem

Part of the 8-repository [**Mariphony**](https://github.com/Mariphony) ecosystem:
[`mariphony-spec`](https://github.com/Mariphony/mariphony-spec) ·
[`mariphony-physics`](https://github.com/Mariphony/mariphony-physics) ·
[`mariphony-vault`](https://github.com/Mariphony/mariphony-vault) ·
[`mariphony-ai`](https://github.com/Mariphony/mariphony-ai) ·
[**`mariphony-twin`**](https://github.com/Mariphony/mariphony-twin) ·
[`mariphony-policy`](https://github.com/Mariphony/mariphony-policy) ·
[`mariphony-hw`](https://github.com/Mariphony/mariphony-hw) ·
[`mariphony-studio`](https://github.com/Mariphony/mariphony-studio)

## License

Licensed under the [Apache License 2.0](LICENSE).
