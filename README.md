# mariphony-twin

<p>
  <img src="https://img.shields.io/badge/release-v0.2.0--dev-0F0F12?style=flat-square&labelColor=09090B&color=38BDF8" alt="v0.2.0-dev" /> [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25317157.svg)](https://doi.org/10.5281/zenodo.25317157)
  <img src="https://img.shields.io/badge/service-FastAPI%20%3A8003-0F0F12?style=flat-square&labelColor=09090B&color=F59E0B" alt="FastAPI :8003" />
  <img src="https://img.shields.io/badge/propagation-2D%20Gaussian%20Beam-0F0F12?style=flat-square&labelColor=09090B&color=38BDF8" alt="2D Gaussian Beam" />
  <img src="https://img.shields.io/badge/sensitivity-Sobol%20S_i%20%2F%20S_Ti-0F0F12?style=flat-square&labelColor=09090B&color=10B981" alt="Sobol Sensitivity" />
  <img src="https://img.shields.io/badge/license-Apache--2.0-0F0F12?style=flat-square&labelColor=09090B&color=A1A1AA" alt="Apache-2.0" />
</p>

**Ocean acoustic digital twin for AIS CSV/GeoJSON + non-AIS "dark fleet" mapping, analytical & 2D Gaussian-beam ray-traced industrial noise footprints, stochastic 20-year PCoD dynamics + Sobol global sensitivity (`S_i` / `S_Ti`), and 4-tier marine food-web cascades.**

![Live Ocean Twin MapLibre & Policy Slowdown Corridor Demo](docs/assets/demo-twin-policy.gif)

Conventional ocean noise maps rely solely on commercial AIS transponders—missing coastal small-craft fleets—use uniform spreading without bathymetry, and leave bioenergetic parameter uncertainty unquantified. `mariphony-twin` ingests real AIS CSV/GeoJSON tracks with Wales–Heitmeyer/Ross source-level scaling, fuses them with passive acoustics, propagates emerging industry noise via `mariphony-physics`'s 2D Gaussian Beam Ray Tracer, and ranks PCoD population decline drivers via Saltelli (2010) Sobol sensitivity indices.

---

## Scientific Figures & Live Twin

![Sobol global sensitivity analysis (S_i and S_Ti) for Ziphiidae and Baleen Whale PCoD decline](docs/assets/pcod_sobol_sensitivity.png)
*Variance-based Sobol first-order (`S_i`) and total-effect (`S_Ti`) sensitivity indices (`Saltelli et al., 2010`) identifying which bioenergetic parameters dominate 20-year PCoD population decline uncertainty.*

![20-year PCoD population trajectory comparing baseline vs disturbed baleen whales and Ziphiidae](docs/assets/pcod_population_trajectory.png)
*Monte Carlo PCoD simulations (`n = 300`) linking repeated acoustic foraging disruption and communication masking to energy depletion, fertility decline, and quasi-extinction risk.*

![4-tier marine food-web biomass cascade under additive vs synergistic multi-stressors](docs/assets/food_web_cascade.png)
*4-tier bioenergetic Lotka–Volterra cascade (`plankton_larvae → forage_fish → benthic_invertebrates → apex_marine_mammals`) contrasting additive vs. synergistic multi-stressor interactions.*

![Ocean Twin MapLibre + Deck.gl dark ocean map](docs/assets/twin-ocean-map.png)

---

## Quickstart & API

```bash
uv sync --extra dev
uv run pytest -q
uv run uvicorn api.main:app --host 127.0.0.1 --port 8003
```

<details>
<summary><strong>REST API Endpoints (<code>:8003</code>)</strong></summary>

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/health` | `GET` | Service readiness probe |
| `/v1/vessels/non-ais-gap` | `POST` | Fuses AIS + acoustic detections into coastal noise-gap grids (dB delta & dark-fleet fraction) |
| `/v1/sources/footprint` | `POST` | Computes GeoJSON contours + radial SPL & particle-motion profiles (`propagation_mode`: `"analytical"` or `"ray_trace"`) |
| `/v1/ecology/pcod` | `POST` | Runs 20-year Monte Carlo PCoD trajectories (`mean`, `p05`, `p50`, `p95`, quasi-extinction probability) |
| `/v1/ecology/pcod-sensitivity` | `POST` | Computes ranked Sobol first-order `S_i` and total-effect `S_Ti` indices across PCoD parameters |
| `/v1/ecology/multi-stressor-cascade` | `POST` | Computes cumulative additive/synergistic risk index and 4-tier trophic biomass trajectories |

</details>

---

## Scientific References & Citation

See [`CITATION.cff`](CITATION.cff) for machine-readable citation metadata (CFF 1.2.0).

| Implemented Module / Model | Reference |
| :--- | :--- |
| Deep-sea nodule mining collector, riser & midwater plume acoustics (`DeepSeaMiningSource`) | Williams, R., Erbe, C., Duncan, A., Nielsen, K., Washburn, T., & Smith, C. (2022). Noise from deep-sea mining may span vast ocean areas. *Science*, 377(6602), 157–158. https://doi.org/10.1126/science.abo2804 |
| Population Consequences of Disturbance bioenergetic framework (`ecology/pcod.py`) | Pirotta, E., Booth, C. G., Costa, D. P., Fleishman, E., Kraus, S. D., Lusseau, D., Moretti, D., New, L. F., Schick, R. S., Schwarz, L. K., Simmons, S. E., Thomas, L., Tyack, P. L., Weise, M. J., Wells, R. S., & Harwood, J. (2018). Understanding the population consequences of disturbance. *Ecology and Evolution*, 8(19), 9934–9946. https://doi.org/10.1002/ece3.4458 |
| Sobol variance-based global sensitivity analysis (`ecology/sensitivity.py`) | Saltelli, A., Annoni, P., Azzini, I., Campolongo, F., Ratto, M., & Tarantola, S. (2010). Variance based sensitivity analysis of model output. Design and estimator for the total sensitivity index. *Computer Physics Communications*, 181(2), 259–270. https://doi.org/10.1016/j.cpc.2009.09.018 |
| 2D range-dependent Gaussian beam propagation (`propagation_mode="ray_trace"`) | Jensen, F. B., Kuperman, W. A., Porter, M. B., & Schmidt, H. (2011). *Computational Ocean Acoustics* (2nd ed.). Springer. https://doi.org/10.1007/978-1-4419-8678-8 |
| AIS merchant ship source-level scaling (`vessels/ais_ingest.py`) | Wales, S. C., & Heitmeyer, R. M. (2002). An ensemble source spectra model for merchant ship-radiated noise. *JASA*, 111(3), 1211–1231. https://doi.org/10.1121/1.1427355; Ross, D. (1976). *Mechanics of Underwater Noise*. |
| pH-aware seawater absorption & propagation attenuation | Francois, R. E., & Garrison, G. R. (1982). *JASA*, 72(3), 896–907 (https://doi.org/10.1121/1.388170) & 72(6), 1879–1890 (https://doi.org/10.1121/1.388673); Hester, K. C., et al. (2008). *Geophysical Research Letters*, 35(19), L19601 (https://doi.org/10.1029/2008GL034913). |
| Global Anthropocene ocean soundscape & multi-stressor synthesis | Duarte, C. M., et al. (2021). The soundscape of the Anthropocene ocean. *Science*, 371(6529), eaba4658. https://doi.org/10.1126/science.aba4658 |

---

**Mariphony Ecosystem:** [`mariphony-spec`](https://github.com/Mariphony/mariphony-spec) · [`mariphony-physics`](https://github.com/Mariphony/mariphony-physics) · [`mariphony-vault`](https://github.com/Mariphony/mariphony-vault) · [`mariphony-ai`](https://github.com/Mariphony/mariphony-ai) · [**`mariphony-twin`**](https://github.com/Mariphony/mariphony-twin) · [`mariphony-policy`](https://github.com/Mariphony/mariphony-policy) · [`mariphony-hw`](https://github.com/Mariphony/mariphony-hw) · [`mariphony-studio`](https://github.com/Mariphony/mariphony-studio) · [Apache-2.0](LICENSE)
