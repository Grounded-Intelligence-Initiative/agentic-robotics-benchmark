# NOTICE - sources of this task's code and sites (verify / maintainers only; never shown to the agent)

- **The site model** (the vehicle, its arms, clamp, basket and lamps, the grid frame and its boards, the finds) is
  built from MuJoCo primitives in `rov_sim.py`; the silt, the plume, the current and the image formation are this
  task's own NumPy code; the cameras are drawn by MuJoCo's own renderer (OSMesa on the CPU). No third-party assets.
- **The sites**: `sites.json` holds the ten hidden sites, each `rov_sim.draw_site(seed)` for a 64-bit seed from
  `review/make_sets.py` (HIDDEN_SALT); `environment/commission_service/dev_sites.json` holds the four development
  sites (DEV_SALT). Development and hidden sites come from the same ranges (`rov_sim.SITE_RANGES`, `FIND_DIMS`).
- **The hidden episodes** (`hidden/episodes.json`) were chosen from the candidates of `review/make_sets.py` by the
  rule in `hidden/episode_selection.json` (the record of every candidate run).
- **The code**: `rov_sim.py`, `rov_env.py` and `episode.py` are byte-identical in tests/ and in
  `environment/commission_service/`; `rov_grade.py` is the grader's episode loop; `robotics_grader/` is the
  repository's kit, byte-identical to `shared/robotics_grader/`.
- **The numerics**: `numerics_check.py` and `numerics.json` are the fingerprint the grader checks before grading.
