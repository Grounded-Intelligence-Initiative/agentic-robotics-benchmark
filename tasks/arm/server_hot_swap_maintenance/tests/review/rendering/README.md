# Rendering integration review

This change is based on PR #236 at b87856b8d79fabc9f29dc47e2001b9f475daa97e.
It replaces RGB rendering with CPU Filament using the pinned MuJoCo 3.16 bindings.
The original camera sizes, poses, frusta, near/far planes, geometry, controls,
physics, grading, anchors, episode sets, time limits, and sensor-noise formulas remain.
No GPU or OVRTX installation is required by the task image.

## Runtime

`tests/srv_render.py` and its commissioning-service copy own a process-wide,
thread-bound Filament context on Vulkan/lavapipe. A drawn model copy holds PBR
lighting/material settings. The live physics model is not modified by the renderer.
A failed render raises an environmental error; there is no silent fallback.
The existing MuJoCo 3.16-specific deterministic dithering method is adapted from
`lab_sample_handling/tests/lab_render.py`. This binding depends on that pinned version.

The LED material is self-lit, with the original live RGB values, gain and flicker.
Its dimensions, occlusion, poses and state logic remain unchanged. There is no bloom.
The image light is rebound when models switch. Geometry materials are created on
first update, so live LED materials are applied after that update.

Depth still comes from the original OSMesa metric-depth renderer. The original
`depth_sensor` uses RGB luminance to simulate dark-surface dropout; therefore new
lighting can change missing-depth pixels. It would be incorrect to claim that the
entire sensor depth image is byte-identical to the original RGB backend. Raw metric
depth and values valid in both images are checked separately.

## Offline reference and light bake

The review tools capture public d1 states (reset and real OSC approaches to c0/c8),
export them using MuJoCo's USD exporter, and render OVRTX reference images. The
presentation camera is explicitly separate from the three native sensor cameras.
The latter retain their original intrinsics and 4:3 aspect ratio.

Only the static floor and lighting contribute to the HDR environment probe.
Robots, server, tools and LEDs are excluded: no state-specific illumination is baked.
Six 256-pixel HDR faces use 48 OVRTX steps. Filament cmgen 1.81.0 prefilters the
horizontal cross with `--format=ktx --size=64`. The resulting 129428-byte cube map
is small enough to travel with the task. Both copies carry its hash and provenance
in `render_assets/bake-provenance.json`. Large USD, HDR and reference outputs stay
in the external validation evidence directory, outside the task and Git history.

Reproduce using the pinned task image with the task mounted read-only at `/task`
and a writable output folder at `/review`. Run `export-scenes.py` there first.
On an OVRTX 0.7 / MuJoCo 3.16 / USD-equipped GPU host, set `SRV_REVIEW_DIR` to that
output folder and run `make-usd.py`, `render-ovrtx.py`, then `bake-probe.py`.
Run cmgen on `baked-light/room-probe-cross.hdr` and compare the provenance before
replacing either task asset. These are reviewer tools, not agent tools or grading.

## Validation boundaries

`check-runtime.py` checks repeated RGB-D bytes, d1/d2/d1 scene switching and
unchanged model physics/camera arrays. Two fresh processes produced matching RGB
hashes for all nine views. Warm CPU renders measured about 0.03-0.11 seconds;
first process initialization was about 2.5 seconds on the validation host.
`check-led-views.py --mode wrist` uses true geometry to select views and actual OSC
motion to reach them. It is a visibility diagnostic, not an autonomous solution.
`check-occlusion-depth.py` additionally mounts the original task at `/original`
and compares reset-state LED occlusion and metric depth against its renderer.

The production Dockerfile checks RGB-D rendering as the isolated service account.
Service and verifier renderer/module/asset files must be byte-identical.

Full ALE untouched/oracle validation and a fresh frontier-model episode are still
required on the committed rendering change. The previous original-render score
0.30 is historical evidence only; it is not a post-render score. Do not call the
entire workflow accepted until native results, trajectory integrity/secret scan,
and maintainer review of this change are complete.
