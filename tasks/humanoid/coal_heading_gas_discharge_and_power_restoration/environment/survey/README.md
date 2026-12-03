# Survey photos

Camera frames the robot took while it recovered two other headings of the mine (`heading_a`, `heading_b`): other
stoppages and causes, other gas and cavities, each heading with its own length, layout and installation tolerances,
and each episode with its own camera white balance, exposure and dust. Neither heading is among the graded episodes;
what these photos show is those headings' own.

The frames were taken in pairs, the head camera's and the working hand's wrist camera's, just before that hand closed
on something (a switch's handle or flap, a button, the starter's selector, a handwheel's rim, a door's pull lever, the
sampling pole, an ejector's handle, an air outlet's lever, the duct ring's handle; the job step is in the frame's
`what`), plus a few looks where the robot stood (the mixing point's hook with the alarm on it, a roof cavity).

Each frame is three files: `<NN>_<what>_<camera>.json` (what `get_camera` returned for it, less the two images:
`camera`, `width`, `height`, `intrinsics`, `pose_in_site`, `sim_time`, `exposure_gain`, `depth_unit_m`,
`depth_invalid_value`; plus
`what` and `files`), `..._rgb.png` (the colour image) and `..._depth_mm.png` (16-bit depth in millimetres, 0 = no
reading). `mine_client.load_frame("<...>.json")` returns the reply `get_camera` gave for the frame, so
`mine_client.decode_frame()` reads it like a live one.

A frame's `pose_in_site` is the camera's pose as the robot knew it then (its localised base and its kinematics), in
that heading's mine frame: the same frame as the district plan, with that heading's own equipment positions.
