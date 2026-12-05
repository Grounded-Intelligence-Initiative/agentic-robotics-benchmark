# Ordinary controller v3: focused RGB-D perception revision

This is a complete source candidate, not a new evaluation result.
Use the original baseline97a09f91ce70 and original cases.json/public kit.
Do not substitute this session's observation294a8198b69f for the baseline.

## Package and validation gate
Host copies cases.json, baseline.json, robot_kinematics.json and rgbd_client.py
beside controller.py. baseline.json must contain the full original RGB-D
observation97a09f91ce70, optionally wrapped under obs.
Mark run.sh executable; entry point /home/user/submission/run.sh.
The public dependencies NumPy/SciPy/Pillow/OpenCV remain unchanged.

First compile and run python3 self_test.py with actual assets. Then test the
real variant RGB-D detector, real isolated protocol/repeated-t0/reset checks,
and full development rollout. Do not start a new formal evaluation until the
actual detector regressions and real integration checks pass. After freezing
the validated source, use fresh random layouts for the final formal evaluation.
Report v1, failed v2 integration, and any v3 results separately.

The native tools here provide no Python execution, source compilation or
controller evaluation endpoint. The tests below were authored and reviewed,
but have NOT been executed in this session. No v3 success or score is claimed.

## Historical results retained
V1 compiled and ran in real IsolatedSolver with no simulator/network access.
Development layout: 20 actions, 5/13 (wood and left0,1,4,5).
Initial probe and repeated-t0/reset equality passed; max reply0.08487 seconds.
Standard eight fresh layouts: 3/104 (three right, zero left), reward0.05,
8/8 probes, zero aborts. Every layout stopped after two actions.
Public stderr diagnostic: planning stopped: missing left color orange.
Cause: unsupported baseline color multiplicity quota in assign_left.

V2 removed that quota and separated physical IDs from reusable recipe indices.
All seven mocked unit tests passed, but BOTH real isolated tests failed.
Even the original training layout stopped after wood. The real diagnostic:
stop: left identity detection: expected six distinct pieces, saw8.
Original baseline blobs yielded seven components, including an unrelated thin
scene component at uv(195.3,327.8), xyz(0.1576,1.9724,0.7900), n58.
A different public development observation yielded eight components, including
that same component and a violet/unsupported split near uv(310,290):
violet xyz(0.3344,1.3980,0.7598), n32;
unsupported xyz(0.3514,1.3931,0.7531), n24.
These are image-derived component statistics, not ground-truth object labels.
No v2 formal success or generalization score is asserted.

## Public inspection in this turn
Fresh native observation first:294a8198b69f, time0, both arms at initial state.
Historical crop of97a09f91ce70, left_overhead box[178,307,216,350], scale4,
shows a thin dark scene component separate from the six annotated pieces.
Historical measure:
(195,328) -> (0.1576,1.9724,0.7900)
(193,320) -> (0.1962,1.9845,0.7820)
(201,336) -> (0.1176,1.9424,0.7900)
adjacent table (188,328) -> (0.1450,2.0261,0.7200)
adjacent table (210,328) -> (0.1450,1.9130,0.7200)
The extra component is about0.78m radially from the calibrated left base,
outside the six observed pickup surfaces, roughly0.39..0.52m radially.
A second crop[300,272,324,304] shows the original violet piece with distinct
visible facets/shading. The reported variant's nearby violet/unknown fragments
are treated as a grouping issue, not two asserted physical objects.
Historical labels are never used for current motion planning.
A recoverable ordinary_controller_v3_checkpoint was saved before source changes.

Original left recipe seed pixels, matched to original baseline only:
0 orange block (408,311); 1 blue round (397,268);
2 yellow elongated (366,281); 3 orange elongated (337,263);
4 violet block (312,289); 5 yellow round (274,289).
Original measured visible surface XYZ, respectively:
(0.2393,0.9036,0.7678), (0.4564,0.9595,0.7703),
(0.3913,1.1161,0.7751), (0.4817,1.2619,0.7723),
(0.3500,1.3879,0.7648), (0.3500,1.5798,0.7648).
Wood seed right_overhead(185,330): (0.3581,-0.6130,0.7560).
Receiver pixel seeds: left orange(158,348), blue(493,171),
yellow(508,406), violet(260,169); right wood(170,178).
These are surface measurements, not privileged centers, geometry or contacts.

## Focused algorithm change
1. Unproject the six original seed pixels with their actual axial depth and
   public camera calibration. Derive a broad pickup envelope around the left
   robot base: observed radial min/max widened by0.12m and azimuth min/max
   widened by0.20rad. Keep the existing table-height and broad workspace band.
   This filters the inspected extra scene component geometrically. It does not
   choose the nearest six blobs, impose a color quota or pad missing objects.
2. Form saturated, valid-depth image support across ALL hues inside this region.
   Group the support before assigning any color label. A3x3 dilation connects
   neighboring facets; only original valid pixels are used in all measurements.
3. Merge disconnected small facets only with local evidence: centroid XY
   distance<=30mm, centroid Z difference<=35mm, nearest observed XYZ<=12mm,
   and merged XY extent<=85mm. No merge is driven by a desired object count.
4. Assign each grouped object's color by evidence aggregated over its measured
   pixels. The leading known hue must account for>=35% of all measured pixels
   and>=70% of known-hue votes. Other facets may remain unknown. Unsupported
   groups remain unsupported physical candidates; they are not duplicated into
   separate known/unknown pieces.
5. Compute XYZ median and metric PCA from the grouped observed surfaces.
   Require six distinct candidates before assigning full-snapshot identities
   by actual calibrated azimuth. Missing/ambiguous detection still causes an
   explicit identity diagnostic; no IDs are invented.
6. Preserve that full identity snapshot before any left movement. Thereafter
   associate the selected physical ID locally, retaining the v2 scheduler and
   explicit per-piece planning failures/skips.

Right wood perception is unchanged. No case row, trajectory, timing, jaw
schedule, release parameter, solver objective or motion envelope was retuned.
Baseline and current piece statistics are both computed by the same revised
grouping method; baseline annotations continue to refer to the original data.

## Tests included
self_test.py retains the seven mocked v2 unit regressions: arbitrary color
multiplicities, reusable recipe indices distinct from physical IDs, missing
detections, skips/continuations, independent time-zero requests, action budget,
and deferred planning deadlines.

Three additional tests invoke the real detector on original PNG/depth/calibration:
* Original baseline yields exactly six distinct annotated pieces with the
  expected azimuth IDs and excludes the image-inspected scene component.
* Half of the original violet object's RGB pixels are changed to an unsupported
  hue while retaining the real depth and silhouette; the detector must return
  one violet object and the same six IDs. This is a controlled image test,
  not a new physical observation or rollout.
* Removing the violet object's color support must yield five candidates and
  an explicit identity error, rather than six padded/invented identities.
These tests do not mock blobs(), decode_camera(), projection, grouping or color
classification. They do not prove real-world or simulated physical success.

## Retained policy and limitations
Wood uses two slots. Each supported left target uses its selected learned
three-action sequence, up to20 actions total. Same-color recipes are reusable
across multiple physical pieces and never define physical identity. Complete
plans are validated before their first motion. Failures for unstarted targets
are logged and skipped individually; active continuations are not silently
reassigned. Sequence advancement uses obs.time, never request count. Repeated
t=0 probes independently recompute wood pickup and do not commit left IDs.

Grasp adaptation remains v1/v2 public FK/IK: observed pickup translation and PCA
yaw, transfer blending, and observed receiver translation of throw poses.
Actual arm joints/jaw_reference replace each action's first row.
Pose IK does not prove servo tracking, collisions, grasp, free flight or landing.

The controller attempts wood plus up to six left pieces; rings/disks are not
attempted. Maximum possible completion under this scope is7/13. Actual v3
completion remains unknown. All retained thirteen cases are development assets.

The pickup envelope and grouping thresholds are public-observation heuristics.
Objects outside the observed envelope, touching pieces, segmentation failures,
unknown colors, shape mismatch or occlusion may still fail. Local grouping can
merge distinct objects if they are sufficiently close; six-candidate validation
does not itself prove identity correctness. Preserve stderr and actual RGB-D
in host tests. No private state, reference source, contacts, random seed,
physical parameter tables or simulator code are accessed.
Original motion limits remain: pickup shift20cm, receiver shift18cm, yaw0.65rad;
IK position12mm/orientation0.15rad. Initial left order assumes passive settling
during wood actions does not swap untouched pieces. Inter-piece collision
clearance and broad physical transfer remain unverified.
