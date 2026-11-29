# AI writes the parts, developers own the O-rings (29 Nov 2026)

A 43-second motion graphic for Mojeed's post on how the developer's job changes in 2027, built with the new
`shuttle_cutaway` template. The post text is Mojeed's own and is used unchanged (`post.txt`, 1,610 characters).

The Challenger stack is drawn as a see-through cutaway. Each part is a step of shipping code with AI agents:

| Shuttle part | Stands for |
|---|---|
| External tank (the fuel) | AI-written code, +44% lines of code |
| Booster segments 1 to 4 | The spec, the tests, the evals, the merge rule |
| Aft field joint, O-rings | Verification: review → merge now 56% longer |
| Orbiter (the payload) | Completed work, only +13.7% |

The video, scene by scene: blueprint draw-in → X-ray scan and labels → a lens on the O-ring joint (primary O-ring =
human review, secondary = tests and evals, hot gas = unverified changes, pressure = 44% more code) with Kremer's
O-ring idea → launch, smoke at the joint (T+0.678 s), flame (T+58 s), breakup (T+73 s) → the three November 19
numbers → the stack rebuilds with every seal green → the old and new scorecards.

Render it again from the engine folder:

    python -m lpe render posts/2026-11-29-o-ring-developers/spec.json

It writes `graphic.png` (the cutaway with the leaking O-ring, 2160×2700) and `graphic.mp4` (1080×1350, 30 fps).
Rendering takes about 8 minutes (1,290 frames).

Facts to confirm before posting are in `spec.json` under `fact_checks`: the $1.8T debut, the Harvard study numbers,
the source of the 56% figure, the GitHub quote and the Challenger timings.
