# Board

**Proven so far: 0 of 17.** Closest next: M1, E1, P5, C1, P3. The Tester updates this line.

Overwrite your own rows. States: open, working, done, failed (say what you fall back to). Done needs a path to a real picture or number.

GPU: wait for `sprint/GPU_READY` before the first GPU job.

| # | Due | Owner | Task | Done when | State | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 00:30 | World | Commit current work, fix the failing test | `tests/test_audit_regressions.py` passes, pushed | done | `python -m unittest tests.test_audit_regressions`: 11 of 11 OK, commit 86be16f | |
| 2 | 00:30 | World | Run `sprint/first_probe.py` | Room and Calder Bend pictures judged by eye | working | `sprint/first_probe.py` rewritten to use `Spots.room` and `Spots.shut`. Not run: no GPU yet | On GO, second GPU job: `neural/.venv/bin/python sprint/first_probe.py`, about 8 min, then look at `bench/out/sprint_probe/*.jpg` |
| 3 | 00:30 | Live | Painter and renderer loaded together | Peak memory in GB | open | | After GO and `GPU_READY`: load painter and renderer in one process, print peak memory. Fallback: painter waits in RAM |
| 4 | 01:30 | World | One shared depth map per spot | Walls upright and palms whole, 8 m from the spot | working | `neural/around.py`, wired into `Spots.put`. Made-up street only: walls lean 18.8 degrees before, 0.3 after, palm in one piece (`python -m unittest tests.test_around`) | On GO, first GPU job: `neural/.venv/bin/python bench/exp36_shared_depth.py bench/out/exp35/pano_0.jpg 90 390 live/out/streets/day/scene.txt bench/out/exp21/start.png bench/out/exp36`, then look at `bench/out/exp36/warp_08.jpg` |
| 5 | 02:15 | World | 2 steps each way on the first street | Same buildings in every spot | open | "Same buildings" measure written, not run: `neural/same.py`, used by `Spots.along` to keep or repaint a spot | The same exp36 run chains 16 m in 8 m and 4 m steps and prints same and worst 30 degrees. Pick the step, set the pass mark by eye |
| 6 | 02:15 | World | Shop and bathroom spots behind the found door | Room pictures from 4 headings | open | Room painter written, not run: `Spots.room`, `Spots.shut` (`neural/spot.py`) | Write `neural/block.py`: find the shop door, fit a plane to it, stand the room behind it so its own front door lands on the found one, clip at the door plane, save `doors.json` |
| 7 | 01:30 | Live | Game loads a spot folder | Live run, 16 m out and back | open | No picture yet. Processor check: in `exp35/mem_0` the player walks 16 m along heading 30 and back without a hit | Held. In `live/play.py`: read `kf_*.npz` from the folder or its `mem/`; find `scene.txt` and `way.txt` there or in the parent (`scene=`, `spec=` options); route `test=block` turns to the heading and walks 35 chunks out, back, out. In `neural/film.py`: keep only the 3 nearest spots on the GPU (28 pictures of about 25 MB each) |
| 8 | 02:30 | Live | Shop entry shows the room, open door looks open | Live run through both doors | open | No picture yet. In `world/`: each room has its own walls, `doorways()` gives the door leaf, its opening side and the zones behind, walls are fitted to doors. `tests/test_day_return.py` passes (return error 0.13 m, was 0.04: the player is eased sideways through the door) | Held. In `neural/film.py`: indoors draw only `own_zone_ids()`; show the other side only through the door opening; draw the leaf from the closest stored picture of the shut door, turned 80 degrees. Then find why `discover_doors` finds nothing in `exp35/mem_0`: the shop there is about 24 m away, past the 14 m limit |
| 9 | 01:30 | Tester | One command walks the real route and reports per requirement | Report from a real run | working | Written, **never run in the real game yet**. `tests/walk_game.py`, `tests/pilot.py`. Judge right on 8 of 8 made-up runs (`tests/test_walk_judge.py`). M1: the game process gets "network unreachable" for every internet socket, checked with curl and Python; that it still draws on the GPU like that is untested | After the restart, on GO with GPU_READY: `neural/.venv/bin/python tests/walk_game.py plan=quick` |
| 10 | 01:30 | Tester | Damage detector, or drop it | Value on `plan_10.jpg` against `exp32/2_tidy.jpg` | working | Code in `eval/broken.py`. **Not trained: no numbers yet** | On GO with GPU_READY: `neural/.venv/bin/python -m eval.broken train`, then `-m eval.broken bench/out/exp17/day_b/plan_10.jpg bench/out/exp32/2_tidy.jpg` |
| 11 | 04:30 | World | 4 streets, 4 corners, café, laundry | Block closes, loadable folder | open | Plan only | `neural/block.py`: a fresh spot per street from its own reference picture (the shop photo shows a corner, so it goes on a corner of the block), 2 steps outward, corners last. Things standing in a street known to be open are hidden before painting |
| 12 | 04:30 | Live | Engine walks and checks the block before play | Share of frames redrawn, and pictures | open | | |
| 13 | 04:30 | Live | Unplanned places painted during play | Live run off the route | open | | |
| 14 | 04:45 | Tester | 20 objects, other-direction return, 5 minutes away, reload | Crops before and after | open | | |
| 15 | 06:15 | World | Calder Bend with no code written for it | Street, shop, bathroom | open | | |
| 16 | 06:15 | Live | People and cars on found paths, moving clouds and palms | Live video | open | | |
| 17 | 06:15 | Live | Picture looks filmed (section 2, R1 list) | Next to a real clip | open | | |
| 18 | 06:15 | Tester | Voting page with random 10 s clips, offline runner, 10 minute rehearsal | Page opens, rehearsal report | working | Page and tally written: `eval/vote.py`, `tests/test_vote.py` passes. Page **not opened in a browser yet**. 3 of 18 real 10 s clips fetched | After the restart: `python3 eval/fetch_reference.py vote` in the background (carries on where it stopped, about 10 min, no GPU), then `python -m eval.vote make <run>` |
| 19 | 08:45 | Tester | Test run 1 | Pass or fail for all 17 | open | | |
| 20 | 10:00 | World, Live | Fix failures, worst first | `rc2` tagged | open | | |
| 21 | 11:20 | Tester | Test run 2 | Pass or fail for all 17 | open | | |
| 22 | 11:50 | Gatekeeper | Final report to the owner | Evidence for each requirement | open | | |
