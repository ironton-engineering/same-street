# Board

Overwrite your own rows. States: open, working, done, failed (say what you fall back to). Done needs a path to a real picture or number.

GPU: wait for `sprint/GPU_READY` before the first GPU job.

| # | Due | Owner | Task | Done when | State | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 00:30 | World | Commit current work, fix the failing test | `tests/test_audit_regressions.py` passes, pushed | open | | |
| 2 | 00:30 | World | Run `sprint/first_probe.py` | Room and Calder Bend pictures judged by eye | open | | |
| 3 | 00:30 | Live | Painter and renderer loaded together | Peak memory in GB | open | | |
| 4 | 01:30 | World | One shared depth map per spot | Walls upright and palms whole, 8 m from the spot | open | | |
| 5 | 02:15 | World | 2 steps each way on the first street | Same buildings in every spot | open | | |
| 6 | 02:15 | World | Shop and bathroom spots behind the found door | Room pictures from 4 headings | open | | |
| 7 | 01:30 | Live | Game loads a spot folder | Live run, 16 m out and back | open | | |
| 8 | 02:30 | Live | Shop entry shows the room, open door looks open | Live run through both doors | open | | |
| 9 | 01:30 | Tester | One command walks the real route and reports per requirement | Report from a real run | open | | |
| 10 | 01:30 | Tester | Damage detector, or drop it | Value on `plan_10.jpg` against `exp32/2_tidy.jpg` | open | | |
| 11 | 04:30 | World | 4 streets, 4 corners, café, laundry | Block closes, loadable folder | open | | |
| 12 | 04:30 | Live | Engine walks and checks the block before play | Share of frames redrawn, and pictures | open | | |
| 13 | 04:30 | Live | Unplanned places painted during play | Live run off the route | open | | |
| 14 | 04:45 | Tester | 20 objects, other-direction return, 5 minutes away, reload | Crops before and after | open | | |
| 15 | 06:15 | World | Calder Bend with no code written for it | Street, shop, bathroom | open | | |
| 16 | 06:15 | Live | People and cars on found paths, moving clouds and palms | Live video | open | | |
| 17 | 06:15 | Live | Picture looks filmed (section 2, R1 list) | Next to a real clip | open | | |
| 18 | 06:15 | Tester | Voting page with random 10 s clips, offline runner, 10 minute rehearsal | Page opens, rehearsal report | open | | |
| 19 | 08:45 | Tester | Test run 1 | Pass or fail for all 17 | open | | |
| 20 | 10:00 | World, Live | Fix failures, worst first | `rc2` tagged | open | | |
| 21 | 11:20 | Tester | Test run 2 | Pass or fail for all 17 | open | | |
| 22 | 11:50 | Gatekeeper | Final report to the owner | Evidence for each requirement | open | | |
