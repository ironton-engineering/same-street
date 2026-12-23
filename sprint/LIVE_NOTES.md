# Notes for Live (written 04:06, brought up to date 10:10, December 23)

You are "Live". You own `live/`, `neural/film.py`, `world/` except `world/context_router.py`. Rules: `SPRINT.md`. Rows: 8, 12, 13, 16, 17, 20 in `sprint/BOARD.md`.
Python: `neural/.venv/bin/python`. Processor only: `CUDA_VISIBLE_DEVICES=` and `PYTHONPATH=$PWD`. The card is shared through `.gpu.lock` (taken by the scripts themselves).

## Commands
- Live walk into rooms: `live/play.py street=<folder> scout=rooms save=none people=5 filmed=1 wind=1 record=1` (scout=1: streets and rooms, saves). Result: `live/out/runs/<time>_walk/` with `sheet.jpg`, `run.json`, `video.mp4`.
- Same walk without the card, 1 minute: `live/check_block.py <folder> rooms|streets`. Says what cannot be reached, draws `<folder>/plan.jpg`. Do this first.
- 16 m out and back: `live/play.py street=bench/out/exp36b/mem_8m test=block people=5 cars=1 record=1`. Past the painted street: `test=off grow=1`.
- Cars for a street: `python -m live.car_shop <folder> 2` (40 s, writes `<folder>/cars/`). Without that folder the old hand-made car is drawn: always run it.
- `live/next_to_real.py <run> [second]`: 10 s next to a real clip. `live/check_lens.py <run made with filmed=0>`: numbers against real clips.
- Tests to run after touching `neural/film.py` or `world/`: `tests/test_doorway.py`, `tests/test_two_doors.py`, `tests/test_scout.py`, as scripts, processor only.
- Tester's own: `tests/walk_game.py plan=gate1|quick|route street=<folder>`.

- **One command after the painter:** `[copy=<folder>] live/walk_when_painted.sh <folder> <pid of the painter> rooms|1|gate2 [options]`. Waits for the painter, measures the doors again, checks the route on the processor, paints cars, walks. Always run `python -m live.refit_doors <folder>` before walking a new folder.

## Works, seen live
- 23 m to the shop, in, bathroom, out, back on `gate1b` (now `gate1d` with its doors measured again), nothing missed: `20261223_041431` (wrong door), `20261223_043044` (right door).
- 16 m out and back on three places, people, clouds, one light level per chunk: runs `20261223_004244`, `_014515`.
- Shop door opens, player walks in, round, out, shuts it; people outside are seen through the open door: `20261223_012113`.
- First place painted during play (`live/beyond.py`): 96.6% same, 21.8 s beside the game, `20261223_005521`. The second one ran out of memory.

## Written, not seen live yet (commit 4436a3e)
- Painted cars start from noise level .42, people from .83 (`over` returns the level per pixel; `by_patch` in `neural/film.py`). Before, the car changed shape and colour in every chunk (pictures 10 to 13 of `_014515`), and flesh-coloured blobs came up next to it.
- People keep 2.5 m from the player; no skin-coloured clothes (one looked naked close up).
- `Painted._by_spot`: places match in light and colour where they meet. Step at the changeover 9 to 1 of 255 on painted pictures (`scratchpad/meet.jpg` of that session).
- `live/sun.py`: sun direction from the painted shadows, cached in `<folder>/sun.json`, used only if "sure".
- Doors wider than 1.25 m have two leaves, they open 92 degrees.
- `live/beyond.py`: paints only where the player walks, 10 m ahead, fewer pictures kept on the card (84 and 36). Needs a rerun with `test=off grow=1`.
- **The walk that shows the first three was started at 04:01.** Log: `/tmp/claude-1000/-home-ironton-coding-same-street/b392061d-e42f-4bb0-88bf-3f491381ff9b/scratchpad/walk3.log` (cars painted again first, then `test=block`). Look at its newest run folder and compare with `_014515`.

## Since 04:10
- `live/reach.py`: in rooms 2 m round the painted spot plus the way to each door. Part of the room's walls, so scout and Tester's pilot plan with it. `room=0` switches it off.
- `live/refit_doors.py`: `find_door` in `neural/block.py` fits its plane through points picked at random and fails on glass 4 times out of 6, so `gate1b` had its shop door on the display window. Measured again 24 times with a vote, and the rooms moved onto it. `doors.json` gets `inner`, the same door as seen from inside.
- `Recall._behind`: parts of a room its pictures leave open from here (40 to 60% of the view near the door) are taken from the room's own panorama. Before, they were a grey smear the model turned into walls and black holes.
- Leaves have two faces; a door narrower than 0.75 of its height has one leaf.

## Since 05:20
- **Walls only from painted places.** Gate 2 at 05:09 failed: live pictures had grown 2,247 solid cells in the shop and the player was shut in. `EmergentWorld._may_grow`: nothing solid is added where painted places cover, nor where the body has been. Test: `tests/test_live_walls.py [run folder]`; with the walls of the failed run the pilot does not get out, with the new rule it does.
- Gate 2 on `block2_live` (05:32): out of the shop, round the block, views the same, doors as left. Broken corners came from buildings stored as sky (World, fixed in `block4`).
- **The reload part of that run crashed:** since 01:12 `memory.py` passes a place number that `Film.add` did not take, so no saved world could be loaded. Fixed 06:16. `tests/test_saved_film.py <save folder>` loads that real save on the processor (6 min): 784 painted and 975 walked pictures, doors as left, player walks. Not yet seen in a live run.
- Sky: `live/heaven.py` puts clouds of the same sky where the shared dome is a smear, once per new world. Clouds move through an open door too. Pictures only, not walked yet.
- `live/ready.sh` (copy, doors, check; processor) and `live/walk_ready.sh <block> <second district>` (Gate 2, then street to bathroom and out). Another district needs `spec.txt` in its folder; `spec=calder_bend live/ready.sh` writes it.
- Never walk World's folders themselves, always the `_live` copies with their doors measured again.

- Gate 2 on `block4_live` (06:29): street 1, shop, bathroom and out worked; ended by hand at 06:37 because a house closes the lane at (24, -8). `calder4_live` walked live, all of it, nothing missed: `live/out/runs/20261223_063700_walk/sheet.jpg`. In its rooms the picture turns blotchy and too contrasty, the bathroom is tiles close up.
- `live/take_doors.py`: a block painted again apart from its shop takes over the measured doors and moved rooms (17 s, or 1 to 3 min if they must be measured again).
- `/tmp` has a quota and was full once (06:39, my test copy). Copies of streets belong under `live/out/`.

- **Frame rate, what is known without the card:** one pass of the video model takes about 125 ms per chunk of 8 frames, a new place needs two, encoder and decoder about 40 ms more (`COORDINATION.md` lines 148 and 149). That is about 290 of the 534 ms measured in Calder Bend; the rest is painted pictures (three full ones per chunk, up to 30 layers each), depth of the finished frame (62 ms) and checks. 333 ms is the limit for 24 frames/s. `prof=1` prints the exact table (`live/prof.py`).
## Since 07:40

- **Card queue 08:48, `block4_live`:** 16.3 frames/s with everything new, 13.6 as before; a new place takes 418 ms instead of 578 for 8 frames, 64% of the new chunks need one pass. Nothing missed, same picture, the open glass door is seen through and no street is made up in front of it. So `faint=1` and `cut=film,look,pass` are the defaults (`faint=0`, `cut=` switch them off).
- **Start on return** (P1, P4, P5): walked pictures had each drifted a little. Within 1 m of a painted place the painted pictures now win over them on every visit, where they are sharper than 0.6 (`Recall.home`, `at_home`, `guide(again=True)`; `home=0` switches it off). Measured live on `block4_live`, first visit against return: at 45 degrees 8.3 px and 28% gone before, 1.3 px and 5% now; all seven headings measured pass. Picture: `live/out/jobs/ret_cmp.jpg`.
- **Reload crash of test run 1:** the thread that crashed was building the map for people and cars (`live/ground.py`) in plain Python, where nothing can crash by itself; the main thread was only leaving after it. **Cause not proven.** This machine (i9-14900KS) also has crash reports of `bash`, `timeout` (SIGSEGV) and `localsearch` (SIGILL) from December 16 to 20 in `/var/crash`, so faulty hardware is possible. The map is now made once at the start, before the game draws, and again only when the walls grew by 1% (a new painted place), so that thread hardly runs any more. The cars' lane is found 30 times faster (same result, checked at nine places). This also removes the slow-down every 6 m.
- **"Went through" walls in the shops (C1):** nobody did. Drawn over the painted room, all six ways end in free space 0.4 m and more in front of the painted wall (`live/out/jobs/wall.jpg`, `live/out/jobs/wall.py`). The check had read 1.0 m of free way from one picture where the painting has 1.9 m, and the player slid along things.
- **Painted people:** six, five sides each, 45 s on the card. The painter lets everybody walk to the left, so the right sides are mirrored. Of the 40 pictures of the first try only 5 were usable, because haze above the horizon counted as part of the person; now 28 of 39. Of a picture with closed legs nobody can measure which way it faces, so only the long step is painted. Rain clothes come from the street's `scene.txt`.
- `live/look_again.py <street> <run> <seconds>` shows the game's guide for any second of a walk without the card (`tests/cpu_card.py`).

- **Freeze check 09:59 to 10:09**, copy of `block6_live`, HEAD b30d737: start, shop, bathroom, out, save (14.2 frames/s, nothing missed: `live/out/runs/20261223_095759_walk/sheet.jpg`), then the save loaded, 8 m and one full turn in 44 s, longest pause 0.69 s, no crash. Too short to rule out the crash of run 1, which came after 6.7 minutes. In the loaded part, 9 m off the painted places, no chunk was painted well enough for one pass (10.9 frames/s). Loading took up to 2 min 50 s with other processor jobs beside it, saving 64 s.
- The commit message of fd3537f says 34 of 48 people pictures were usable; the log says 28 of 39.

## Since 10:20: the smear (first vote: 0 of 8 clips taken for real)
- `detail=1` (`live/detail.py`, off by default): what is smaller than a few pixels comes from the painting where frame and painting show the same. Never on people, cars, moving leaves, clouds, unpainted parts. Memory keeps the model's own frame.
- Seen on run 2's recorded frames on the processor only (`live/out/detail.jpg`): crisp letters, windows and tools up to 2 m from a painted place and in the shop, 38 to 58% of the picture covered. At 4 to 5 m only 11 to 24%, hardly visible: the painting is stretched there itself. The recorded frames don't say where people stood, so the people mask is tested on made-up pictures only (`tests/test_detail.py`).
- Clips before and after: `live/show_detail.py pick | paint | clips`, windows drawn by `eval/vote.py`'s own rule with seed 2.
- Card, 4 minutes, saves nothing: `systemd-run --user --collect --same-dir --unit=detailwalk bash -c 'sprint/detail_walk.sh > live/out/jobs/detail/walk.log 2>&1'` (on a copy). To look for: flicker of the detail, detail on people, frame rate (`detail from the painting` in the profile).
- `codec=full` (`live/codec.py`): the full Wan autoencoder in place of the small one. Written, never run, stopped at 10:37 by order. It reads the chunk's own 8 pictures and none ahead (`whole` in `neural/film.py`), unlike the small one. Time it for one chunk first: others report 10 frames/s for decoding alone on this card.

## Since 11:00: what tears the shapes, and `direct=1`
- The guide is far cleaner than the shown frame (`live/out/torn.jpg`, `live/torn.py`). The guide of a turn, only encoded and decoded by the small codec, without the video model, comes out in the same shreds (`live/out/codec_tears.jpg`: left guide, right decoded). So the small codec alone is enough to tear a turn. The bent foot of the cafe front is in the guide already.
- Flat upright planes for the fronts (`live/flat.py`): not better, dropped. Nearest place only and holes at jumps: no gain either.
- In turns the first three pictures of a chunk stand still while the camera turns (40, 80, 120 pixels behind in both turns looked at, `live/out/jobs/direct6/lag.py`), then the picture jumps. The small encoder never sees these three (`[3] * 3` in `Walker._step`). `codec=full` reads them, untested.
- `direct=1` (`live/direct.py`, off by default): the painting itself is shown where it has the same shapes as the model's frame, both blurred; the frame stays for people, cars, water, wide holes and where neighbouring places contradict each other. A frame that hangs behind in a turn is pushed to its pose first. `tests/test_direct.py`, sheet `live/out/direct.jpg`. Processor only so far, people's outlines only on made-up pictures.
- `direct=1` on the card, one walk of 94 s (11:43, exit 0, Xid 0, `live/out/jobs/detail/walk`, clip `live/out/direct_10s.mp4`): 8.9 frames/s with 5 people, longest pause 0.54 s, about 48 of 820 ms per 8 frames for `direct=1`. No switching in time with the chunks (0.0 to 0.4% of the picture per frame at every place in the chunk). In turns all eight pictures now move with the camera (29 px, camera 28); the model's own frames still have the fault. No walk without `direct=1` to compare with.
- Still wrong in that walk: people close by dissolve (frames 150, 210, 339 to 342; that is the model's frame), soft pale patches around some, blue and white holes at palm tops (450 to 500) and over the shop window (660), the sign reads HAGOWAGE close up (620 on), the picture blurs right at the glass (785 to 836). The shop was not entered: the pilot had just done its push against the shut door when the time limit ended the walk.
- `sprint/detail_walk.sh` plays `direct=1` now, `OPTIONS="detail=1"` before it for the other one.

## Next, in this order
1. Row 20, faults of test run 2.
2. If the painted people are good in test run 2: delete `_capsule` and `Walker.pose` from `live/actors.py` (E1). `alive=.42` to `.7` sets how far the model may change them (default .55).
3. Calder Bend, from the gatekeeper: the shop loses its shape on the way back out, the bathroom's opening stands in the middle of the shelves, long stretches without new frames.
4. Row 13: `live/play.py street=bench/out/exp36b/mem_8m test=off grow=1 people=0 record=1` painted three places while walking (96, 98 and 82% the same buildings, about 21 s each), but only 3.5 frames/s were shown and the sky is torn in the last one: `live/out/runs/20261223_085606_walk/sheet.jpg`.

## Known faults and what I think causes them
- Blue rectangle in the sky (14, 15) and torn building looking back (11): the panorama ends of the third place in `exp36b` do not meet. World's commit d1b8ad9 closes the ring; a new street should not have it. The rectangle is a piece of the shared sky dome (`neural/sky.py`) written by another place.
- Smeared side view (9): half a turn next to places 8 m apart; the side fronts are seen from too far. A step of 1.5 times the distance to the nearest wall helps (gatekeeper's measurement).
- Dark slab in the shop: the leaf is cut from the street picture of the door (`Recall._picture`). If the painter shows an open shop, the leaf is black. Fix the painting, not the leaf.
- With only one place 19 m away, the model invents tables and walls, which then block the way (missed door in `20261223_010005`). A place in front of the door cures it.
- If a door has no picture on the room side, nobody sees it when shut. Not solved: draw the leaf there too, in `Recall.painted`, `turned == 0`.

## Traps
- `true=broad` looks overdone, leave the default. Lens numbers follow 36 real clips; don't make shadows darker.
- Never copy drawn frames back as a start picture, only painted ones: slips pile up.
- New places cost 0.4 to 0.6 s per 0.33 s chunk, recalled ones 0.26 to 0.44 s. The scout's walk before play makes everything recalled.
- `hydrate_from_memory` takes 7 s for 12 places. The painter may stay loaded beside the game: 29.9 GB at the peak, 31.4 GB is all there is.
- Long foreground waits and many pictures burn the usage limit, which stops all agents at once.
