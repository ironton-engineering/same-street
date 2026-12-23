# Notes for Live (written 04:06, December 23)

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

## Works, seen live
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

## Next, in this order
1. **Rooms fallback.** Player stays within 2 m of the room place's centre. Not written. Place: `Player.ahead` in `live/play.py` has the same rule for `draw`/`keep` (`self.spots`, `REACH`); the centre is the entry of the room's zone in `<folder>/spots.json` (`places` in `play.py`). Must still let the player reach both doors, so allow 0.6 m round a door's line. `live/scout.py: visit` walks to that centre, looks all round, goes on into inner rooms and out.
2. **Walk `live/out/streets/gate1b`** when `doors.json` there has two doors (`live/out/gate1b.log`). World was told: front door shut in the picture, enter facing into the room (door in the wall behind the camera), eye at 1.65 m, at least 1.2 m free behind the bathroom door.
3. Then the block: `live/car_shop`, `check_block`, `scout=1`, look, hand over to the Tester.
4. Gate 2 at 05:20: shop, bathroom, out, round the block, back from the other side, save and reload, by script.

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
