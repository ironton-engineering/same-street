# Same Street: 12-hour sprint

**Target: all 17 requirements by 12:00 noon EST, December 23, 2026. There is no extra time after noon. The sprint started at 23:35 on December 22, on the owner's word, 25 minutes before the plan.** The work done before that is a head start. `GOAL.md` sets the target (17 requirements and the walk test). This file sets who does what, when, and what happens when something fails. If it disagrees with an older instruction in a thread or in `COORDINATION.md`, this file wins. `GOAL.md` wins over both.

## 1. What we already have (checked December 22, 23:15)

The foundations work on this PC today:

| Works now | Evidence |
| --- | --- |
| The game draws every frame live at 17-20 frames/s, about 0.5 s after the input | `live/out/runs/20261222_222638_walk/run.json` |
| The same 30 m walked twice looks the same, also after a reload | `bench/out/exp28c/sheet.jpg` |
| One place painted all the way round in under 90 s, clean, with the street running both ways | `bench/out/exp35/pano_0.jpg` |
| The next place 8 m on, mostly clean, in 15-24 s | `bench/out/exp35/8m_1_at08.jpg` |
| Bad frames are noticed, refused and redrawn | `neural/film.py` |
| Walls stop the player on a saved street, and door states are saved | `tests/test_real_moge_collision.py` |

| Still to build | What we know |
| --- | --- |
| The same shopfronts in every spot | They change at 8 m and warp by 16 m. The cause is found (28 separate depths per spot) and the fix is started. |
| Shop entry | Shows blank walls, then street inside the room. The room needs its own spot. |
| Open door, bathroom, café, laundry, corner, full block, second district | Not drawn yet. All of them use the same spot method. |
| People on paths the engine finds | Today the paths are typed in for one street (`live/actors.py`, `avenue()`), which E1 and E2 don't allow. Some people float. |
| 5, 30 and 60 minute runs, calibrated score | Not run yet |

The count starts at **0 of 17 proven** and goes up from the first tests, not only at the end (section 2, "Built-in optimism").

**One fix opens most of the rest:** a second spot must show the same buildings as the first. Rooms, corners, the way back and the second district all build on it, so it comes first.

## 2. How we build it

The design stays as it is. No new architecture, no new models, no training except the small damage detector already started.

1. **Spots.** The engine paints one whole 360° picture per place, finds its depth, and stores it. The video model still draws every pixel the player sees.
2. **One depth map per spot.** Today each of 28 views has its own depth, so walls lean and palms split. Solve one shared depth: walls upright, ground flat. The previous agent had found this cause and was starting the fix.
3. **Never chain far.** Damage grows with every step away from a fresh spot. Paint one fresh spot in the middle of each street and grow at most 2 steps each way. A corner hides the next street, so a fresh spot there contradicts nothing. The corner spot is painted last, from both sides.
4. **Rooms are single spots** placed behind the door that was found. Rooms are small, and a spot holds up for about 4 m.
5. **Doors.** The door leaf is cut from the engine's own picture and turned on its hinge, with the room's spot behind it. The video model draws over it.
6. **People and cars** follow paths the engine finds on the walkable ground, never typed-in ones.

### Measured, not judged by eye (the owner, 23:41)

Simulated streets in Blender (`sim/`) are the yardstick. There, the true distance of every point and the true picture from every step are known. The engine gets only the first picture, and its next steps are compared with the truth.

- `neural/.venv/bin/python sim/measure.py sim/out/<name> [nopaint] [all]` prints every number with its pass mark: lean and bend of trunks, lean of walls, height of the ground, how far signs, walls and trunks moved, how many are still the same, how sharp the road is.
- One plain avenue (`city`) and three scenes modelled on real walking videos: `deira`, `bristol`, `shanghai`.
- A change to spots or depth is kept only if these numbers get better and none falls below its mark. No tuning to a single scene.
- The scenes only measure. The game never loads them, so E1 and the "no pre-built 3D" rule in `GOAL.md` stay intact.
- The real street still gets a look in `sprint/views.py`, because a simulation can miss a fault.

### Built-in optimism

1. **Plan for 17.** Every requirement has a way to win it (section 5). Work starts on the full version, never on the fallback.
2. **Count up.** The Tester proves each requirement as soon as its part works, starting with the ones closest to passing: M1, E1, P5, C1, P3. The count is at the top of the board. Both test runs confirm it again.
3. **Early time is reinvested.** Finished before the due time? Start your next row at once. Don't wait for the gate.
4. **A fallback is a shorter road to the same 17.** A smaller block is still a block. Whatever was set aside comes back as soon as time has been saved, at the latest in the 08:45 fix window.
5. **Ask what would make it work.** Before you write "failed", write the smallest change that could pass and try that. It is your second try.
6. **Report what works now, then what comes next.** No odds and no forecasts, from anyone.

Optimism sets how high we aim. It never changes a result: a pass still needs evidence.

### The two hardest requirements, from first principles

**C3, nothing melts or pops.** Flaws appear when the model invents a view with nothing behind it. A view it has already drawn comes back almost the same, and that already works. So **the player should never be the first to see a place.**
1. Every place in the block has a clean spot behind it before play, so nothing starts from pure noise.
2. The engine then walks its own block, both ways and through each room. It checks each frame, redraws bad ones and remembers good ones. At 1.4 m/s this is about 5 minutes of street plus the rooms.
3. On return, try starting closer to the stored picture: 0.2 instead of 0.4. The renderer's own error fell from 0.155 to 0.114 on one clip (`audit/redraw_floor.py`).

The model still draws every frame live. The final report must describe this step openly.

**R1, looks filmed.** People spot a fake by a few things, so remove each one:
1. Nonsense lettering: ask for fewer signs in the scene text, and keep the readable one from the reference picture.
2. Broken people: fewer of them, on the ground, not close to the camera.
3. A camera that is too perfect: a walker's sway, natural exposure, slight lens softness and grain.
4. Colours that are too strong: match the real clips.
5. Different files: same length, size and compression for real and game clips.

Clips for the vote are picked at random by script. Nobody chooses the good ones.

The block is 48 × 40 m, so about 176 m round and 22 spots at 8 m. At measured speeds (87 s for a fresh spot, 15-24 s for a next one), plus an assumed 90 s for each of 4 rooms, one district takes **about 19 minutes** of GPU time.

## 3. Who does it

One GPU can run one job, so more agents mostly means a longer queue. On December 22, Helper spent about 47 minutes waiting for the lock. While the card was logged, a job had it reserved 86% of the time but it was working only 53% of the time. The Claude threads sent 55 messages. A few mattered (the stutter, the way back). Much of the rest was repeated: three threads ran full audits and four handled the same stutter.

**Three working threads and one gatekeeper. Everyone else stops.**

| Role | Thread | Owns | Why this one |
| --- | --- | --- | --- |
| **World** | Project Capability and Gap Audit (`e6eed5bb`) | `neural/` except `film.py`, `specs/`, `world/context_router.py` | Wrote the spot painter and was halfway through the depth fix |
| **Live** | Build a Live Miami Street (`f5cb9ecc`) | `live/`, `neural/film.py`, the rest of `world/` | Wrote the renderer, the game window and the people |
| **Tester** | Neural Game Engine Quality Metrics (`c8f56754`) | `eval/`, `tests/`, `sprint/` | Most careful with evidence. Found the stutter. |
| **Gatekeeper** | Plan 12-Hour Project Sprint (`e8a64c31`) | This file, gate decisions | Built none of it. Looks at the pictures, picks the fallback, wakes stalled threads. |

**Stopped:** Claude (`bac8ef87`), Audit Agent Work (`fc034c20`), Neon and Research (not Claude agents), Agent History. Their code stays.

### Working rules

1. **Work, don't discuss.** Message another agent only if you are blocked by their file, or you changed a function they call. One message, no thanks, no reply needed. Never ask someone to confirm.
2. **One status board.** `sprint/BOARD.md` has one row per task: owner, state, evidence path, next step. Overwrite your rows. Do not append to `COORDINATION.md`.
3. **Done means a picture or a number from the real game**, with its path and command. Synthetic pictures, stand-in models and jumps in position do not count.
4. **Look at your own pictures** before you call anything done.
5. **Two tries, then the fallback.** No third variant of the same idea.
6. **GPU:** nothing runs while `sprint/HOLD` exists. Wait for `sprint/GPU_READY` before the first job. Take the lock with `live.gpu.gpu_lock()`. Load weights before taking it. No development job over 10 minutes. Never hold it while thinking. If more than 2 GB is used by a process that isn't ours, wait and note it on the board. Never stop it.
7. **Commit by path** each time something works, and push `coral-mile-layout`. No stash, reset, clean or branch switching.
8. **Don't end your turn with a question.** the owner may be asleep. Pick the sensible option, write it on the board, carry on.
9. **An Xid error in `journalctl -k -b` stops all GPU work.** Tell the gatekeeper.
10. **Not in this sprint:** more frames per second, lower delay, new papers, new models, refactoring, deleting old code, another audit.

## 4. Schedule

### New times, set at 04:05 (they replace the table below where they differ)

All agents reached Claude's 5-hour usage limit at 01:49 and came back at 04:00. Gate 1 was decided at 04:05: **fail** (shop reached and entered, bathroom not entered, shop front broken up close, street walls bend on the way back; the 16 m street walk itself holds). The section 4 fallback applies from now on.

| Time | What | Who |
| --- | --- | --- |
| 04:05-05:20 | Block of about 32 x 24 m: 4 streets, 4 corners, every place one step from a fresh spot. Shop and bathroom, player within 2 m of the room's centre | World paints, Live walks it |
| after that, same queue | Calder Bend (street, shop, bathroom), then café, then laundry | World |
| **05:20 Gate 2** | One route by script, without help: shop, bathroom, out, round the block, back from the other side, save and reload | gatekeeper |
| **06:30 Gate 3** | Unchanged. Picture freeze, tag `rc1` | gatekeeper |
| 06:30-08:45 | Test run 1 runs as one script that needs no agent | Tester starts it |
| 08:45 onwards | Unchanged | |

**Usage.** The limit lasted 2 h 49 min at the pace of the first half. At that pace it runs out again around 06:45, and the next reset is 09:00. So:

- Long jobs run apart from the agent, so they survive if it stops: `systemd-run --user --collect --same-dir --unit=<name> <command>`, output to a log file.
- Wait once for a job to end. No polling, no reading of other threads.
- One picture per job, at most 1600 px wide.
- Everything is committed and pushed by 06:15.
- Commit after each working step, so nothing is lost at a stop.

| Time | World | Live | Tester | GPU minutes (World / Live / Tester) |
| --- | --- | --- | --- | --- |
| **00:00-00:30** Set up | Commit current work. Fix the one failing test (`test_audit_regressions`: `Memory.save` needs a `spot` field). Run `sprint/first_probe.py`: can one spot make a room, and Calder Bend? | Measure painter and renderer together in memory | Create the board. Check 450 W, free GPU, free disk. | 10 / 10 / 0 |
| **00:30-02:45** One street, one shop | Shared depth. Chain of 2 steps each way. Shop and bathroom spots. | Load spots in the game. Indoors, use only the room's own pictures. Draw the open door. | Scripted walk route with checks. Finish the damage detector, 60 minutes at most. | 55 / 40 / 15 |
| **02:45 Gate 1** | | | | |
| **02:45-05:00** Whole block | 4 streets, 4 corners, café, laundry | Paint unplanned places while playing. Doors keep their state. No gaps when spots change. | 20 objects picked from the first visit. Return, reload and 5-minute checks. | 60 / 35 / 15 |
| **05:00 Gate 2** | | | | |
| **05:00-06:30** Alive, second district | Calder Bend from its own text and pictures. No code written for it. | People and cars on found paths. Moving weather. | Voting page for the ten people. Offline runner. Rehearse the long run for 10 minutes. | 35 / 25 / 15 |
| **06:30 Gate 3** | **The picture is frozen.** Tag `rc1`. | | | |
| **06:30-08:45** Test run 1 | Fixes on the processor only | Fixes on the processor only | Has the GPU | 135 for the Tester |
| **08:45-10:00** Fix and people | Fix failures, worst first | Fix failures, worst first | Tester and reviewer play 09:15-09:45 | 45 fixes, 30 people |
| **10:00 Freeze** | Tag `rc2`. Nothing changes after this. | | | |
| **10:00-11:20** Test run 2 | Hands off | Hands off | Has the GPU | 80 for the Tester |
| **11:20-12:00** Spare | | | Final report | 40 spare |

**If the start is later than midnight,** noon doesn't move and neither do the picture freeze at 06:30, both test runs or the final report. A start up to 00:30 fits in the unbooked time, because much of the set-up is already done. After that, gates 1 and 2 move closer together, and the gatekeeper writes the new times on the board at the start.

Building stops at 06:30. Testing, fixes, people and spare time take **5½ of the 12 hours**. While building, about a fifth of the GPU time is left unbooked for queueing and failed jobs. If a fix changes how the world is made, making it again takes 30 minutes from the spare time.

### Gates

The gatekeeper opens the pictures and decides. If a gate fails, the fallback starts at once.

| Gate | Pass | If it fails |
| --- | --- | --- |
| **1, 02:45** | Live: walk 16 m out and back, enter the shop, enter the bathroom, come out. The same buildings throughout. No street inside a room. The open door looks open. | **Streets:** shrink the block to about 32 × 24 m, so every place is one step from a fresh spot. **Rooms:** the player stays within 2 m of the spot's centre, limited by furniture found in the picture. |
| **2, 05:00** | All 6 steps of the walk test run once by script, without help, on real pictures. | Drop to one route: shop, bathroom, block, return. Café and laundry move after Gate 3. Second district still starts at 05:00. |
| **3, 06:30** | The route still passes with people and cars. Calder Bend has a street, a shop and a bathroom. | Remove whatever broke the route. Order of cuts: weather, cars, laundry, café. |
| **4, 08:45** | Every requirement has a pass or fail with evidence. | Fix in GOAL order: persistence, solid world, realism. |

**Never cut:** shop and bathroom, the return from the other direction, save and reload, test run 2.

## 5. How each requirement gets proven

One long run covers most of them, so the clock is spent once.

- **A. New world (about 30 min).** Generate Coral Mile from its text and pictures, then the engine walks and checks it.
- **B. Long run (65 min).** It runs in a process with no network access. Walk test steps 1-5. Leave for 5 minutes, return. Leave for 30 minutes, return. Keep walking to minute 60. Everything is recorded.
- **C. Reload (10 min).** Quit, start a new process, compare.
- **D. Second district (about 25 min).** Check layout, objects, doors and walls in Calder Bend. It uses the world made before 06:30 if the painting code hasn't changed since.
- **E. People (30 min at the PC, plus an online vote).**

| ID | Proven by | Today | How we win it |
| --- | --- | --- | --- |
| E1 generated, not assembled | Code check: no hand-placed object or path | Fails (typed-in paths) | Paths come from the walkable ground the engine found |
| E2 second district | D | Untested | Same code, other text. The first probe tells us early. |
| P1 layout stays | B | Same direction only | Shared depth, then every view comes from the same spots |
| P2 20 objects | B. Crops of each object, before and after | Untested. Shop signs are gibberish. | Listed by script on the first visit, before the return, including at least 3 signs |
| P3 doors stay | B, C | State is saved. An open door has never been drawn. | Door leaf cut from the engine's own picture, turned on its hinge |
| P4 5 and 30 minutes | B | Untested | Stored pictures don't age, so P1-P3 carry over |
| P5 reload | C | Works on one street | Same files, new process |
| C1 solid | B, D. Push against walls, doors and furniture all round. | Passes on one saved street | Collision from the shared depth |
| C2 space adds up | B. Block closes, rooms fit in their buildings | Untested | Positions are in metres, and the last corner is painted from both sides |
| C3 no melting or popping, 30 min | B. Damage detector plus looking | Fails | The engine walks and checks the block before the player does |
| C4 light agrees | E. A reviewer walks the route | Untested | One sun direction for the block, given to every spot |
| R1 looks filmed | E. Ten people vote on 10 s clips picked at random | Untested | Remove the five giveaways above |
| R2 no drift | E. Clips from minute 1 and minute 60 in the same vote | No drift in 2 minutes | Copies are never stored, so nothing can fade |
| R3 feels alive | B, E | Partly | People and cars on found paths, moving clouds and palms |
| K1 playable | E. A first-time player | Never tried with a real keyboard and screen | Real keyboard and screen tried before 08:45 |
| K2 continuous for 60 min | B | Untested | Memory use is capped, rehearsed at 05:00 |
| M1 offline | B runs with no network | Untested | Weights are already on disk |

**We aim for 17 of 17.** Nothing is written off in advance. A requirement is reported as passed only with evidence, and as failed, with the reason, if it fails. Aiming high never means rounding up.

**Known trap in R1:** the real clips we have are 5 seconds long. The vote needs 10-second clips, compressed the same way as ours, or people will spot them by length.

## 6. the owner

**Settled on December 22:** the owner finishes in ComfyUI, closes it and says go. From then on the sprint has the whole computer. The GPU limit went to its default, 575 W, and the card dropped out at 23:38, about 90 seconds into the first painting job. **Since the restart at 23:50: 450 W, as the owner chose.** the owner tests whenever we ask.

| When | What |
| --- | --- |
| As soon as a gate passes | the owner can play that build for 5 minutes. Say so on the board, with the exact command. |
| 08:45 | Send the voting page to ten people. Votes close at 11:15. |
| 09:15-09:45 | One person who has never seen the game, and one reviewer for light and shadow. the owner can be the reviewer. |

**Not answered, so we go ahead:** the block is generated once when a new game starts (about 30 minutes, including the engine's own walk). `GOAL.md` asks for the world to grow as the player explores. A walking player covers 8 m in 6 s and the painter needs 15-24 s, so it cannot keep up. Unplanned places are still painted on the spot. The final report lists this as a departure from `GOAL.md`.

**Also open:** EdenLive, the video model, lists unnamed "game-rendered videos" among its training data. `GOAL.md` bans commercial game footage as training data. There is no replacement we could fit in 12 hours, so the sprint keeps it unless the owner says otherwise.

## 7. Risks

| Risk | What we do |
| --- | --- |
| The GPU drops out again | It dropped at 575 W (23:38, first painting job, after passing the load test) and twice at 500 W. the owner chose 450 W at 23:55. If it drops again: 400 W, which ran about 2 hours without a fault. The PC sets 500 W when it boots, so `sprint/start_gpu.sh` must run before any GPU job. A watch looks for a dropout every 20 s. Commit often, save worlds to disk. If it drops: stop all GPU work and tell the owner, because a restart needs a person at the PC. |
| Agents stop when their turn ends | Gate checks at fixed times, plus surprise checks in between (section 9). Idle threads get their next board row. |
| Claude usage limit runs out | Can't be seen from here. Three threads instead of five. If it gets tight, Tester pauses between gates. |
| Painter and renderer don't fit together in 32 GB | They peaked at 18.9 and 17.7 GB separately. Live measures this first. If they don't fit, the painter waits in system memory between spots. |
| A test run hangs | A run stops itself after 20 s without a new frame. The Tester runs from a separate frozen copy of the code. |

## 8. Briefs

**World.** Your job is that a place looks like itself from everywhere. First the shared depth map per spot (section 2, point 2), then 2 steps each way with the same buildings, then the shop and bathroom spots behind the door Live uses. Check each new spot against what the last one showed sharply, and repaint it if the buildings changed. After Gate 1: the other streets, corners, café, laundry. After Gate 2: Calder Bend with no code written for it. Deliver a folder that `live/play.py street=<folder>` can load.

**Live.** Your job is that a person can walk the route without seeing it break. First load World's spots (use `bench/out/exp35/mem_0` until the first real folder arrives) and stop street pictures from appearing in rooms. Then the open door, drawn from the engine's own picture. Then the engine's own walk before play, painting unplanned places during play, people and cars on found paths, and 60 minutes without a stop. Speed is not a goal.

**Tester.** Your job is that nobody can fool themselves. Build one command that walks the real route in the real game and writes pass or fail per requirement with pictures. Finish the damage detector within 60 minutes or drop it and look at sampled frames yourself. Then the 20 objects, the return from the other direction, the voting page with 10-second clips, and the offline run. You own the GPU during both test runs. Report failures plainly.

## 9. Check-ins

The gatekeeper is woken by T3 at every gate and at surprise times in between. Agents don't know when. Each check follows this list:

0. **Has it started?** If `sprint/HOLD` exists, the owner has not said go. Do nothing, message nobody, reply with one line.
1. **Clock.** What should be finished by now (section 4)? How many minutes late are we?
2. **Evidence.** Open the newest pictures and numbers named on the board. A row marked done without real evidence goes back to open.
3. **GPU.** Is it idle while work is waiting? Any Xid error? Any process that isn't ours?
4. **Threads.** Idle with open rows: send the next row. Running for 45 minutes with no commit and no new picture: ask for evidence or the fallback.
5. **Late by more than 20 minutes:** take the shorter road in section 4 now and tell the owner. **Early:** hand out the next row, or bring back something that was set aside.
6. **Log one line** in `sprint/CHECKINS.md`: time, passes so far out of 17, minutes late or early, what was opened, what changed. Lead with what now works.
7. If all is well, message nobody. Never start a GPU job from a check-in.
