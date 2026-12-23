# Final report: the 17 MVP requirements

**0 pass, 2 fail, 4 not tested, 11 open**. Written 11:34, test run 2 is not finished.

"Pass" means by the numbers. It is confirmed by eye only where the row says so.

| ID | Requirement | Verdict | Number | Evidence | Run and version |
| --- | --- | --- | --- | --- | --- |
| E1 | The world is generated, not assembled. | **open** | So far: hand-written shapes drawn on the street 0 times, painted figures 247,217 times (35,585 cars, 211,632 people). Verdict waits for the judge | [events.jsonl](out/run2/walk/play/events.jsonl) | run 2, `rc2` (a92e70e), `block6_live` |
| E2 | It is an engine, not a single scene. | **open** | waits for second district | - | run 2, `rc2` (a92e70e), `calder5_live` |
| P1 | Streets, rooms, doors and windows keep their layout. | **open** | So far: 40 of 40 views the same on the return (start, shop, bathroom, café, laundry); 152 of 152 on the passes in between. Verdict waits for the judge | [return_start.jpg](out/run2/walk/pictures/return_start.jpg) [return_hardware_shop.jpg](out/run2/walk/pictures/return_hardware_shop.jpg) [return_restroom.jpg](out/run2/walk/pictures/return_restroom.jpg) [return_cafe.jpg](out/run2/walk/pictures/return_cafe.jpg) [return_laundry.jpg](out/run2/walk/pictures/return_laundry.jpg) | run 2, `rc2` (a92e70e), `block6_live` |
| P2 | Signs, furniture, shop stock and other fixed objects stay put and look the same. | **open** | waits for the judge | - | run 2, `rc2` (a92e70e), `block6_live` |
| P3 | Changes the player makes last. | **open** | So far: 4 of 4 doors as left on the return and 4 of 4 after 30 minutes. Whether each opened door also looks open waits for the judge | [events.jsonl](out/run2/walk/play/events.jsonl) | run 2, `rc2` (a92e70e), `block6_live` |
| P4 | Memory does not fade with time or distance. | **open** | So far: after 5.4 minutes 40 of 40 views the same and 4 of 4 doors as left; after 30.3 minutes 24 of 24 views and 4 of 4 doors. The 20 things wait for the judge | [return_start.jpg](out/run2/walk/pictures/return_start.jpg) [return_hardware_shop.jpg](out/run2/walk/pictures/return_hardware_shop.jpg) [return_restroom.jpg](out/run2/walk/pictures/return_restroom.jpg) [run2_after30.jpg](out/run2_after30.jpg) | run 2, `rc2` (a92e70e), `block6_live` |
| P5 | A saved world comes back the same. | **open** | waits for reload | - | run 2, `rc2` (a92e70e), `block6_live` |
| C1 | The world is solid. | **open** | So far: 4 of 4 closed doors held. The other 12 tries at walls and furniture wait for the judge | [events.jsonl](out/run2/walk/play/events.jsonl) | run 2, `rc2` (a92e70e), `block6_live` |
| C2 | Space adds up. | **open** | So far: past 7 of 7 corners and street middles and back at the start, 8 of 8 views there the same. Whether the rooms fit inside their buildings needs a look | [return_start.jpg](out/run2/walk/pictures/return_start.jpg) | run 2, `rc2` (a92e70e), `block6_live` |
| C3 | Objects hold their shape and size as the player moves. | **open** | waits for the judge | - | run 2, `rc2` (a92e70e), `block6_live` |
| C4 | Light and shadow agree with their sources. | **not tested** | no reviewer has gone along the route | - | - |
| R1 | The world looks like filmed footage. | **fail** | 0 of 8 game clips taken for real (needed: 1 in 3); 20 of 20 clips told apart. 1 of 10 people voted (the owner), voting closed at 11:15 | [result.json](out/run1/vote/result.json) | run 1, 368737c, `block5_live` |
| R2 | Quality does not drift. | **not tested** | No votes on it. Measured drift on the street, first against last five minutes: contrast 70.0 to 69.3, fine detail 10.9 to 9.7 (partly other places). The same views, first visit against 30 minutes later, contrast and fine detail: start: 68.9 to 69.2 and 15.3 to 15.2; hardware_shop: 63.0 to 62.9 and 6.2 to 6.0; restroom: 50.9 to 51.2 and 3.4 to 3.4 | [drift.json](out/run2/drift.json) [run2_after30.jpg](out/run2_after30.jpg) | run 2, `rc2` (a92e70e), `block6_live` |
| R3 | The city feels alive. | **not tested** | nobody has judged it from the video | [video.mp4](out/run2/walk/play/video.mp4) | run 2, `rc2` (a92e70e), `block6_live` |
| K1 | The player walks, looks around freely and opens and closes doors. | **not tested** | no first-time player yet; the walk was scripted | - | - |
| K2 | Play is live and continuous. | **fail** | 61.3 minutes without a stop, a cut or a reset, 39,700 frames, 10.8 a second. Three pauses over 1 s: 4.54 s (10:50:08), 1.43 s (10:28:02), 1.06 s (10:31:55). The 1 s limit is ours; GOAL.md names none. The 4.54 s came 36 s after a 16-thread processor job was started beside the game: likely the cause, not proven | [process.json](out/run2/walk/play/process.json) [timeline.jpg](out/run2/walk/pictures/timeline.jpg) | run 2, `rc2` (a92e70e), `block6_live` |
| M1 | Everything runs on the target PC, offline. | **open** | So far: no network in the whole walk of 61.3 minutes. Verdict waits for the reload | [process.json](out/run2/walk/play/process.json) | run 2, `rc2` (a92e70e), `block6_live` |

## How it was measured

- Test run 2 is the frozen version `rc2`, played by a scripted player with keys and mouse in a process without a network. Its full report: [out/run2/report.md](out/run2/report.md).
- The 5 minutes away of P4 are the lap round the block, counted only while the start and the shop are out of sight. The 30 minutes are a separate walk.
- Later views are compared with the first-visit view that has the same doors open or shut. Every other change counts.
