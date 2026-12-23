# Same Street: scope for a neural game engine

Dec 22, 2026 · @owner

## Summary

The goal is a neural game engine: a system that generates a realistic, playable world live, so a game can be made without modelling and placing its objects by hand. The fidelity target is a top-budget open-world game such as GTA 6.

Same Street is the first game made with the engine, and the proof that it works. It is an original game with its own name, city, characters, brands and art. Nothing is copied from GTA or any other game.

The MVP is walking. The player explores a small district, enters a shop, goes into its bathroom, leaves, and finds everything the same on return. The MVP is done when the walk test and all 17 requirements below pass on the target PC.

This is a personal research project with no commercial use. This document sets out what to build and how to tell when it works. How to build it is up to the engineering team.

## The engine and its first game

The engine turns a description of a place, plus the player’s input, into a continuous first-person view. Nobody models a lamp post or dresses a shop shelf. Once the first place works, the same engine should make a different one with no new code.

As research, this is work on domain-specific diffusion models, neural rendering, interactive world simulation and computer graphics. It is not general-purpose LLM pretraining or frontier language model development. Anthropic’s [AI research safeguards post](https://www.anthropic.com/news/expanding-safeguards-ai-research) of December 18, 2026 restricts LLM pretraining and says machine learning on other kinds of models is not a target. The post does not name diffusion or video models, so placing this project outside the restriction is our reading of its stated scope.

Same Street is set in Calder Bend, a fictional river city of brick mills, steep side streets, overhead tram wires and wet, overcast light. Every place, sign, brand, character and vehicle is invented for this project.

A generated video becomes a game when five things are true:

1. **The player is in control.** The view and movement follow the mouse and keyboard, not a script.
2. **The place stays the same.** Turning around or coming back later shows the same street, not a similar one.
3. **The world is solid.** Walls stop the player, floors hold them up, and objects keep their shape.
4. **Changes last.** A door left open is still open on return.
5. **It keeps going.** Play ends when the player stops, not when a clip runs out.

## Priorities

When two goals conflict, the higher one wins. The first three must all pass for the MVP.

1. **Persistence.** The world remembers what it is.
2. **Physical coherence.** Space, objects and light behave as they do in real life.
3. **Realism.** It looks like filmed footage of a real street.
4. **Responsiveness.** The delay between input and picture gets shorter.
5. **Frame rate and resolution.** These are optimized after the MVP passes.

The game may not hide forgetting. Blocking the way back, filling the view with fog or quietly resetting the scene counts as a failure.

## The MVP walk test

The MVP takes place in one continuous district of a few blocks. It has three places the player can enter: a hardware shop with a bathroom, a café and a laundry. A river and a railway form its edges, so the player never meets an invisible wall. Every other door is locked, and stays locked.

*Diagram: The route leaves every place and comes back to it (walk test route · steps 1 to 5)*

+ River: edge of the district
+ Railway · edge
+ Café
+ Hardware · shop
+ Bathroom
  + 3
+ Laundry
+ 1
+ 2
+ 4
+ 5
+ Tram Street
+ Quay Street
+ Ferry Row
+ 2 → 3
+ 5 → 1: Mill Lane
+ 1 → 2, 4

1. Start on Tram Street and turn a full circle to see what is there.
2. Open the shop door and walk in.
3. Go through to the bathroom, and leave its door open on the way out.
4. Leave the shop and walk around the block, out of sight of it.
5. Return from the opposite direction. Compare the street, shop and bathroom with the first visit.
6. Save, quit, reload and compare everything again.

## MVP requirements

All 17 must pass on the target PC. The numbers are proposed starting targets, to be adjusted once the first model has been scored.

| ID | Requirement | Pass check |
| --- | --- | --- |
| E1 | The world is generated, not assembled. | No visible object was modelled or placed by hand. |
| E2 | It is an engine, not a single scene. | A second district with a different setting is made from a written description and original reference images. It passes P1 to P3 and C1 with no new code or training. |
| P1 | Streets, rooms, doors and windows keep their layout. | No layout changes between first visit and return. |
| P2 | Signs, furniture, shop stock and other fixed objects stay put and look the same. | 20 objects listed on the first visit are all found, unchanged, on return. |
| P3 | Changes the player makes last. | Every door is as the player left it. |
| P4 | Memory does not fade with time or distance. | P1 to P3 pass after 5 minutes away and after 30. |
| P5 | A saved world comes back the same. | P1 to P3 pass after quitting and reloading. |
| C1 | The world is solid. | The player cannot pass through walls, closed doors, furniture or the ground. |
| C2 | Space adds up. | Walking around the block returns to the start, and interiors fit inside their buildings. |
| C3 | Objects hold their shape and size as the player moves. | No melting, duplicating, popping in or vanishing in a 30-minute recording. |
| C4 | Light and shadow agree with their sources. | A reviewer finds no contradictions along the route. |
| R1 | The world looks like filmed footage. | Ten people judge 10-second clips mixed with real street footage. At least one game clip in three is taken for real. |
| R2 | Quality does not drift. | Clips from minute 60 score as well on R1 as clips from minute 1. |
| R3 | The city feels alive. | Pedestrians, traffic and weather move believably. Individual passers-by need not be remembered. |
| K1 | The player walks, looks around freely and opens and closes doors. | A first-time tester finishes the route without help. |
| K2 | Play is live and continuous. | No prerecorded clips, cuts or loading screens, and no reset in 60 minutes. |
| M1 | Everything runs on the target PC, offline. | The full walk test passes with the network unplugged. |

Every build also logs frame rate, input delay, resolution, video memory and system memory. None of these has a pass mark in the MVP, but the log shows whether a design can be made fast later.

## Out of scope for the MVP

- Entering or driving vehicles
- Picking up, moving or using objects other than doors
- Talking to characters, or characters who remember the player
- Missions, combat, scoring or story
- Sound
- A city without edges
- Multiplayer
- A frame rate or resolution target
- Any commercial release

## Fixed constraints

| Constraint | What it means for the team |
| --- | --- |
| One PC | RTX 5090 (32 GB of video memory), 64 GB of DDR5 and a Core i9-14900KS. The same machine runs the game and any training. |
| Little or no training | Start with existing models. Fine-tune only when one fails a requirement and nothing simpler fixes it. |
| New architecture | Encouraged as new ways to combine existing models, or as small trained parts added to them. Training a new base model from scratch is out of reach on one PC. |
| Neural picture | The model generates everything the player sees. A hidden record of the world, such as rough shape, door states and changes, is allowed if the engine creates it. |
| No pre-built 3D backbone | Do not rely on a pre-authored or pre-compiled 3D environment mesh as the engine's backbone. Pre-built 3D geometry caps scene complexity and cannot support unplanned emergent exploration (for example, walking down a street and randomly deciding to climb down into the sewers beneath it when nobody designed sewers upfront). The neural world model must generate the world live, and any hidden spatial record (geometry, occupancy, visual memory, door or edit states) must emerge lazily and incrementally from what the model generates as the player explores. |
| Original content | No footage, maps, assets, characters, logos or music from GTA or any other commercial game, either as references or as training data. |
| Research only | Non-commercial licenses are fine. Check every license for country limits before downloading. |

## Starting points

None of the systems checked meets the MVP. Speed on a 5090 is close to solved at low resolution, while memory and realism are not. On [SceneMemBench](https://arxiv.org/pdf/2611.31803), no open model scored above about 0.38 out of 1 for correct geometry when returning to a place from a new viewpoint.

| System | What it offers | What is missing |
| --- | --- | --- |
| [Matrix-Game 4.0](https://arxiv.org/html/2610.27999v1) | Runs at 480p and 60 FPS on one 5090, with 112 ms from key press to picture and about 18 GB of video memory. Game code tracks the world and a model draws it. | Each game needed its own model, fine-tuned on 64 GPUs. The report shows third-person, driving and flight games, and lists better visual fidelity as future work. |
| [Nostos](https://arxiv.org/pdf/2612.04759) | A small memory add-on that beat Matrix-Game 3.5 at matching a revisited place in its author’s tests. It trains only 0.1% extra parameters on top of an existing model. | Tested on a data-center GPU using 74 GB, for about 12 seconds at a time. The paper gives no license. |
| [HY-WorldPlay 1.5](https://huggingface.co/tencent/HY-WorldPlay) | First-person and realistic scenes at 480p, with memory of earlier frames. It led most measures for returning to a view already seen in SceneMemBench. | Its stated 24 FPS does not name the hardware. It uses a custom community license that needs reading first. |
| [ABot-World-0](https://arxiv.org/pdf/2607.19191) | Runs at 720p and up to 16 FPS on one 5090, using about 19 GB. Trained on city and indoor scenes. | Input takes 1.2 seconds to show. Lasting scene memory is listed as future work. |
| [MiniMax H3](https://vdf.ai/blog/minimax-h3-local-comfyui/) | A reference for visual quality. | Not live: a 5-second clip took over 9 minutes on two 5090s. Its open-weight license [excludes the US](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/QA-about-License.md) unless MiniMax approves an application. |

Performance figures come from each system’s own report, except H3’s, which come from a third-party guide. None has been tested on the target PC.

## First work

1. **Set the test.** Write the description of the district, make original reference images, and list the 20 objects for P2.
2. **Score what exists.** Run each starting point whose license allows it on the target PC, and mark it against the 17 requirements.
3. **Decide where memory lives.** It can sit in the model, in a hidden record, or in both. Choose on test results.
4. **Name the biggest gap.** Define the smallest new part that would close it. This is where new architecture work starts.
5. **Build outward.** Pass the test on one street, then add the shop and bathroom, then the full route, then the second district.

## Risks

- **Memory may fail on long absences.** The Nostos and Matrix-Game 4.0 tests ran for under a minute, and P4 asks for 30 minutes. Test returning before improving the look.
- **An engine may not generalize.** The fastest system needed a model trained per game, which E2 rules out. Test a second setting early.
- **Fidelity and speed pull against each other.** The fastest result on a 5090 is only 480p. Reject a design whose logs show no path to higher quality at playable speed.
- **Pre-built 3D geometry caps emergent complexity.** A compiled 3D scene backbone turns the engine back into a traditional game with an AI skin and fails unplanned actions like descending into street sewers. Build persistence and collision lazily from the neural model's own generated world instead.

## Open decisions

- [ ] What setting should the second district have? It should look nothing like Calder Bend.
- [ ] Does the bathroom mirror need a correct reflection? Proposed: no for the MVP, but it must not show anything impossible.
- [ ] What is the slowest speed a tester can comfortably walk the route at? Agree on it after the first models are scored.

## After the MVP

Each stage starts when the one before it passes.

1. **Walk (MVP).** One district, three interiors, working doors.
2. **Touch.** The player picks up, moves and uses objects. It passes when a moved object is still where the player left it.
3. **Drive.** The player enters, drives and parks vehicles. It passes when the city holds together at driving speed and a parked car is there on return.
4. **Full game.** The city has no edges, characters talk and remember, and there are goals to pursue. Sound, frame rate and resolution targets are set before this stage.
