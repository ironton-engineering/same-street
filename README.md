# Same Street

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A neural game engine. You walk through a street that nobody modelled: every place was painted by an image model, and a video model draws each frame live while you move. It runs offline on one PC with an RTX 5090.

![Turning round on Coral Mile: palm trees, umbrellas, a car and the hardware shop](media/new_picture_turn.webp)

*Coral Mile, recorded in play with the newest picture, tried live for the first time on December 23, 2026.*

![Walking up to the hardware shop](media/new_picture_walk.webp)

*All clips on this page are the best stretches of long recordings, uncut and at the speed the game ran at. The ones below come from the test runs before the newest picture. [Watch those in full size (MP4, 28 MB)](media/same_street.mp4).*

## Two districts, one engine

Calder Bend is a rainy brick town. It was made with the same command as Coral Mile, from a different description and different reference pictures. This clip is from an earlier version, in which people still started from hand-made body shapes.

![A wet brick street with tram tracks in Calder Bend](media/calder_bend.webp)

## A look round Coral Mile

| | |
| --- | --- |
| ![Turning round on the avenue while people and a car go by](media/coral_mile_turn.webp) | ![The harbour, with moving clouds](media/harbour.webp) |
| The avenue. People and cars are painted by the engine and find their own way. | The harbour, two streets on. |
| ![Walking up to the hardware shop on Coral Mile](media/coral_mile_shop.webp) | ![Tools and tills in the hardware shop](media/hardware_shop.webp) |
| The way to the shop. | Inside the hardware shop, through a door the player opened. |
| ![Shops in Viaduct Lane](media/viaduct_lane.webp) | |
| Viaduct Lane, on the way round the block. | |

## It remembers

The same views on the first visit and after 30 minutes away. The world keeps what it has painted, so a place you come back to is the place you left.

![First visit and 30 minutes later, side by side](media/after_30_minutes.jpg)

## What the last test run showed

December 23, 2026, version `rc2`, played by a script with keys and mouse and without a network:

| | |
| --- | --- |
| Played in one go | 61 minutes, 39,700 frames, no crash and no reset |
| Way round the block | 7 of 7 corners and street middles, and back at the start |
| Rooms entered | hardware shop, bathroom, café, laundry |
| Views the same after the 5-minute lap | 40 of 40 |
| Views the same after 30 minutes away | 24 of 24 |
| Doors as the player left them | 4 of 4, after 5 minutes, after 30 minutes and after saving and loading |
| Picture | 1280 × 704, 10.8 frames a second on average |

**Against the project's own 17 requirements, 3 pass by the numbers:** the world is generated, the layout stays, and doors stay as the player left them. Nine fail and five are not tested. Three of the nine fail only because a passer-by or a moving car changed one view. [The full report](sprint/FINAL.md) has the number behind each verdict. The pictures and recordings it links to are not in this repository.

## What does not work yet

- **It does not pass for real footage.** One viewer told all 20 clips of a mixed test apart, 8 from the game and 12 real.
- **Shapes tear** a few metres away from a painted place, and neighbouring paintings sometimes disagree.
- **The newest picture is barely tested.** It takes away most of the smearing in turns, but ran for only 94 seconds. Edges against the sky are jagged, and people close by still fall apart.
- **The second district has not passed a full test yet.** Time ran out before the way back.
- **It stutters now and then.** The longest pause in the 61 minutes was 4.5 seconds.

[GOAL.md](GOAL.md) has the 17 requirements the project is measured by.

## How it works

1. **Paint.** From a description and a few reference pictures, an image model (FLUX.2 Klein 4B) paints a full circle around one place, then the next place 8 m on, matched to the first.
2. **Measure.** A depth model (MoGe-3) reads the distances back from each painting. Walls, floors, doors and the way for people and cars come from those distances. No building, room or path is placed by hand.
3. **Remember.** Paintings and distances are stored as the street's memory. Opened doors are stored with it.
4. **Draw.** For every step the memory is shown from the player's eye, and a video model (EdenLive 5B) turns that into the frame, with light, people, cars and wind. In the newest version the painting itself is shown wherever it agrees with the model's frame.

## In this repository

| Folder | What it holds |
| --- | --- |
| `live/` | The game: live drawing, people, cars, weather, controls |
| `neural/` | Painting, distances, memory |
| `world/` | Walls, doors and rooms found in the paintings |
| `specs/` | Descriptions and reference pictures of the districts |
| `sim/` | Streets in Blender with known distances, to measure the engine |
| `eval/`, `tests/` | Scores, the scripted player and the judge |
| `sprint/` | Plan, board and check-in log of the 12-hour sprint |

The model weights (91 GB) and the finished streets are not included, so the game does not start from this repository alone.

## License

[MIT + NO CLAUDE (MITNC-1.0)](LICENSE), from [the-shop/mitnc](https://github.com/the-shop/mitnc): MIT-style terms for everyone except Anthropic, PBC and its affiliates. This makes the code source-available, not open source.

The models the game uses are not part of this repository and keep their own licenses.
