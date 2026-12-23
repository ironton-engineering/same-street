# How good is the game? The numbers

One command plays the real game with keys and mouse, without a network, and then scores what was on the screen:

    neural/.venv/bin/python tests/walk_game.py plan=quick|shop|route|full street=<folder>
    neural/.venv/bin/python tests/walk_game.py judge=<run folder>        # score a recording again

It writes `report.md` (pass, fail or not tested for each of the 17 requirements), `report.json` and a folder of pictures.
Every limit comes from real street video, or from things whose right answer was known. A pass by the numbers counts only after someone has looked at the pictures.

## Visual quality: does the picture look right?

| Number | What it says | Real video (18 clips) | Limit |
| --- | --- | --- | --- |
| Broken, % of the picture | torn, smeared, bent, melted or pasted-in parts, with a map of where | middle 0.1, 99% of pictures under 8 | 8 |
| Brightness jumps a minute | the whole picture gets over 8 of 255 levels brighter or darker from one frame to the next | 5.3, all from one phone changing its exposure; 17 of 18 clips have none | 6 |
| Contrast | how far light and dark are apart; a washed-out picture is low | 54 to 94 | 54 |
| Popping, % of the picture | small parts that change outright while the rest moves on | | 3 |
| Vote | people say "filmed" or "computer" for random 10 s clips (`eval/vote.py`) | | GOAL.md, R1 and R2 |

Scores so far:

| Recording | Broken, middle picture | Jumps over 8 levels | Contrast |
| --- | --- | --- | --- |
| Real video | 0.1% | 5.3 a minute | 54 to 94 |
| `sprint/out/quick1`, 00:26 | 5.6% (14 of 61 pictures over 8%) | 22 a minute | 43, washed out |
| `live/out/runs/20261223_004244_walk`, 00:42, colours fixed, another street, with people and a car | 8.9% (17 of 30 over 8%) | none | 60 |

The panorama the owner rejected (`plan_10.jpg`) scores 11.0%, the clean one 0.4%.

## Consistency: is it the same place when you come back?

- **Same view again** (`metrics.revisit`): `look` 0.35, `gone` 20%, `moved` 16 px at most. The same place drawn twice scores 0.19, 6%, 5 px; two different places 0.71, 97%.
- **Same things again** (`eval/objects.py`): 20 signs, benches, trees and so on are looked up at the first visit and again at every later one. Of 83 things drawn twice, 94% count as the same; none of the ones swapped for something else do.
- **Doors, walls, reload:** as the game reports them, checked against the picture (an open door must look open; nobody may walk further than the picture shows free).

## Fidelity: does it do what the player and the camera ask?

- **Solid world** (`metrics.rigid`): how many pixels surfaces are off from where the camera's own movement puts them. Limit 3 px.
- **Pauses and frames per second**, from the clock of every shown frame.

## What the numbers cannot see

- **Real or computer-made.** Three Blender streets score 0.2 to 0.6% broken: they are whole, only not real. `metrics.Realism` cannot tell either. Only the vote decides R1.
- Buildings or palms that lean as a whole, and a shop that turned into another shop between two spots. The return pictures show the second one; the first needs eyes, or the simulated street in `sim/`.
- Damage of a kind the detector never saw in training: it finds 57% of torn and 20% of seam patches then, against 85% and 41% for kinds it knows, all in cities it never saw. It wrongly marks 1 to 3% of whole patches there (`eval/out/broken/report.json`).

## Do the checks fail when they should?

`tests/test_walk_judge.py`: nine made-up runs with known faults, all judged right. `eval/test_checks.py`, `tests/test_vote.py`: the single measures and the vote.
