# Check-ins

| Time | Passed of 17 | Minutes late (+) or early (-) | Opened | Changed |
| --- | --- | --- | --- | --- |
| 23:37 | 0 | -25 | Load test: 575 W set, passed, peak 661 W, 65 C, no Xid | Start signal sent to World, Live, Tester. Hold lifted. |
| 23:39 | 0 | GPU down | Kernel log: GPU fallen off the bus at 23:38:03, 575 W, during exp36 | All GPU jobs stopped, limit goes to 400 W, the owner asked to restart. Agents carry on without the GPU. |
| 23:42 | 0 | -25, GPU down | the owner and gatekeeper: 8m_at08.jpg in normal views. Palms lean, buildings slant, ground smeared under the feet, hardware shop became a café. Start spot is fine. | Row 4 pass mark made stricter, faults sent to World with likely causes |
| 00:13 | 0 | -13 | PC back 23:50, git repaired (nothing committed was lost), 450 W, load test passed 23:55, no Xid. Simulated street: trunk lean 0.4 deg, wall lean 0.1 deg, road 0.1 cm, trunks 3.4 deg off, road 10% filled | World got the four faults in order with likely causes. Three more scenes are rendering. |
| 00:45 | 0 | 0 | Works now: live walk 16 m out and back with people and a car, painter and renderer fit together (29.9 GB), damage detector 11.0% against 0.4%, first full test report, best street so far (`coral_try`). GPU 450 W, no Xid. Opened: `coral_try` panorama, live sheet, quick1 report. Holding back Gate 1: no shop door found (horizon 11 degrees low). 5.6 frames/s live, partly because my render used the processor | World does the door first, sky later. My render now stops while the game runs. Live told to measure again |
| 01:02 | 0 | 0 | Engine measured on the three rebuilt scenes (`sim/out/m2/score.txt`): trunks 0.3 to 0.5 degrees off (3.4 before), lean passes everywhere, ground filled 92 to 98% (10% before), open street passes every distance row. Misses: walls at arm's length are lost over 8 m, road put at pavement height (13 cm), glass fronts 13 to 16% too far | World got the three causes with numbers, for after the shop door |
