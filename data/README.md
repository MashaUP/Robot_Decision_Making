# Data

The two data sets of the course are not in the repository. They are linked in the slides of the
homework (Task 1 and Task 2, "Supervised Dataset"). Put them here with these names:

| File | Rows | What is in a row |
|:--|--:|:--|
| `ML2026_diffdrive_push_dataset.npz` | 121,506 | 6 numbers seen by the wheeled robot, 2 wheel speeds chosen by the expert |
| `ML2026_ant_walk_dataset.npz` | 124,615 | 28 numbers seen by the Ant, 8 torques chosen by the expert |

Each file has 1000 episodes, one row every 0.04 s. `python src/check_data.py` reads them and
checks that the simulator of this project goes through the recorded states.

They are only needed to train again. The trained policies are in `models/`.
