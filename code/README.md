# Code excerpts

Short, self-contained excerpts that show how the main ideas are implemented. They are for reading, not a runnable
pipeline: the training environments, reward weights, robot models, controller and trained policies are not
included.

| File | What it shows |
|---|---|
| [`safety/capsule_fit.py`](safety/capsule_fit.py) | Fitting collision capsules to the link meshes (PCA axis, 95th-percentile radius) |
| [`safety/self_collision.py`](safety/self_collision.py) | Batched capsule-capsule distance and the self-collision and soft-limit penalties used in RL training |
| [`gate/chatter_ratio.py`](gate/chatter_ratio.py) | The spectral chatter test of the validation gate, and the action-jerk penalty |
| [`navigation/swept_stop.py`](navigation/swept_stop.py) | The swept-disc safety stop under the navigation policy |
