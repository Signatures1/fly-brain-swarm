# Week 1: Setup and speed test

> Update (week 3): the speed budget is now set from the total training steps planned (not one 20 s episode); the "127k neurons" is the 630 data (the 783 data used from week 3 has ~139k); the placeholder inputs and the Brian2 check are handled in week 3.

## Goal
Set up the simulator and brain model, then I checked whether a fly brain can run
fast enough inside the drone control loop to train with RL.
Target: one 20 s episode with 2 drones in under ~60 s.

## Done
- Environment: conda (Miniforge), Python 3.12, pybullet from conda-forge,
  gym-pybullet-drones installed with `--no-deps` (pip tried to build pybullet from source)
- `scripts/hover_2drones.py`: 2 drones hold position at 1 m with PID for 20 s
- `scripts/build_subcircuit.py`: keeps the N neurons most strongly connected
  downstream from the input neurons; saves them in the original Shiu et al. format
- `scripts/lif_numpy.py`: NumPy version of the Shiu et al. LIF model (same equations
  and constants as model.py), runs one brain per drone at once
- `scripts/brain_speedtest.py`: times the brain stepped per control step (1/48 s)

## Results (i7-10700KF, CPU only) (TORONTO HOME PC SETUP)
| Test | Result |
|---|---|
| Physics only, 2 drones, 20 s, no GUI | ~1.5 s |
| Full brain (127k neurons), Brian2, 1 s of brain | ~32.5 s |
| Full brain, Brian2, 0.1 s of brain | ~10.5 s |
| -> Brian2 full brain | ~8 s setup + ~24 s per brain-second (~16 min per episode with 2 brains, one per drone) |
| NumPy LIF, 1000 neurons | 42.8 s per episode |
| NumPy LIF, 2000 neurons | 46.7 s per episode |
| NumPy LIF, 5000 neurons | 61.4 s per episode |

## Decisions
- Full brain is ~16x too slow for RL -> use a subcircuit (backup plan from the proposal).
- Brian2 has large overhead per `run()` call, and the drone loop needs 960 calls per
  episode -> wrote a NumPy LIF with the same equations instead.
- Use ~2000 neurons: fits the 60 s budget with room for physics and RL.
- Time barely grows with size (Python loop dominates) -> if training is too slow,
  speed up the loop (larger dt or PyTorch on GPU) instead of shrinking the brain.

## Notes / limitations
- Input neurons are placeholders (21 sugar-sensing neurons from the Shiu et al. example).
- The NumPy LIF has not yet been checked against Brian2 on the same input.

## Next (week 2)
- Pick real input neurons (for the drone sensors) and output neurons (for the decoder)
- Validate NumPy LIF vs Brian2 (similar firing rates on the same input)
- Build the goal-collection environment (arena, goals, rays, reward)
- Start the PID + rule and MAPPO + MLP baselines