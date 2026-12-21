# rl-from-scratch

SARSA and Q-learning on FrozenLake, written from scratch in plain Python (no gym, no numpy). I built this while learning RL, mainly to see the on-policy vs off-policy difference with my own eyes instead of just reading about it.

## FrozenLake

```
S F F F
F H F H
F F F H
H F F G
```

You start at S and try to reach G without falling into a hole (H). Reaching G gives +1, everything else gives 0. The ice is slippery: you go where you wanted only 1/3 of the time, otherwise you slide sideways. Episodes stop after 100 steps.

I wrote the environment myself too (`step()` in `frozenlake.py`). Set `Slippery = False` if you want the easy version.

## Run

```
python frozenlake.py
```

Trains SARSA and Q-learning with 5 seeds each (α = 0.05, γ = 0.99, ε = 0.1, 10k episodes), evaluates them greedily over 1000 episodes and prints the learned policy. The seeds are fixed, so you should get exactly the numbers below.

## Results

| | eval success (avg of 5 seeds) | value of start state |
|---|---|---|
| SARSA | 74.1% | 0.30 |
| Q-learning | 73.9% | 0.51 |
| optimal | ~74% | 0.54 |

(The optimal numbers come from value iteration, which I ran separately. It's not in the repo yet.)

Both reach basically optimal play. The interesting part is the last column: they play equally well, but they disagree on how good the start is. SARSA learns the value of how it actually plays during training, random exploration moves and all, so it's more pessimistic (0.30, close to its ~31% success while training). Q-learning learns the value of playing perfectly, even though it explores just as much (0.51). That's on- vs off-policy in one number.

Learned policy (Q-learning, seed 0) next to the optimal one:

```
learned    optimal
< ^ < v    < ^ ^ ^
< H < H    < H < H
^ v < H    ^ v < H
H > v G    H > v G
```

Things I liked seeing:
- In cell 4 it learned to push **left into the wall** instead of going down. Since you can't slip backwards, that means it can never slide right into the hole.
- In cell 14, next to the goal, it presses **down** instead of right. Both reach the goal 1/3 of the time, but missing with "down" keeps you next to the goal.
- The two cells that differ from the optimal policy (top right) are places the agent almost never visits, so it never got enough data there. It doesn't matter for the score.

## Next

- add value iteration to the repo
- learning curves
- cliff walking, where SARSA actually picks a different (safer) path
