# popjym

popjym reimplements the environments from POPGym in pure JAX for experiments on memory in reinforcement learning. It includes 16 task families, each with Easy, Medium, and Hard settings (48 environments). Both `reset` and `step` support `jax.jit` and `jax.vmap`. [Original POPGym implementation](https://github.com/proroklab/popgym/tree/410d5aa626dae8024f498354d8781a0d1870c399)

## Comparison with popjaxrl

[popjaxrl](https://github.com/luchris429/popjaxrl) provides an earlier JAX implementation of POPGym, and [FLAIROx/popjym](https://github.com/FLAIROx/popjym) packages those environments. The table compares popjaxrl with this project on four tasks where this implementation restores the original POPGym rules.

| Task | Earlier popjaxrl behavior (source) | popjym behavior |
| --- | --- | --- |
| CountRecallEasy | The agent could answer only 0 or 1. [popjaxrl issue #10](https://github.com/luchris429/popjaxrl/issues/10) | The agent can report any count from 0 through 26. |
| Autoencode | [The agent saw a blank observation for every card during the watch phase.](https://github.com/luchris429/popjaxrl/blob/12e5d42be3a6bde81cce4234f8be4e119e4318b6/envs/environments/popgym_autoencode.py#L71-L77) | The agent sees each suit in order, then recalls the suits in reverse. |
| RepeatFirstEasy | [A 52-card deck allowed 52 guesses and a perfect return of 52/51.](https://github.com/luchris429/popjaxrl/blob/12e5d42be3a6bde81cce4234f8be4e119e4318b6/envs/environments/popgym_repeat_first.py#L33-L39) | The first card is dealt at reset, leaving 51 guesses and a perfect return of 1. |
| MineSweeper | [Clearing every safe square in succession left the episode running.](https://github.com/luchris429/popjaxrl/blob/12e5d42be3a6bde81cce4234f8be4e119e4318b6/envs/environments/popgym_minesweeper.py#L39-L53) | Clearing the last safe square ends the episode. |

## Quick start

```bash
pip install popjym
```

```python
import jax
import popjym

env = popjym.make("RepeatFirstEasy")
reset_key, step_key = jax.random.split(jax.random.key(0))
first_suit, state = env.reset(reset_key)
obs, state, reward, terminated, truncated, info = jax.jit(env.step)(
    step_key, state, first_suit
)
```

## Citation

If you use popjym in your work, please cite this software and the original POPGym benchmark paper.

```bibtex
@software{wang2026popjym,
  author  = {Zekang Wang and Zhe He},
  title   = {{popjym}},
  year    = {2026},
  version = {0.1.0.post1},
  url     = {https://github.com/bolt-research/popjym}
}
```

```bibtex
@inproceedings{morad2023popgym,
  author    = {Morad, Steven and Kortvelesy, Ryan and Bettini, Matteo and Liwicki, Stephan and Prorok, Amanda},
  title     = {{POPGym}: Benchmarking Partially Observable Reinforcement Learning},
  booktitle = {The Eleventh International Conference on Learning Representations},
  year      = {2023},
  url       = {https://openreview.net/forum?id=chDrutUTs0K}
}
```

For the earlier JAX implementation in `popjaxrl`, see [Structured State Space Models for In-Context Reinforcement Learning (NeurIPS 2023)](https://proceedings.neurips.cc/paper_files/paper/2023/hash/92d3d2a9801211ca3693ccb2faa1316f-Abstract-Conference.html).
