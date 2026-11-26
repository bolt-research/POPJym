# POPJym

POPJym reimplements the environments from POPGym 1.0.7 in pure JAX for experiments on memory in reinforcement learning. It includes 16 task families, each with Easy, Medium, and Hard settings (48 environments). Both `reset` and `step` support `jax.jit` and `jax.vmap`. [Original POPGym implementation](https://github.com/proroklab/popgym/tree/410d5aa626dae8024f498354d8781a0d1870c399)

## Comparison with popjaxrl

Chris Lu and colleagues released an earlier JAX implementation with their NeurIPS 2023 paper. POPJym restores several task rules from the original benchmark. [popjaxrl repository](https://github.com/luchris429/popjaxrl)

| Task | Earlier popjaxrl behavior (source) | POPJym behavior |
| --- | --- | --- |
| CountRecallEasy | [The agent could answer only 0 or 1.](https://github.com/luchris429/popjaxrl/blob/12e5d42be3a6bde81cce4234f8be4e119e4318b6/envs/environments/popgym_count_recall.py#L75-L79) | The agent can report any count from 0 through 26. |
| Autoencode | [The agent saw a blank observation for every card during the watch phase.](https://github.com/luchris429/popjaxrl/blob/12e5d42be3a6bde81cce4234f8be4e119e4318b6/envs/environments/popgym_autoencode.py#L71-L77) | The agent sees each suit in order, then recalls the suits in reverse. |
| RepeatFirstEasy | [A 52-card deck allowed 52 guesses and a perfect return of 52/51.](https://github.com/luchris429/popjaxrl/blob/12e5d42be3a6bde81cce4234f8be4e119e4318b6/envs/environments/popgym_repeat_first.py#L33-L39) | The first card is dealt at reset, leaving 51 guesses and a perfect return of 1. |
| MineSweeper | [Clearing every safe square in succession left the episode running.](https://github.com/luchris429/popjaxrl/blob/12e5d42be3a6bde81cce4234f8be4e119e4318b6/envs/environments/popgym_minesweeper.py#L39-L53) | Clearing the last safe square ends the episode. |

Tests compare spaces and metadata with POPGym 1.0.7 for all 48 variants. For each task family, they also compare observations, rewards, privileged state, and termination and truncation flags over a complete episode from a shared initial state. [Validation details](docs/upstream-parity.md)

## Quick start

```bash
python -m pip install "git+https://github.com/bolt-research/POPJym.git"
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

The optional recurrent PPO baseline was tested on RepeatFirstEasy with a GRU and one training seed. [Training guide](popjym/baselines/README.md) · [Run results](docs/ppo-validation.json)

## Citation

If you use POPJym in your work, please cite both papers below to credit the original POPGym benchmark and the earlier JAX implementation in popjaxrl.

```bibtex
@inproceedings{morad2023popgym,
  author    = {Morad, Steven and Kortvelesy, Ryan and Bettini, Matteo and Liwicki, Stephan and Prorok, Amanda},
  title     = {{POPGym}: Benchmarking Partially Observable Reinforcement Learning},
  booktitle = {The Eleventh International Conference on Learning Representations},
  year      = {2023},
  url       = {https://openreview.net/forum?id=chDrutUTs0K}
}

@inproceedings{lu2023structured,
  author    = {Lu, Chris and Schroecker, Yannick and Gu, Albert and Parisotto, Emilio and Foerster, Jakob and Singh, Satinder P. and Behbahani, Feryal},
  title     = {Structured State Space Models for In-Context Reinforcement Learning},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {36},
  pages     = {47016--47031},
  year      = {2023},
  doi       = {10.52202/075280-2036}
}
```

[MIT License](LICENSE)
