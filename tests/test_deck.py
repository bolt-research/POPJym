import jax
import jax.numpy as jnp

from popgym_jax.core.deck import color, rank, shuffled_deck, suit


def test_deck_contains_unique_cards_and_expected_features():
    deck = shuffled_deck(jax.random.key(0), num_decks=1)
    assert deck.shape == (52,)
    assert int(jnp.unique(deck).size) == 52
    ordered = jnp.arange(52)
    assert jnp.array_equal(suit(ordered), ordered % 4)
    assert jnp.array_equal(rank(ordered), ordered // 4)
    assert jnp.array_equal(color(ordered), ordered % 2)
