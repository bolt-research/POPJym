"""Supported memax models and the shared recurrent-trunk factory."""

from memax.equinox.train_utils import build_named_model

MEMORY_MODELS = (
    "Identity",
    "GRU",
    "LSTM",
    "Elman",
    "ElmanReLU",
    "MGU",
    "IndRNN",
    "LRU",
    "LinearRNN",
    "FFM",
    "FART",
    "FWP",
    "S6",
    "NMax",
    "Stack",
    "Attention",
    "Attention-RoPE",
    "Attention-ALiBi",
    "DeltaNet",
    "DeltaProduct",
    "GDN",
    "TTTL",
    "TTTL-RoPE",
    "Spherical",
    "PSpherical",
)


def build_memory(
    model_name, input_size, hidden_size, num_layers, *, key, memory_kwargs=None
):
    """Build a memax trunk with its standard carry and episode-start protocol."""
    return build_named_model(
        model_name=model_name,
        input=input_size,
        hidden=hidden_size,
        output=hidden_size,
        num_layers=num_layers,
        key=key,
        layer_kwargs=None if memory_kwargs is None else {model_name: memory_kwargs},
    )
