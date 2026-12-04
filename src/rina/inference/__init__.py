"""RiNA inference: load a verified checkpoint, stream generations with the carried recurrent state, score text.

Inference only: no optimizer, no backward, weights hashed before/after. Generated text is never training data
(``corpus_eligible: False``) and is never written to a corpus directory.
"""

from rina.inference.runtime import GenerationConfig, Rina, load_model

__all__ = ["GenerationConfig", "Rina", "load_model"]
