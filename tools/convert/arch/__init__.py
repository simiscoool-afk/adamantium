"""Per-architecture conversion rules for tools/convert/convert.py, keyed by the GGUF's `general.architecture`.

An architecture says how its source tensors are stored in the pack (the float form the engine reads, tensors that get
a section of their own), which optional sections it carries, and the license, sampling defaults and extra `meta` keys.
Everything else (tokenizer, dense/gguf, experts, container) is shared.

A source whose `general.architecture` has no entry here is refused by `for_architecture`: rules for one family
applied to another produce a pack that loads and answers with wrong output.
"""
from __future__ import annotations

import re
from pathlib import Path


def gguf_stem(path) -> str:
    """The file name alone, with a trailing `.gguf` (any case) and a shard suffix `-<digits>-of-<digits>` removed."""
    name = re.sub(r"\.gguf$", "", Path(path).name, flags=re.IGNORECASE)
    return re.sub(r"-\d+-of-\d+$", "", name, flags=re.IGNORECASE)


class Arch:
    name = ""
    # float form the engine reads each dense tensor in (name without `blk.N.`); empty = tensors are stored as they are
    form_table: dict[str, str] = {}
    # tensors kept out of the dense pool (they are served from `gguf` or from a section of their own)
    not_in_dense: frozenset = frozenset()
    # tensor name -> section that holds it alone (2 MiB aligned); such tensors are left out of `gguf`
    own_sections: dict[str, str] = {}
    # drafter, hc8 and vision sections
    side_sections = True
    # only the vision projector section (vision/mmproj), written when --mmproj is given
    mmproj_only = False
    projector_type = ""
    # the model's sampling defaults, for a GGUF that does not carry them (llama.cpp's general.sampling.* keys)
    sampling_kv: dict = {}

    def form_of(self, name: str):
        return self.form_table.get(re.sub(r"^blk\.\d+\.", "", name))

    def native(self, name: str, type_name: str) -> bool:
        """A quantized tensor the engine reads from the source bytes as they are."""
        return self.form_of(name) is None

    def split_source(self, model, kv: dict) -> None:
        """Split source tensors this family stores merged, in place, before any section is laid out.

        A merged weight becomes one `model.where` entry per half the engine reads, each a view of the same bytes:
        no copy, and the merged name is gone. Default: this family keeps its source tensors as they are.
        Called by convert.py right after the shards are read, so every step below it sees the split names.
        """

    def license(self, kv: dict) -> dict:
        raise NotImplementedError

    def default_name(self, first_gguf, kv: dict, sections_from: bool = False) -> str:
        raise NotImplementedError

    def meta_extra(self, kv: dict, tensors: dict, own: dict) -> dict:
        """Keys added to `meta`: `tensors` are the `gguf` tensors' entries, `own` the own-section tensors' ones."""
        return {}

    def check(self, kv: dict, own: dict) -> None:
        """Raise ConvertError when the source does not fit this architecture."""


REGISTRY: dict[str, Arch] = {}


def register(arch: Arch, *names: str) -> None:
    for n in names or (arch.name,):
        REGISTRY[n] = arch


class UnknownArchitecture(Exception):
    """`general.architecture` names a family this tool has no rules for.

    The alternative — applying another family's rules — yields a pack that carries the wrong tensor mapping and
    still reports success, so refusing is the only answer that cannot be mistaken for a conversion."""


def for_architecture(name) -> Arch:
    """The rules for `general.architecture`. A family without its own entry is refused, not guessed at."""
    from . import qwen4exp  # noqa: F401  (registers itself)
    arch = REGISTRY.get(name) if name else None
    if arch is None:
        raise UnknownArchitecture(
            f"no conversion rules for architecture {name!r}; this tool knows {', '.join(sorted(REGISTRY))}, "
            f"and another family's tensors do not map through them")
    return arch
