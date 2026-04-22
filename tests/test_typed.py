from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pytest
from pydantic import BaseModel

from auon import Dict, Int, String, Struct, Variant, decode, dumps, encode, from_value, to_value


class FlagsModel(BaseModel):
    enabled: bool
    retries: int


@dataclass
class PackageInfo:
    name: str
    stable: bool


def test_decode_supports_pydantic_models_from_text() -> None:
    value = decode(FlagsModel, "enabled = true, retries = 3,")

    assert value == FlagsModel(enabled=True, retries=3)


def test_decode_supports_dataclasses_from_dom() -> None:
    value = from_value(
        PackageInfo,
        Struct(
            [
                ("name", String("Aura")),
                ("stable", Variant("false")),
            ]
        ),
    )

    assert value == PackageInfo(name="Aura", stable=False)


def test_decode_supports_typing_shapes_where_straightforward() -> None:
    assert decode(list[int], "1, 2, 3,") == [1, 2, 3]
    assert decode(dict[int, str], '1 = "one", 2 = "two"') == {1: "one", 2: "two"}
    assert decode(tuple[int, str], '(1, "Aura")') == (1, "Aura")
    assert decode(Literal["Aura"], '"Aura"') == "Aura"


def test_encode_prefers_structs_for_string_keyed_mappings() -> None:
    value = encode({"name": "Aura", "stable": True})

    assert value == Struct(
        [
            ("name", String("Aura")),
            ("stable", Variant("true")),
        ]
    )


def test_encode_preserves_non_string_mapping_keys_as_dict() -> None:
    value = to_value({1: "one", 2: "two"})

    assert value == Dict([(Int(1), String("one")), (Int(2), String("two"))])


def test_encode_supports_pydantic_models_and_pretty_dumps() -> None:
    model = FlagsModel(enabled=False, retries=7)

    assert encode(model) == Struct(
        [
            ("enabled", Variant("false")),
            ("retries", Int(7)),
        ]
    )
    assert dumps(model, pretty=True) == "enabled = false,\nretries = 7,\n"


def test_decode_rejects_invalid_target_shapes() -> None:
    with pytest.raises(Exception):
        decode(FlagsModel, '[1, 2, 3]')
