from __future__ import annotations

from io import StringIO

import pytest

from auon import (
    Char,
    Dict,
    Float,
    Int,
    List,
    String,
    Struct,
    Tuple,
    Variant,
    dump,
    dumps,
    load,
    loads,
    parse_value,
)


def test_parse_value_normalizes_aliases_and_root_lists() -> None:
    value = parse_value("true, 1, 2.5,")

    assert value == List(
        [
            Variant("true"),
            Int(1),
            Float(2.5),
        ]
    )


def test_parse_value_accepts_comments_and_root_dicts() -> None:
    value = parse_value('/* head */ "name" = "Aura", // tail\n"stable" = true,')

    assert value == Dict(
        [
            (String("name"), String("Aura")),
            (String("stable"), Variant("true")),
        ]
    )


def test_parse_value_rejects_duplicate_struct_fields() -> None:
    with pytest.raises(Exception, match="duplicate"):
        parse_value('name = "Aura", name = "Other"')


def test_parse_value_rejects_duplicate_dict_keys() -> None:
    with pytest.raises(Exception, match="duplicate"):
        parse_value('[1 = "one", 1 = "uno"]')


def test_parse_value_rejects_semicolons_and_expressions() -> None:
    with pytest.raises(Exception):
        parse_value("enabled = true;")

    with pytest.raises(Exception):
        parse_value("1 + 2")


def test_parse_value_keeps_tuple_distinct_from_root_list() -> None:
    assert parse_value("(1, 2)") == Tuple([Int(1), Int(2)])
    assert parse_value("1, 2") == List([Int(1), Int(2)])


def test_dumps_uses_root_omission_and_aliases_in_compact_mode() -> None:
    text = dumps(
        Struct(
            [
                ("enabled", Variant("false")),
                ("retries", Int(2)),
            ]
        )
    )

    assert text == "enabled = false, retries = 2"


def test_dumps_pretty_emits_multiline_documents() -> None:
    text = dumps(
        List(
            [
                Struct([("enabled", Variant("true"))]),
                Char("x"),
            ]
        ),
        pretty=True,
    )

    assert text == "(\n  enabled = true\n),\n'x',\n"


def test_dump_and_load_round_trip_file_like_objects() -> None:
    value = Dict([(String("name"), String("Aura")), (Int(1), Float(2.0))])
    buffer = StringIO()

    dump(value, buffer)
    buffer.seek(0)

    assert load(buffer) == value


def test_loads_is_parse_value_alias() -> None:
    assert loads("'a'") == Char("a")
