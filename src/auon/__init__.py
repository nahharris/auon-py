from __future__ import annotations

from dataclasses import MISSING, asdict, dataclass, fields, is_dataclass
from io import TextIOBase
from typing import Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel


class AuonError(ValueError):
    pass


@dataclass(frozen=True)
class Int:
    value: int


@dataclass(frozen=True)
class Float:
    value: float


@dataclass(frozen=True)
class String:
    value: str


@dataclass(frozen=True)
class Char:
    value: str

    def __post_init__(self) -> None:
        if len(self.value) != 1:
            raise AuonError("Char must contain exactly one character")


@dataclass(frozen=True)
class Variant:
    name: str
    payload: Value | None = None


@dataclass(frozen=True)
class Tuple:
    items: list[Value]


@dataclass(frozen=True)
class Struct:
    fields: list[tuple[str, Value]]


@dataclass(frozen=True)
class List:
    items: list[Value]


@dataclass(frozen=True)
class Dict:
    entries: list[tuple[Value, Value]]


Value = Union[Int, Float, String, Char, Variant, Tuple, Struct, List, Dict]


def parse_value(text: str) -> Value:
    parser = _Parser(text)
    value = parser.parse_document()
    parser.skip_ws_and_comments()
    if not parser.eof:
        raise parser.error("unexpected trailing input")
    return value


def loads(text: str) -> Value:
    return parse_value(text)


def load(stream: TextIOBase) -> Value:
    return parse_value(stream.read())


def dump(value: Any, stream: TextIOBase, *, pretty: bool = False) -> None:
    stream.write(dumps(value, pretty=pretty))


def dumps(value: Any, *, pretty: bool = False) -> str:
    return _Emitter(pretty=pretty).emit(encode(value))


def encode(value: Any) -> Value:
    return to_value(value)


def decode(type_hint: Any, text_or_value: str | Value) -> Any:
    value = parse_value(text_or_value) if isinstance(text_or_value, str) else text_or_value
    return from_value(type_hint, value)


def to_value(value: Any) -> Value:
    if isinstance(value, (Int, Float, String, Char, Variant, Tuple, Struct, List, Dict)):
        return value
    if isinstance(value, BaseModel):
        return to_value(value.model_dump())
    if is_dataclass(value) and not isinstance(value, type):
        return to_value(asdict(value))
    if value is None:
        return Variant("null")
    if isinstance(value, bool):
        return Variant("true" if value else "false")
    if isinstance(value, int) and not isinstance(value, bool):
        return Int(value)
    if isinstance(value, float):
        if not (value == value and value not in (float("inf"), float("-inf"))):
            raise AuonError("non-finite floats are not valid AUON")
        return Float(value)
    if isinstance(value, str):
        return String(value)
    if isinstance(value, tuple):
        return Tuple([to_value(item) for item in value])
    if isinstance(value, list):
        return List([to_value(item) for item in value])
    if isinstance(value, dict):
        if all(isinstance(key, str) for key in value):
            return Struct([(key, to_value(item)) for key, item in value.items()])
        return Dict([(to_value(key), to_value(item)) for key, item in value.items()])
    raise AuonError(f"cannot encode value of type {type(value).__name__}")


def from_value(type_hint: Any, value: Value) -> Any:
    if type_hint is Any:
        return _plain(value)
    if isinstance(type_hint, type) and issubclass(type_hint, BaseModel):
        plain = _plain(value)
        if not isinstance(plain, dict):
            raise AuonError("expected struct-like AUON value for Pydantic model")
        return type_hint.model_validate(plain)
    if isinstance(type_hint, type) and is_dataclass(type_hint):
        if not isinstance(value, Struct):
            raise AuonError("expected struct-like AUON value for dataclass")
        data = {name: field_value for name, field_value in value.fields}
        kwargs: dict[str, Any] = {}
        for field in fields(type_hint):
            if field.name in data:
                kwargs[field.name] = from_value(field.type, data[field.name])
            elif field.default is MISSING and field.default_factory is MISSING:
                raise AuonError(f"missing required field `{field.name}`")
        return type_hint(**kwargs)

    origin = get_origin(type_hint)
    args = get_args(type_hint)

    if origin is list:
        if not isinstance(value, List):
            raise AuonError("expected list")
        (item_type,) = args or (Any,)
        return [from_value(item_type, item) for item in value.items]

    if origin is dict:
        if not isinstance(value, Dict):
            raise AuonError("expected dict")
        key_type, value_type = args or (Any, Any)
        return {
            from_value(key_type, key): from_value(value_type, item)
            for key, item in value.entries
        }

    if origin is tuple:
        if not isinstance(value, Tuple):
            raise AuonError("expected tuple")
        if len(args) != len(value.items):
            raise AuonError("tuple arity mismatch")
        return tuple(from_value(arg_type, item) for arg_type, item in zip(args, value.items))

    if origin is Literal:
        plain = _plain(value)
        if plain not in args:
            raise AuonError(f"expected literal {args}, got {plain!r}")
        return plain

    if type_hint is bool:
        if isinstance(value, Variant) and value.payload is None and value.name in {"true", "false"}:
            return value.name == "true"
        raise AuonError("expected bool")

    if type_hint is int:
        if isinstance(value, Int):
            return value.value
        raise AuonError("expected int")

    if type_hint is float:
        if isinstance(value, Float):
            return value.value
        raise AuonError("expected float")

    if type_hint is str:
        if isinstance(value, String):
            return value.value
        if isinstance(value, Char):
            return value.value
        raise AuonError("expected string")

    if type_hint in (Int, Float, String, Char, Variant, Tuple, Struct, List, Dict):
        if isinstance(value, type_hint):
            return value
        raise AuonError(f"expected {type_hint.__name__}")

    if type_hint is dict and isinstance(value, Struct):
        return {name: _plain(item) for name, item in value.fields}

    return _plain(value)


def _plain(value: Value) -> Any:
    if isinstance(value, Int):
        return value.value
    if isinstance(value, Float):
        return value.value
    if isinstance(value, String):
        return value.value
    if isinstance(value, Char):
        return value.value
    if isinstance(value, Variant):
        if value.payload is None and value.name == "true":
            return True
        if value.payload is None and value.name == "false":
            return False
        if value.payload is None and value.name == "null":
            return None
        if value.payload is None:
            return {value.name: None}
        return {value.name: _plain(value.payload)}
    if isinstance(value, Tuple):
        return tuple(_plain(item) for item in value.items)
    if isinstance(value, Struct):
        return {name: _plain(item) for name, item in value.fields}
    if isinstance(value, List):
        return [_plain(item) for item in value.items]
    if isinstance(value, Dict):
        return {_plain(key): _plain(item) for key, item in value.entries}
    raise AuonError(f"unsupported value {value!r}")


class _Emitter:
    def __init__(self, *, pretty: bool) -> None:
        self.pretty = pretty

    def emit(self, value: Value, *, depth: int = 0, top_level: bool = True) -> str:
        if isinstance(value, Int):
            return str(value.value)
        if isinstance(value, Float):
            rendered = str(value.value)
            return rendered if "." in rendered else f"{rendered}.0"
        if isinstance(value, String):
            return '"' + value.value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r") + '"'
        if isinstance(value, Char):
            return "'" + value.value.replace("\\", "\\\\").replace("'", "\\'").replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r") + "'"
        if isinstance(value, Variant):
            if value.payload is None and value.name in {"true", "false", "null"}:
                return value.name
            if value.payload is None:
                return f".{value.name}"
            return f".{value.name}({self.emit(value.payload, depth=depth, top_level=False)})"
        if isinstance(value, Tuple):
            return "(" + self._emit_sequence(value.items, depth=depth, wrapper=True) + ")"
        if isinstance(value, Struct):
            if top_level and value.fields:
                return self._emit_fields(value.fields, depth=depth)
            inner = self._emit_fields(
                value.fields,
                depth=depth + 1 if self.pretty else depth,
                trailing=self.pretty and top_level,
            )
            if self.pretty and value.fields:
                return "(\n" + inner + "\n" + "  " * depth + ")"
            return f"({inner})"
        if isinstance(value, List):
            if top_level and value.items:
                return self._emit_root_list(value.items, depth=depth)
            inner = self._emit_sequence(value.items, depth=depth, wrapper=True)
            return f"[{inner}]"
        if isinstance(value, Dict):
            if top_level and value.entries:
                return self._emit_dict_entries(value.entries, depth=depth)
            inner = self._emit_dict_entries(value.entries, depth=depth + 1 if self.pretty else depth)
            if self.pretty and value.entries:
                return "[\n" + inner + "\n" + "  " * depth + "]"
            return f"[{inner}]"
        raise AuonError(f"unsupported value {value!r}")

    def _emit_sequence(self, items: list[Value], *, depth: int, wrapper: bool) -> str:
        if not items:
            return ""
        if self.pretty:
            lines = [("  " * (depth + 1)) + self.emit(item, depth=depth + 1, top_level=False) for item in items]
            return "\n".join(lines) + "\n" + ("  " * depth)
        return ", ".join(self.emit(item, depth=depth, top_level=False) for item in items)

    def _emit_root_list(self, items: list[Value], *, depth: int) -> str:
        if self.pretty:
            return "".join(("  " * depth) + self.emit(item, depth=depth, top_level=False) + ",\n" for item in items)
        return ", ".join(self.emit(item, depth=depth, top_level=False) for item in items) + ","

    def _emit_fields(self, fields_: list[tuple[str, Value]], *, depth: int, trailing: bool = True) -> str:
        if self.pretty:
            rendered: list[str] = []
            for index, (name, value) in enumerate(fields_):
                suffix = "," if trailing or index + 1 != len(fields_) else ""
                rendered.append(
                    ("  " * depth) + f"{name} = {self.emit(value, depth=depth, top_level=False)}" + suffix
                )
            text = "\n".join(rendered)
            if trailing:
                text += "\n"
            return text
        return ", ".join(f"{name} = {self.emit(value, depth=depth, top_level=False)}" for name, value in fields_)

    def _emit_dict_entries(self, entries: list[tuple[Value, Value]], *, depth: int) -> str:
        if self.pretty:
            return "\n".join(
                ("  " * depth)
                + f"{self.emit(key, depth=depth, top_level=False)} = {self.emit(value, depth=depth, top_level=False)},"
                for key, value in entries
            )
        return ", ".join(
            f"{self.emit(key, depth=depth, top_level=False)} = {self.emit(value, depth=depth, top_level=False)}"
            for key, value in entries
        )


class _Parser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.index = 0

    @property
    def eof(self) -> bool:
        return self.index >= len(self.text)

    def parse_document(self) -> Value:
        self.skip_ws_and_comments()
        if self._lookahead_struct_field():
            return self._parse_root_struct()
        first = self.parse_value()
        self.skip_ws_and_comments()
        if self.eof:
            return first
        if self._peek() == "=":
            return self._parse_root_dict(first)
        if self._peek() == ",":
            return self._parse_root_list(first)
        raise self.error("expected end of input, `,`, or `=`")

    def parse_value(self) -> Value:
        self.skip_ws_and_comments()
        ch = self._peek()
        if ch is None:
            raise self.error("expected AUON value")
        if ch == '"':
            return String(self._parse_string())
        if ch == "'":
            return Char(self._parse_char())
        if ch == ".":
            return self._parse_variant()
        if ch == "(":
            return self._parse_paren()
        if ch == "[":
            return self._parse_bracket()
        if ch == "-" or ch.isdigit():
            return self._parse_int_or_float()
        identifier = self._parse_identifier()
        if identifier in {"true", "false", "null"}:
            return Variant(identifier)
        raise self.error(f"unexpected identifier `{identifier}`")

    def _parse_root_struct(self) -> Struct:
        out: list[tuple[str, Value]] = []
        while True:
            self.skip_ws_and_comments()
            name = self._parse_identifier()
            self.skip_ws_and_comments()
            self._expect("=")
            value = self.parse_value()
            if any(existing == name for existing, _ in out):
                raise self.error(f"duplicate struct field `{name}`")
            out.append((name, value))
            self.skip_ws_and_comments()
            if self._consume(","):
                self.skip_ws_and_comments()
                if self.eof:
                    break
                continue
            break
        return Struct(out)

    def _parse_root_list(self, first: Value) -> List:
        items = [first]
        self._expect(",")
        while True:
            self.skip_ws_and_comments()
            if self.eof:
                break
            items.append(self.parse_value())
            self.skip_ws_and_comments()
            if self._consume(","):
                continue
            break
        return List(items)

    def _parse_root_dict(self, first: Value) -> Dict:
        entries: list[tuple[Value, Value]] = []
        self._expect("=")
        value = self.parse_value()
        entries.append((first, value))
        while True:
            self.skip_ws_and_comments()
            if not self._consume(","):
                break
            self.skip_ws_and_comments()
            if self.eof:
                break
            key = self.parse_value()
            self.skip_ws_and_comments()
            self._expect("=")
            item = self.parse_value()
            if any(existing == key for existing, _ in entries):
                raise self.error("duplicate dict key")
            entries.append((key, item))
        return Dict(entries)

    def _parse_paren(self) -> Value:
        self._expect("(")
        self.skip_ws_and_comments()
        if self._consume(")"):
            return Tuple([])
        if self._lookahead_struct_field():
            out: list[tuple[str, Value]] = []
            while True:
                self.skip_ws_and_comments()
                name = self._parse_identifier()
                self.skip_ws_and_comments()
                self._expect("=")
                value = self.parse_value()
                if any(existing == name for existing, _ in out):
                    raise self.error(f"duplicate struct field `{name}`")
                out.append((name, value))
                self.skip_ws_and_comments()
                if self._consume(","):
                    self.skip_ws_and_comments()
                    if self._consume(")"):
                        break
                    continue
                self._expect(")")
                break
            return Struct(out)
        items = []
        while True:
            items.append(self.parse_value())
            self.skip_ws_and_comments()
            if self._consume(","):
                self.skip_ws_and_comments()
                if self._consume(")"):
                    break
                continue
            self._expect(")")
            break
        return Tuple(items)

    def _parse_bracket(self) -> Value:
        self._expect("[")
        self.skip_ws_and_comments()
        if self._consume("]"):
            return List([])
        first = self.parse_value()
        self.skip_ws_and_comments()
        if self._consume("="):
            entries = [(first, self.parse_value())]
            while True:
                self.skip_ws_and_comments()
                if self._consume(","):
                    self.skip_ws_and_comments()
                    if self._consume("]"):
                        break
                    key = self.parse_value()
                    self.skip_ws_and_comments()
                    self._expect("=")
                    item = self.parse_value()
                    if any(existing == key for existing, _ in entries):
                        raise self.error("duplicate dict key")
                    entries.append((key, item))
                    continue
                self._expect("]")
                break
            return Dict(entries)
        items = [first]
        while True:
            self.skip_ws_and_comments()
            if self._consume(","):
                self.skip_ws_and_comments()
                if self._consume("]"):
                    break
                items.append(self.parse_value())
                continue
            self._expect("]")
            break
        return List(items)

    def _parse_variant(self) -> Variant:
        self._expect(".")
        name = self._parse_identifier()
        self.skip_ws_and_comments()
        if self._consume("("):
            payload = self.parse_value()
            self.skip_ws_and_comments()
            self._expect(")")
            return Variant(name, payload)
        return Variant(name)

    def _parse_int_or_float(self) -> Value:
        start = self.index
        if self._consume("-") and not (self._peek() and self._peek().isdigit()):
            raise self.error("expected digit after `-`")
        while (ch := self._peek()) is not None and (ch.isdigit() or ch == "_"):
            self.index += 1
        is_float = False
        if self._peek() == "." and self._peek(1) and self._peek(1).isdigit():
            is_float = True
            self.index += 1
            while (ch := self._peek()) is not None and (ch.isdigit() or ch == "_"):
                self.index += 1
        raw = self.text[start:self.index].replace("_", "")
        try:
            return Float(float(raw)) if is_float else Int(int(raw))
        except ValueError as exc:
            kind = "float" if is_float else "int"
            raise self.error(f"invalid {kind} literal `{raw}`") from exc

    def _parse_string(self) -> str:
        self._expect('"')
        out: list[str] = []
        while True:
            ch = self._next()
            if ch is None:
                raise self.error("unterminated string")
            if ch == '"':
                return "".join(out)
            if ch == "\\":
                out.append(self._parse_escape())
                continue
            if ch == "$" and self._peek() == "(":
                raise self.error("string interpolation is not valid AUON")
            out.append(ch)

    def _parse_char(self) -> str:
        self._expect("'")
        ch = self._next()
        if ch is None:
            raise self.error("unterminated char")
        if ch == "\\":
            ch = self._parse_escape()
        self._expect("'")
        return ch

    def _parse_escape(self) -> str:
        ch = self._next()
        mapping = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\", '"': '"', "'": "'"}
        if ch not in mapping:
            raise self.error(f"unsupported escape `\\{ch}`")
        return mapping[ch]

    def _parse_identifier(self) -> str:
        ch = self._peek()
        if ch is None or not (ch == "_" or ch.isalpha()):
            raise self.error("expected identifier")
        out = [self._next()]
        while (ch := self._peek()) is not None and (ch == "_" or ch.isalnum()):
            out.append(self._next())
        return "".join(out)

    def _lookahead_struct_field(self) -> bool:
        saved = self.index
        try:
            self.skip_ws_and_comments()
            ch = self._peek()
            if ch is None or not (ch == "_" or ch.isalpha()):
                return False
            name = self._parse_identifier()
            self.skip_ws_and_comments()
            return self._peek() == "=" and name not in {"true", "false", "null"}
        finally:
            self.index = saved

    def skip_ws_and_comments(self) -> None:
        while True:
            while (ch := self._peek()) is not None and ch.isspace():
                self.index += 1
            if self._peek() == "/" and self._peek(1) == "/":
                self.index += 2
                while (ch := self._peek()) is not None and ch != "\n":
                    self.index += 1
                continue
            if self._peek() == "/" and self._peek(1) == "*":
                self.index += 2
                while True:
                    if self._peek() is None:
                        raise self.error("unterminated block comment")
                    if self._peek() == "*" and self._peek(1) == "/":
                        self.index += 2
                        break
                    self.index += 1
                continue
            break

    def error(self, message: str) -> AuonError:
        return AuonError(message)

    def _expect(self, token: str) -> None:
        if not self._consume(token):
            raise self.error(f"expected `{token}`")

    def _consume(self, token: str) -> bool:
        if self.text.startswith(token, self.index):
            self.index += len(token)
            return True
        return False

    def _peek(self, offset: int = 0) -> str | None:
        index = self.index + offset
        return self.text[index] if index < len(self.text) else None

    def _next(self) -> str | None:
        ch = self._peek()
        if ch is not None:
            self.index += 1
        return ch
