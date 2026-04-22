# auon-py

Python support for AUON (Aura Object Notation).

This package provides:

- AUON parser into public DOM values
- AUON serializer for DOM values and plain Python objects
- typed decoding for Pydantic v2, dataclasses, and straightforward typing hints

## API

- `parse_value`, `loads`, `load`
- `dumps`, `dump`
- `to_value`, `encode`
- `from_value`, `decode`

Public DOM values:

- `Int`
- `Float`
- `String`
- `Char`
- `Variant`
- `Tuple`
- `Struct`
- `List`
- `Dict`
