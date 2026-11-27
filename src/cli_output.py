"""CLI output that survives narrow console encodings (e.g. Windows CP949 pipes).

JSON goes out with ensure_ascii=False so Korean stays readable; only characters the stream
cannot encode (e.g. '—' in CP949) become JSON \\uXXXX escapes, so json.loads restores every
character exactly. Human-readable text uses backslash escapes for the same characters.
"""

import json
import sys


def _encoding(stream):
    return getattr(stream, "encoding", None)  # StringIO (tests) has none: no constraint


def _encodable(char, encoding):
    try:
        char.encode(encoding)
        return True
    except UnicodeEncodeError:
        return False


def _json_escape(char):
    code = ord(char)
    if code <= 0xFFFF:
        return f"\\u{code:04x}"
    code -= 0x10000
    return f"\\u{0xD800 + (code >> 10):04x}\\u{0xDC00 + (code & 0x3FF):04x}"


# @feature F-D01 cli-output-encoding
def encode_safe_json(obj, encoding, **kwargs):
    """json.dumps(ensure_ascii=False) with only unencodable characters escaped.

    Non-ASCII characters only occur inside JSON strings, where \\uXXXX is a valid escape.
    """
    text = json.dumps(obj, ensure_ascii=False, **kwargs)
    if not encoding:
        return text
    try:
        text.encode(encoding)
        return text
    except UnicodeEncodeError:
        return "".join(c if _encodable(c, encoding) else _json_escape(c) for c in text)


# @feature F-D01 cli-output-encoding
def emit_json(obj, stream=None, **kwargs):
    stream = stream or sys.stdout
    print(encode_safe_json(obj, _encoding(stream), **kwargs), file=stream)


# @feature F-D01 cli-output-encoding
def emit_text(text, stream=None):
    stream = stream or sys.stderr
    encoding = _encoding(stream)
    if encoding:
        text = text.encode(encoding, "backslashreplace").decode(encoding)
    print(text, file=stream)
