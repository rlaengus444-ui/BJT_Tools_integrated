"""Portable fingerprint shared by validation and the optional native backends."""
import hashlib
import json
from types import CodeType


def _code_signature(code):
    """Portable code fingerprint, independent of marshal string interning."""
    def constant(value):
        if isinstance(value, CodeType): return ('code', _code_signature(value))
        if isinstance(value, tuple): return ('tuple', [constant(v) for v in value])
        if isinstance(value, frozenset): return ('frozenset', sorted((constant(v) for v in value), key=repr))
        if isinstance(value, bytes): return ('bytes', value.hex())
        if isinstance(value, float): return ('float', value.hex())
        return (type(value).__name__, repr(value))
    information = (code.co_code.hex(), [constant(v) for v in code.co_consts], code.co_names,
                   code.co_varnames, code.co_freevars, code.co_cellvars, code.co_argcount,
                   code.co_posonlyargcount, code.co_kwonlyargcount, code.co_flags,
                   code.co_exceptiontable.hex())
    return hashlib.sha256(json.dumps(information, ensure_ascii=True).encode()).hexdigest()
