"""A small C syntax tree and its printer, for ir2c's generated sources.

It covers the C subset generated code needs: file-scope variables, functions,
designated initializers, compound literals, a few statements, plus the
preprocessor lines and comments a source file carries. The printer writes the
repository's style (4-space indent, attached braces, 100 columns) and adds only
the parentheses precedence requires, so its output needs no formatter.

Nodes check their own spelling (identifiers, literals) when they are built, so
a bad name fails in the generator, not in the C compiler.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

COLUMNS = 100
INDENT = "    "

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_KEYWORDS = frozenset(
    "auto break case char const continue default do double else enum extern float for goto "
    "if inline int long register restrict return short signed sizeof static struct switch "
    "typedef union unsigned void volatile while _Bool _Static_assert".split()
)


def _check_identifier(name: str, keyword_ok: bool = False) -> None:
    if not _IDENTIFIER.match(name) or (name in _KEYWORDS and not keyword_ok):
        raise ValueError(f"not a C identifier: {name!r}")


# --- types -------------------------------------------------------------------


@dataclass(frozen=True)
class Type:
    """A named type with an optional const and pointer depth; const binds to the
    named type (``const float *``)."""

    name: str
    const: bool = False
    pointers: int = 0

    def __post_init__(self) -> None:
        _check_identifier(self.name, keyword_ok=True)  # float, void, ...


# --- expressions -------------------------------------------------------------


class Expr:
    """Base of every expression node."""


@dataclass(frozen=True)
class Id(Expr):
    name: str

    def __post_init__(self) -> None:
        _check_identifier(self.name)


_INT_SUFFIXES = ("", "u", "ull")


@dataclass(frozen=True)
class Int(Expr):
    """An integer constant; ``u`` keeps a count unsigned next to ``size_t``, ``ull``
    carries a 64-bit value."""

    value: int
    suffix: str = ""

    def __post_init__(self) -> None:
        if self.suffix not in _INT_SUFFIXES:
            raise ValueError(f"integer suffix must be one of {_INT_SUFFIXES}: {self.suffix!r}")
        if self.suffix and self.value < 0:
            raise ValueError(f"an unsigned literal cannot be negative: {self.value}")


@dataclass(frozen=True)
class Float(Expr):
    """A float32 constant, printed as the shortest literal that reads back as the
    same float32; non-finite values have no C literal and are refused."""

    value: float

    def __post_init__(self) -> None:
        if not np.isfinite(np.float32(self.value)):
            raise ValueError(f"no C literal for the non-finite float {self.value!r}")


@dataclass(frozen=True)
class Str(Expr):
    """A string literal of printable ASCII and newlines (printed as ``\\n``)."""

    value: str

    def __post_init__(self) -> None:
        if not all(" " <= ch <= "~" or ch == "\n" for ch in self.value):
            raise ValueError(f"string literal must be printable ASCII: {self.value!r}")


@dataclass(frozen=True)
class Call(Expr):
    """A function or function-like macro call."""

    func: str
    args: tuple[Expr, ...] = ()

    def __post_init__(self) -> None:
        _check_identifier(self.func)


@dataclass(frozen=True)
class Unary(Expr):
    """A prefix operator: ``&``, ``*``, ``-``, ``!`` or ``++``."""

    op: str
    operand: Expr


@dataclass(frozen=True)
class Binary(Expr):
    op: str
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Assign(Expr):
    target: Expr
    value: Expr


@dataclass(frozen=True)
class Member(Expr):
    base: Expr
    field: str
    arrow: bool = False

    def __post_init__(self) -> None:
        _check_identifier(self.field)


@dataclass(frozen=True)
class Index(Expr):
    base: Expr
    index: Expr


@dataclass(frozen=True)
class Cast(Expr):
    type: Type
    operand: Expr


@dataclass(frozen=True)
class SizeOf(Expr):
    type: Type


@dataclass(frozen=True)
class Designated:
    """One ``.field = value`` item; ``field`` may be a path (``weightInit.key``)."""

    field: str
    value: Expr

    def __post_init__(self) -> None:
        for part in self.field.split("."):
            _check_identifier(part)


@dataclass(frozen=True)
class Init(Expr):
    """A brace initializer: plain values, designated items, or nested lists."""

    items: tuple[Expr | Designated, ...]


@dataclass(frozen=True)
class CompoundLiteral(Expr):
    type: Type
    init: Init


# --- statements and file-scope items ------------------------------------------


@dataclass(frozen=True)
class Var:
    """A variable at file or block scope; ``dims`` make it an array."""

    type: Type
    name: str
    init: Expr | None = None
    dims: tuple[Expr, ...] = ()
    static: bool = False

    def __post_init__(self) -> None:
        _check_identifier(self.name)


@dataclass(frozen=True)
class ExprStmt:
    expr: Expr


@dataclass(frozen=True)
class Return:
    value: Expr | None = None


@dataclass(frozen=True)
class If:
    cond: Expr
    then: tuple[Stmt, ...]
    orelse: tuple[Stmt, ...] = ()


@dataclass(frozen=True)
class For:
    init: Var
    cond: Expr
    step: Expr
    body: tuple[Stmt, ...]


@dataclass(frozen=True)
class Comment:
    """A block comment; newlines in ``text`` become separate comment lines."""

    text: str

    def __post_init__(self) -> None:
        if "*/" in self.text:
            raise ValueError(f"comment text must not contain '*/': {self.text!r}")


@dataclass(frozen=True)
class Param:
    """A function parameter or a struct field; ``dims`` make a field an array."""

    type: Type
    name: str
    dims: tuple[Expr, ...] = ()

    def __post_init__(self) -> None:
        _check_identifier(self.name)


@dataclass(frozen=True)
class Function:
    """A definition, or a prototype when ``body`` is None."""

    ret: Type
    name: str
    params: tuple[Param, ...]
    body: tuple[Stmt, ...] | None = None
    static: bool = False

    def __post_init__(self) -> None:
        _check_identifier(self.name)
        if any(p.dims for p in self.params):
            raise ValueError(f"{self.name}: an array parameter decays; give it a pointer type")


@dataclass(frozen=True)
class Struct:
    """``typedef struct name { fields } name_t;``"""

    name: str
    fields: tuple[Param, ...]

    def __post_init__(self) -> None:
        _check_identifier(self.name)


@dataclass(frozen=True)
class Include:
    path: str
    system: bool = False


@dataclass(frozen=True)
class Define:
    name: str
    value: Expr

    def __post_init__(self) -> None:
        _check_identifier(self.name)


@dataclass(frozen=True)
class Guard:
    """An include guard around a header's items."""

    name: str
    items: tuple[Item, ...]

    def __post_init__(self) -> None:
        _check_identifier(self.name)


Stmt = Var | ExprStmt | Return | If | For | Comment
Item = Include | Define | Comment | Var | Function | Struct | Guard


@dataclass(frozen=True)
class File:
    items: tuple[Item, ...]


# --- printer -------------------------------------------------------------------

# Higher binds tighter; a child that binds looser than its parent gets parentheses.
_POSTFIX, _PREFIX, _ASSIGN = 15, 14, 2
_BINARY = {"*": 13, "/": 13, "%": 13, "+": 12, "-": 12, "<": 10, ">": 10, "<=": 10,
           ">=": 10, "==": 9, "!=": 9, "&&": 5, "||": 4}


def _precedence(e: Expr) -> int:
    match e:
        case Binary(op=op):
            return _BINARY[op]
        case Unary() | Cast():
            return _PREFIX
        case Assign():
            return _ASSIGN
        case _:
            return _POSTFIX


def _type(t: Type) -> str:
    text = f"const {t.name}" if t.const else t.name
    return f"{text} {'*' * t.pointers}" if t.pointers else text


def _declarator(t: Type, name: str) -> str:
    """``float *name``: the stars sit on the name, as clang-format puts them."""
    return f"{_type(t)}{name}" if t.pointers else f"{_type(t)} {name}"


def _float(value: float) -> str:
    text = str(np.float32(value))  # numpy prints the shortest digits that read back exactly
    if "." not in text and "e" not in text:
        text += ".0"
    return text + "f"


def _str(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return '"' + escaped + '"'


def _wrap(child: Expr, parent_precedence: int, tighter: bool = False) -> str:
    """Parenthesize ``child`` when it binds looser than its parent (or not tighter,
    for the right operand of a left-associative operator)."""
    p = _precedence(child)
    needs = p <= parent_precedence if tighter else p < parent_precedence
    return f"({flat(child)})" if needs else flat(child)


def flat(e: Expr | Designated) -> str:
    """The expression on one line."""
    match e:
        case Id(name):
            return name
        case Int(value, suffix):
            return f"{value}{suffix}"
        case Float(value):
            return _float(value)
        case Str(value):
            return _str(value)
        case Call(func, args):
            return f"{func}({', '.join(flat(a) for a in args)})"
        case Unary(op, operand):
            text = _wrap(operand, _PREFIX)
            # '-' before '-1' would read as '--', C's decrement
            return op + (f"({text})" if text.startswith(op[-1]) else text)
        case Binary(op, left, right):
            p = _BINARY[op]
            return f"{_wrap(left, p)} {op} {_wrap(right, p, tighter=True)}"
        case Assign(target, value):
            return f"{flat(target)} = {flat(value)}"
        case Member(base, field, arrow):
            return f"{_wrap(base, _POSTFIX)}{'->' if arrow else '.'}{field}"
        case Index(base, index):
            return f"{_wrap(base, _POSTFIX)}[{flat(index)}]"
        case Cast(t, operand):
            return f"({_type(t)}){_wrap(operand, _PREFIX)}"
        case SizeOf(t):
            return f"sizeof({_type(t)})"
        case Designated(field, value):
            return f".{field} = {flat(value)}"
        case Init(items):
            return "{" + ", ".join(flat(i) for i in items) + "}"
        case CompoundLiteral(t, init):
            return f"({_type(t)}){flat(init)}"
    raise TypeError(f"not an expression node: {e!r}")


def _expr(e: Expr | Designated, indent: str, column: int, tail: int) -> str:
    """The expression starting at ``column`` and followed by ``tail`` characters on
    its last line; broken over lines only when one line would pass COLUMNS."""
    one_line = flat(e)
    if column + len(one_line) + tail <= COLUMNS:
        return one_line
    inner = indent + INDENT
    match e:
        case Call(func, args) if args:
            # break after the parenthesis; arguments that fit a line fill the lines,
            # otherwise each argument gets its own
            flats = [flat(a) for a in args]
            if all(len(inner) + len(f) + 1 + tail <= COLUMNS for f in flats):
                texts = [f + "," for f in flats[:-1]] + [flats[-1] + ")"]
                lines = _fill(texts, COLUMNS - len(inner) - tail)
                return f"{func}(\n" + "\n".join(inner + line for line in lines)
            lines = [_expr(a, inner, len(inner), 1) for a in args]
            return f"{func}(\n" + ",\n".join(inner + line for line in lines) + ")"
        case Binary(op, _, _) if op in ("&&", "||"):
            return _broken_logical(e, op, inner, column, tail)
        case Unary(op, operand) if _precedence(operand) >= _PREFIX:
            if flat(operand).startswith(op[-1]):  # parenthesized as in flat
                return f"{op}(" + _expr(operand, indent, column + len(op) + 1, tail + 1) + ")"
            return op + _expr(operand, indent, column + len(op), tail)
        case Assign(target, value):
            head = f"{flat(target)} = "
            return head + _expr(value, indent, column + len(head), tail)
        case Designated(field, value):
            head = f".{field} = "
            return head + _expr(value, indent, column + len(head), tail)
        case CompoundLiteral(t, init):
            return f"({_type(t)})" + _broken_init(init, indent)
        case Init():
            return _broken_init(e, indent)
    return one_line  # nothing to break at; the line stays long


def _broken_logical(e: Binary, op: str, inner: str, column: int, tail: int) -> str:
    """A chain ``a op b op c`` filling its lines, each broken after an ``op``."""
    operands = []
    while isinstance(e, Binary) and e.op == op:  # left-associative: the chain grows leftwards
        operands.append(e.right)
        e = e.left
    operands.append(e)
    operands.reverse()
    p = _BINARY[op]
    texts = [_wrap(operands[0], p)] + [_wrap(o, p, tighter=True) for o in operands[1:]]
    pieces = [t + f" {op}" for t in texts[:-1]] + [texts[-1]]
    lines, start = [pieces[0]], column
    for i, piece in enumerate(pieces[1:], 1):
        end = tail if i == len(pieces) - 1 else 0
        if start + len(lines[-1]) + 1 + len(piece) + end <= COLUMNS:
            lines[-1] += " " + piece
        else:
            lines.append(piece)
            start = len(inner)
    return f"\n{inner}".join(lines)


def _broken_init(init: Init, indent: str) -> str:
    """Scalars fill each line; anything else gets a line of its own."""
    inner = indent + INDENT
    if all(isinstance(i, (Int, Float, Id)) for i in init.items):
        lines = _fill([flat(i) + "," for i in init.items], COLUMNS - len(inner))
    else:
        lines = [_expr(i, inner, len(inner), 1) + "," for i in init.items]
    return "{\n" + "".join(f"{inner}{line}\n" for line in lines) + indent + "}"


def _fill(texts: list[str], width: int) -> list[str]:
    """``texts`` packed greedily into lines of at most ``width`` characters."""
    lines = [texts[0]]
    for text in texts[1:]:
        if len(lines[-1]) + 1 + len(text) <= width:
            lines[-1] += " " + text
        else:
            lines.append(text)
    return lines


def _comment(text: str, indent: str) -> list[str]:
    first, *rest = text.split("\n")
    lines = [f"{indent}/* {first}"] + [f"{indent} * {line}" for line in rest]
    lines[-1] += " */"
    return lines


def _dims(dims: tuple[Expr, ...]) -> str:
    return "".join(f"[{flat(d)}]" for d in dims)


def _var(v: Var, indent: str) -> list[str]:
    head = indent + ("static " if v.static else "") + _declarator(v.type, v.name) + _dims(v.dims)
    if v.init is None:
        return [head + ";"]
    one_line, inner = flat(v.init), indent + INDENT
    too_long = len(head) + 3 + len(one_line) + 1 > COLUMNS
    if too_long and not isinstance(v.init, Init) and len(inner) + len(one_line) + 1 <= COLUMNS:
        return [head + " =", inner + one_line + ";"]  # clang-format's first choice: break after =
    head += " = "
    return [head + _expr(v.init, indent, len(head), 1) + ";"]


def _block(body: tuple[Stmt, ...], indent: str) -> list[str]:
    return [line for s in body for line in _stmt(s, indent)]


def _stmt(s: Stmt, indent: str) -> list[str]:
    inner = indent + INDENT
    match s:
        case Var():
            return _var(s, indent)
        case ExprStmt(e):
            return [indent + _expr(e, indent, len(indent), 1) + ";"]
        case Return(None):
            return [indent + "return;"]
        case Return(value):
            head = indent + "return "
            return [head + _expr(value, indent, len(head), 1) + ";"]
        case If(cond, then, orelse):
            head = f"{indent}if ("
            lines = [head + _expr(cond, indent, len(head), 3) + ") {", *_block(then, inner)]
            if orelse:
                lines += [f"{indent}}} else {{", *_block(orelse, inner)]
            return lines + [indent + "}"]
        case For(init, cond, step, body):
            head = _var(init, "")[0]
            return [f"{indent}for ({head} {flat(cond)}; {flat(step)}) {{",
                    *_block(body, inner), indent + "}"]
        case Comment(text):
            return _comment(text, indent)
    raise TypeError(f"not a statement node: {s!r}")


def _signature(f: Function) -> str:
    head = ("static " if f.static else "") + _declarator(f.ret, f.name) + "("
    params = [_declarator(p.type, p.name) for p in f.params] or ["void"]
    pieces = [p + "," for p in params[:-1]] + [params[-1] + ")"]
    # parameters fill lines aligned after the parenthesis, as clang-format does;
    # 2 columns stay free for the " {" or ";" that follows
    lines = [head + pieces[0]]
    for piece in pieces[1:]:
        if len(lines[-1]) + 1 + len(piece) + 2 <= COLUMNS:
            lines[-1] += " " + piece
        else:
            lines.append(" " * len(head) + piece)
    return "\n".join(lines)


def _item(item: Item) -> list[str]:
    match item:
        case Include(path, system):
            return [f"#include <{path}>" if system else f'#include "{path}"']
        case Define(name, value):
            return [f"#define {name} {flat(value)}"]
        case Comment(text):
            return _comment(text, "")
        case Var():
            return _var(item, "")
        case Function(body=None):
            return [_signature(item) + ";"]
        case Function(body=body):
            return [_signature(item) + " {", *_block(body, INDENT), "}"]
        case Struct(name, fields):
            members = [f"{INDENT}{_declarator(p.type, p.name)}{_dims(p.dims)};" for p in fields]
            return [f"typedef struct {name} {{", *members, f"}} {name}_t;"]
        case Guard(name, items):
            return [f"#ifndef {name}", f"#define {name}", "", *_items(items), "",
                    f"#endif /* {name} */"]
    raise TypeError(f"not a file-scope node: {item!r}")


def _items(items: tuple[Item, ...]) -> list[str]:
    """Items separated by blank lines, except that runs of includes, defines and
    one-line declarations stay together and a comment sticks to what follows."""
    lines: list[str] = []
    previous_kind, previous_item = "", None
    for item in items:
        # a wrapped initializer or signature comes back as one string with newlines in it;
        # count its real lines, or a wrapped array would join a run of one-liners
        text = "\n".join(_item(item)).split("\n")
        kind = type(item).__name__ if len(text) == 1 and not isinstance(item, Comment) else ""
        if isinstance(item, Include) and item.system:
            kind = "system include"  # a block of its own, as clang-format sorts per block
        same_run = kind != "" and kind == previous_kind
        if lines and not same_run and not isinstance(previous_item, Comment):
            lines.append("")
        lines += text
        previous_kind, previous_item = kind, item
    return lines


def render(file: File) -> str:
    """The file's C source text, ending in a newline."""
    return "\n".join(_items(file.items)) + "\n"
