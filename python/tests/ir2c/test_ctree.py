"""The C syntax tree's printer: exact float literals, parentheses, spelling checks, line width."""

import re
from fractions import Fraction

import numpy as np
import pytest

from odt.ir2c import ctree as c

F32 = np.finfo(np.float32)
EDGES = [0.0, -0.0, 1.0, 3.0, 0.1, 1e-4, -2.5e-7, F32.max, F32.tiny, F32.smallest_subnormal]


def _reads_back_exactly(literal: str, x: np.float32) -> bool:
    """True iff the decimal rounds to x under round-to-nearest-even, the rounding a C
    compiler applies to a float constant: it is nearer to x than to either float32
    neighbour, or exactly halfway and x is the even one."""
    decimal, exact = Fraction(literal.removesuffix("f")), Fraction(float(x))
    lo = Fraction(float(np.nextafter(x, np.float32(-np.inf))))
    hi = 2 * exact - lo if x == F32.max else Fraction(float(np.nextafter(x, np.float32(np.inf))))
    distance, nearest_other = abs(decimal - exact), min(abs(decimal - lo), abs(decimal - hi))
    even = int(np.array(x, np.float32).view(np.uint32)) % 2 == 0
    return distance < nearest_other or (distance == nearest_other and even)


def test_float_literals_read_back_as_the_same_float32() -> None:
    rng = np.random.default_rng(0)
    scales = 10.0 ** rng.integers(-30, 30, 3000)
    values = np.concatenate([
        np.array(EDGES, np.float32),
        (rng.standard_normal(3000) * scales).astype(np.float32),
    ])
    for x in values:
        literal = c.flat(c.Float(float(x)))
        # a C floating constant needs a '.' or an exponent before its 'f' suffix
        assert literal.endswith("f") and ("." in literal or "e" in literal), literal
        assert _reads_back_exactly(literal, x), (literal, x)
    assert c.flat(c.Float(-0.0)) == "-0.0f"


def test_parentheses_appear_only_where_precedence_needs_them() -> None:
    a, b, d = c.Id("a"), c.Id("b"), c.Id("d")
    assert c.flat(c.Binary("*", c.Binary("+", a, b), d)) == "(a + b) * d"
    assert c.flat(c.Binary("+", a, c.Binary("*", b, d))) == "a + b * d"
    assert c.flat(c.Binary("-", c.Binary("-", a, b), d)) == "a - b - d"
    assert c.flat(c.Binary("-", a, c.Binary("-", b, d))) == "a - (b - d)"
    cast = c.Cast(c.Type("float", const=True, pointers=1), a)
    assert c.flat(c.Member(cast, "data", arrow=True)) == "((const float *)a)->data"
    config = c.CompoundLiteral(c.Type("cfg_t"), c.Init((c.Designated("w.key", c.Id("k")),)))
    assert c.flat(c.Unary("&", config)) == "&(cfg_t){.w.key = k}"


@pytest.mark.parametrize(
    "make",
    [
        lambda: c.Id("int"),
        lambda: c.Id("1x"),
        lambda: c.Var(c.Type("float"), "a.b"),
        lambda: c.Designated("a-b", c.Int(1)),
        lambda: c.Comment("a */ b"),
        lambda: c.Str('a\tb'),
        lambda: c.Float(float("nan")),
        lambda: c.Float(float("inf")),
    ],
)
def test_nodes_refuse_what_c_cannot_spell(make) -> None:
    with pytest.raises(ValueError):
        make()


def test_long_code_breaks_within_the_column_limit() -> None:
    config = c.CompoundLiteral(
        c.Type("config_t"),
        c.Init(tuple(c.Designated(f"field{i}", c.Int(i)) for i in range(20))),
    )
    many_args = c.Call("someFactory", tuple(c.Id(f"argumentNumber{i}") for i in range(12)))
    body = (c.ExprStmt(c.Call("outer", (c.Unary("&", config), many_args))),)
    params = tuple(c.Param(c.Type("parameterType_t"), f"parameter{i}") for i in range(8))
    data = c.Init(tuple(c.Float(i / 7) for i in range(500)))
    text = c.render(c.File((
        c.Var(c.Type("float", const=True), "g_data", data, (c.Int(500),), static=True),
        c.Function(c.Type("void"), "f", params, body),
    )))
    assert max(len(line) for line in text.splitlines()) <= c.COLUMNS
    data_part = text.split("void f(")[0]
    assert len(re.findall(r"[0-9]f\b", data_part)) == 500  # no value lost in the wrapping


def _array(name: str, n: int) -> c.Var:
    values = c.Init(tuple(c.Float(0.5) for _ in range(n)))
    return c.Var(c.Type("float", const=True), name, values, (c.Int(n),), static=True)


def test_blank_line_between_wrapped_arrays() -> None:
    text = c.render(c.File((
        c.Var(c.Type("int"), "x", static=True),
        c.Var(c.Type("int"), "y", static=True),
        _array("a", 20),
        _array("c", 2),
        _array("b", 20),
        c.Comment("w: [20]"),
        _array("w", 20),
        c.Comment("d: [2]"),
        _array("d", 2),
    )))
    blocks = text.rstrip("\n").split("\n\n")
    # one-line declarations stay a run; a wrapped item stands apart from its neighbours,
    # and a comment stays directly above the item it describes
    assert blocks[0] == "static int x;\nstatic int y;"
    assert [b.split("\n")[0] for b in blocks[1:]] == [
        "static const float a[20] = {",
        "static const float c[2] = {0.5f, 0.5f};",
        "static const float b[20] = {",
        "/* w: [20] */",
        "/* d: [2] */",
    ]
    assert blocks[4].split("\n")[1] == "static const float w[20] = {"
    assert blocks[5] == "/* d: [2] */\nstatic const float d[2] = {0.5f, 0.5f};"


_CONST_TENSOR = c.Type("tensor_t", const=True, pointers=1)
_PREDICT_PARAMS = (c.Param(c.Type("model_t", pointers=1), "model"), c.Param(_CONST_TENSOR, "item"))


def test_header_renders_every_file_scope_construct() -> None:
    i32 = c.Type("int32_t")
    header = c.File((c.Guard("GEN_H", (
        c.Include("stdint.h", system=True),
        c.Include("Tensor.h"),
        c.Define("GEN_NUM_CLASSES", c.Int(6)),
        c.Comment("One dataset split.\nBorrowed until genFree."),
        c.Struct("genData", (
            c.Param(c.Type("dataset_t", const=True, pointers=1), "train"),
            c.Param(i32, "count"),
        )),
        c.Function(i32, "genPredict", _PREDICT_PARAMS),
        c.Function(c.Type("void"), "genFree", ()),
    )),))
    assert c.render(header) == """\
#ifndef GEN_H
#define GEN_H

#include <stdint.h>

#include "Tensor.h"

#define GEN_NUM_CLASSES 6

/* One dataset split.
 * Borrowed until genFree. */
typedef struct genData {
    const dataset_t *train;
    int32_t count;
} genData_t;

int32_t genPredict(model_t *model, const tensor_t *item);
void genFree(void);

#endif /* GEN_H */
"""


def test_source_renders_every_statement_and_expression() -> None:
    i32, scores = c.Type("int32_t"), c.Id("scores")
    config = c.CompoundLiteral(c.Type("cfg_t"), c.Init((
        c.Designated("rate", c.Float(0.1)),
        c.Designated("w.key", c.Unary("&", c.Id("key"))),
    )))
    better = c.Binary(">", c.Index(scores, c.Id("k")), c.Index(scores, c.Id("best")))
    body = (
        c.Comment("the first maximum wins"),
        c.Var(i32, "best", c.Int(0)),
        c.Var(c.Type("float", const=True, pointers=1), "scores",
              c.Cast(c.Type("float", pointers=1), c.Member(c.Id("item"), "data", arrow=True))),
        c.Var(c.Type("cfg_t", const=True), "cfg", config),
        c.For(c.Var(i32, "k", c.Int(1)), c.Binary("<", c.Id("k"), c.Id("GEN_NUM_CLASSES")),
              c.Unary("++", c.Id("k")), (
            c.If(better,
                 (c.ExprStmt(c.Assign(c.Id("best"), c.Id("k"))),),
                 (c.ExprStmt(c.Call("note", (c.Str('say "hi"'), c.Unary("-", c.Int(1))))),)),
        )),
        c.If(c.Unary("!", c.Id("model")), (c.Return(),)),
        c.Return(c.Id("best")),
    )
    bias = c.Init((c.Float(1.0), c.Float(-0.25)))
    source = c.File((
        c.Define("SOURCE_FILE", c.Str("gen")),
        c.Include("gen.h"),
        c.Var(c.Type("float", const=True), "g_bias", bias, (c.Int(2),), static=True),
        c.Function(i32, "genPredict", _PREDICT_PARAMS, body),
    ))
    assert c.render(source) == """\
#define SOURCE_FILE "gen"

#include "gen.h"

static const float g_bias[2] = {1.0f, -0.25f};

int32_t genPredict(model_t *model, const tensor_t *item) {
    /* the first maximum wins */
    int32_t best = 0;
    const float *scores = (float *)item->data;
    const cfg_t cfg = (cfg_t){.rate = 0.1f, .w.key = &key};
    for (int32_t k = 1; k < GEN_NUM_CLASSES; ++k) {
        if (scores[k] > scores[best]) {
            best = k;
        } else {
            note("say \\"hi\\"", -1);
        }
    }
    if (!model) {
        return;
    }
    return best;
}
"""


def test_prefix_operator_never_fuses_with_its_operand() -> None:
    # '--' is C's decrement and '&&' a different operator, so an operand that starts with
    # the operator's character gets parentheses
    x = c.Id("x")
    assert c.flat(c.Unary("-", c.Float(-1.0))) == "-(-1.0f)"
    assert c.flat(c.Unary("-", c.Unary("-", x))) == "-(-x)"
    assert c.flat(c.Unary("&", c.Unary("&", x))) == "&(&x)"
    # the same holds when the operand is too long for one line and wraps
    call = c.Call("someVeryLongFunctionName", tuple(c.Id(f"argumentNumber{i}") for i in range(8)))
    text = c.render(c.File((c.Function(c.Type("void"), "f", (), (
        c.ExprStmt(c.Unary("-", c.Unary("-", call))),
    )),)))
    assert "    -(-someVeryLongFunctionName(\n" in text and text.endswith("argumentNumber7));\n}\n")


def test_sized_literals_struct_arrays_and_sizeof() -> None:
    # recipe constants are unsigned (no sign-compare against size_t), a seed may need 64 bits
    assert c.flat(c.Int(20, "u")) == "20u"
    assert c.flat(c.Int(2**40, "ull")) == "1099511627776ull"
    assert c.flat(c.Str('say "hi"\n')) == '"say \\"hi\\"\\n"'
    assert c.flat(c.SizeOf(c.Type("tensor_t", pointers=1))) == "sizeof(tensor_t *)"
    size = c.Binary("*", c.Id("n"), c.SizeOf(c.Type("float")))
    assert c.flat(size) == "n * sizeof(float)"
    layers = c.Param(c.Type("layer_t", pointers=1), "layers", dims=(c.Id("GEN_NUM_LAYERS"),))
    text = c.render(c.File((c.Struct("gen", (layers,)),)))
    assert text == "typedef struct gen {\n    layer_t *layers[GEN_NUM_LAYERS];\n} gen_t;\n"


@pytest.mark.parametrize(
    "make",
    [
        lambda: c.Int(-1, "u"),
        lambda: c.Int(1, "U"),
        lambda: c.Int(1, "f"),
        lambda: c.Function(c.Type("void"), "f", (c.Param(c.Type("int"), "a", (c.Int(2),)),)),
    ],
)
def test_nodes_refuse_what_the_generator_must_not_build(make) -> None:
    with pytest.raises(ValueError):
        make()


def test_long_condition_breaks_after_its_logical_operators() -> None:
    checks = [c.Binary("!=", c.Index(c.Id("dimensions"), c.Int(i)), c.Int(100 + i, "u"))
              for i in range(6)]
    cond = checks[0]
    for check in checks[1:]:
        cond = c.Binary("||", cond, check)
    text = c.render(c.File((c.Function(c.Type("void"), "f", (), (
        c.If(cond, (c.Return(),)),
    )),)))
    assert text == """\
void f(void) {
    if (dimensions[0] != 100u || dimensions[1] != 101u || dimensions[2] != 102u ||
        dimensions[3] != 103u || dimensions[4] != 104u || dimensions[5] != 105u) {
        return;
    }
}
"""
