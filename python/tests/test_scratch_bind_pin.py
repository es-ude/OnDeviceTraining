"""Static pin: every executeOpDesc bind of a layer or loss names its scratch region.

A bind without `.scratch` makes its op stage on the stack, so the scheduler's region sees less than
the sizing function planned. The measured-vs-formula harness (test/unit/support/ScratchCase.h)
catches that only when the op is the largest of its call; this pin catches it for every bind. An
explicit `.scratch = NULL` is refused too: the run path has no bind that must stay on the stack."""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCES = sorted(
    [*(REPO_ROOT / "src" / "layer").glob("*.c"), *(REPO_ROOT / "src" / "loss_functions").glob("*.c")]
)
CALL = re.compile(r"\bexecuteOpDesc\s*\(")
SCRATCH = re.compile(r"(^|[\s,{])\.scratch\s*=\s*([^,}]+)")


def _strip_comments(text: str) -> str:
    """Blanks comments, keeping newlines so line numbers survive."""
    return re.sub(r"/\*.*?\*/|//[^\n]*", lambda m: re.sub(r"[^\n]", " ", m.group(0)), text, flags=re.S)


def _closing(text: str, start: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for i in range(start, len(text)):
        if text[i] == open_ch:
            depth += 1
        elif text[i] == close_ch:
            depth -= 1
            if depth == 0:
                return i
    raise ValueError(f"unbalanced {open_ch} at offset {start}")


def bind_findings(text: str) -> tuple[int, list[str]]:
    """The number of executeOpDesc binds in a C source and one message per bind that does not set
    `.scratch` to a region."""
    text = _strip_comments(text)
    count = 0
    findings = []
    for call in CALL.finditer(text):
        args = text[call.end() - 1 : _closing(text, call.end() - 1, "(", ")") + 1]
        line = text.count("\n", 0, call.start()) + 1
        literal = args.find("(opBind_t)")
        if literal < 0:
            findings.append(f"line {line}: the bind is not an inline (opBind_t){{...}} literal")
            continue
        brace = args.index("{", literal)
        body = args[brace + 1 : _closing(args, brace, "{", "}")]
        count += 1
        scratch = SCRATCH.search(body)
        if scratch is None:
            findings.append(f"line {line}: the bind sets no .scratch")
        elif scratch.group(2).strip() == "NULL":
            findings.append(f"line {line}: the bind sets .scratch = NULL")
    return count, findings


def test_every_layer_and_loss_bind_names_its_scratch_region():
    total = 0
    findings = []
    for path in SOURCES:
        count, found = bind_findings(path.read_text())
        total += count
        findings += [f"{path.relative_to(REPO_ROOT)}: {f}" for f in found]
    assert findings == []
    # Guards against a parser that silently finds nothing.
    assert total >= 58


def test_the_pin_reports_a_bind_without_scratch():
    source = """
    static void op(void) {
        executeOpDesc(&someOp,
                      &(opBind_t){
                          .inputs = {x},
                          .nInputs = 1, /* .scratch = in a comment does not count */
                      },
                      out);
        executeOpDesc(&someOp, &(opBind_t){.inputs = {x}, .scratch = NULL}, out);
        executeOpDesc(&someOp, &(opBind_t){.inputs = {x}, .scratch = layerExecScratch(exec)}, out);
        (void)executeOpDescScratchBytes(&someOp, &(opBind_t){.inputs = {x}}, out);
    }
    """
    count, findings = bind_findings(source)
    assert count == 3
    assert findings == ["line 3: the bind sets no .scratch", "line 9: the bind sets .scratch = NULL"]
