"""Command-line interface: `python -m step21` (or the `step21` script).

Examples:
    python -m step21 info part.stp
    python -m step21 types part.stp
    python -m step21 show part.stp 42
    python -m step21 grep part.stp CARTESIAN_POINT
    python -m step21 schema ap242.exp
    python -m step21 express mim_concatenated.exp --long-form -o mim_lf.exp
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

from . import __version__, dump, dumps, load, validate
from .exceptions import StepError
from .express import parse_express
from .express_longform import long_form
from .express_writer import write_express
from .model import StepModel
from .schema import Schema, load_express

type _Command = Callable[[StepModel, argparse.Namespace], int]


def _info(model: StepModel, args: argparse.Namespace) -> int:
    ex = model.exchange
    print(f"schema(s)     : {', '.join(model.schemas) or '(none)'}")
    fn = model.header.file_name
    if fn and fn.parameters:
        print(f"file_name     : {fn.parameters[0]!r}")
        if len(fn.parameters) > 1:
            print(f"timestamp     : {fn.parameters[1]!r}")
    print(f"data sections : {len(ex.data_sections)}")
    print(f"instances     : {len(model)}")
    print(f"  complex     : {sum(1 for i in model if i.is_complex)}")
    print(f"anchors       : {len(ex.anchors)}")
    print(f"references    : {len(ex.references)}")
    print(f"signatures    : {len(ex.signatures)}")
    return 0


def _types(model: StepModel, args: argparse.Namespace) -> int:
    counts = Counter(rec.keyword for inst in model for rec in inst.records)
    for kw, n in counts.most_common(args.limit):
        print(f"{n:8d}  {kw}")
    print(f"\n{len(counts)} distinct keywords")
    return 0


def _show(model: StepModel, args: argparse.Namespace) -> int:
    inst = model.get(args.id)
    print(repr(inst))
    if args.resolve:
        for ref in model.refs_from(inst):
            print(f"   -> #{ref.id} {'/'.join(ref.keywords)}")
    return 0


def _grep(model: StepModel, args: argparse.Namespace) -> int:
    for n, inst in enumerate(model.by_type(args.keyword), start=1):
        print(repr(inst))
        if args.limit and n >= args.limit:
            break
    return 0


def _validate(model: StepModel, args: argparse.Namespace) -> int:
    schema: Schema | None = None
    if args.schema:
        schema = load_express(args.schema)
        print(
            f"schema {schema.name or '(unnamed)'}: "
            f"{len(schema.entities)} entities, {len(schema.types)} types"
        )
    result = validate(model, schema)
    shown = 0
    for issue in result:
        if issue.severity == "warning" and not args.warnings:
            continue
        print(issue)
        shown += 1
        if args.limit and shown >= args.limit:
            print("...")
            break
    print(
        f"\n{len(result.errors)} error(s), {len(result.warnings)} warning(s) "
        f"- {'VALID' if result.is_valid else 'INVALID'}"
    )
    return 0 if result.is_valid else 1


def _schema(schema: Schema, args: argparse.Namespace) -> int:
    """Summarise an EXPRESS schema and list its syntax/reference issues."""
    print(f"schema {schema.name or '(unnamed)'}")
    for label, table in (
        ("entities", schema.entities),
        ("types", schema.types),
        ("functions", schema.functions),
        ("procedures", schema.procedures),
        ("rules", schema.rules),
        ("constants", schema.constants),
        ("subtype constraints", schema.subtype_constraints),
    ):
        print(f"  {label:<20}: {len(table)}")
    issues = schema.check()
    for n, issue in enumerate(issues, start=1):
        print(issue)
        if args.limit and n >= args.limit:
            print("...")
            break
    errors = sum(1 for i in issues if i.severity == "error")
    print(f"\n{errors} error(s), {len(issues) - errors} warning(s)")
    return 1 if errors else 0


def _express(args: argparse.Namespace) -> int:
    """Print an EXPRESS file canonically, or its long form."""
    try:
        text = Path(args.file).read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        print(f"step21: {exc}", file=sys.stderr)
        return 2
    tree = parse_express(text)
    for issue in tree.issues:
        if issue.code != "reserved":
            print(f"step21: {issue}", file=sys.stderr)
    if args.long_form:
        try:
            schema = long_form(
                tree, args.root, name=args.name, everything=args.everything
            )
        except ValueError as exc:
            print(f"step21: {exc}", file=sys.stderr)
            return 2
        out = write_express(schema)
    else:
        out = write_express(tree)
    if args.output:
        Path(args.output).write_text(out, encoding="utf-8")
        print(f"wrote {args.output}", file=sys.stderr)
    else:
        sys.stdout.write(out)
    return 0


def _fmt(model: StepModel, args: argparse.Namespace) -> int:
    if args.output:
        dump(model, args.output)
        print(f"wrote {args.output}", file=sys.stderr)
    else:
        sys.stdout.write(dumps(model))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="step21", description="Inspect, validate and re-serialise STEP files."
    )
    p.add_argument("--version", action="version", version=f"step21 {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("info", help="summarise the file")
    sp.add_argument("file")
    sp.set_defaults(func=_info)

    sp = sub.add_parser("types", help="count instances per entity keyword")
    sp.add_argument("file")
    sp.add_argument("-n", "--limit", type=int, default=40)
    sp.set_defaults(func=_types)

    sp = sub.add_parser("show", help="print one instance by id")
    sp.add_argument("file")
    sp.add_argument("id", type=int)
    sp.add_argument(
        "-r",
        "--resolve",
        action="store_true",
        help="list directly referenced instances",
    )
    sp.set_defaults(func=_show)

    sp = sub.add_parser("grep", help="print all instances of a keyword")
    sp.add_argument("file")
    sp.add_argument("keyword")
    sp.add_argument("-n", "--limit", type=int, default=0)
    sp.set_defaults(func=_grep)

    sp = sub.add_parser("validate", help="check integrity (and optionally a schema)")
    sp.add_argument("file")
    sp.add_argument("-s", "--schema", help="EXPRESS .exp schema to validate against")
    sp.add_argument("-w", "--warnings", action="store_true", help="also print warnings")
    sp.add_argument("-n", "--limit", type=int, default=0)
    sp.set_defaults(func=_validate)

    sp = sub.add_parser("fmt", help="re-serialise the file (round-trip writer)")
    sp.add_argument("file")
    sp.add_argument("-o", "--output", help="write here instead of stdout")
    sp.set_defaults(func=_fmt)

    sp = sub.add_parser(
        "schema", help="parse an EXPRESS .exp schema and check its references"
    )
    sp.add_argument("file")
    sp.add_argument("-n", "--limit", type=int, default=0)
    sp.set_defaults(func=None)

    sp = sub.add_parser(
        "express", help="rewrite an EXPRESS file canonically, or as its long form"
    )
    sp.add_argument("file")
    sp.add_argument(
        "-l", "--long-form", action="store_true", help="merge into one schema"
    )
    sp.add_argument("-r", "--root", help="the root schema (default: the only root)")
    sp.add_argument("--name", help="the long form's name (default: root + _lf)")
    sp.add_argument(
        "--everything",
        action="store_true",
        help="keep every declaration, not just what the root reaches",
    )
    sp.add_argument("-o", "--output", help="write here instead of stdout")
    sp.set_defaults(func=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line.

    Args:
        argv: Arguments excluding the program name; defaults to `sys.argv[1:]`.

    Returns:
        The process exit status: 0 on success, 1 when `validate` or `schema`
        finds errors, 2 when the input file cannot be read or parsed (or,
        for `express --long-form`, has no single root schema).
    """
    args = _build_parser().parse_args(argv)
    if args.cmd == "express":  # an EXPRESS file in, EXPRESS text out
        return _express(args)
    if args.cmd == "schema":
        try:
            schema = load_express(args.file)
        except OSError as exc:
            print(f"step21: {exc}", file=sys.stderr)
            return 2
        return _schema(schema, args)
    try:
        model = load(args.file)
    except (StepError, OSError) as exc:
        print(f"step21: {exc}", file=sys.stderr)
        return 2
    command: _Command = args.func
    return command(model, args)


if __name__ == "__main__":
    sys.exit(main())
