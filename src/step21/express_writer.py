"""EXPRESS (ISO 10303-11) source from `step21.express` syntax trees.

`write_express` prints a parsed file (or one schema) back as EXPRESS text;
`expression_text`, `type_node_text` and `statement_text` print the parts.
The output is laid out canonically (two-space indentation, keywords upper
case, names as written) and parses back to the same tree: parentheses are
emitted exactly where the grammar's precedence needs them, strings that
cannot be written as simple strings become encoded strings, and declarations
keep their source order. Remarks are not reproduced.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from . import express as ex

__all__ = [
    "expression_text",
    "statement_text",
    "supertype_text",
    "type_node_text",
    "write_express",
]

_INDENT = "  "

# Binding strength of the binary operator levels (Part 11 12.1, Table 9).
_REL, _ADD, _MUL, _POW = 1, 2, 3, 4


def _level(op: str) -> int:
    if op in ex._REL_OPS:
        return _REL
    if op in ex._ADD_OPS:
        return _ADD
    if op in ex._MUL_OPS:
        return _MUL
    return _POW


# --------------------------------------------------------------------------
# Expressions
# --------------------------------------------------------------------------
def _string(value: str) -> str:
    """A simple string literal, or an encoded one if it holds other chars."""
    if all(" " <= c <= "~" for c in value):
        return "'" + value.replace("'", "''") + "'"
    return '"' + "".join(f"{ord(c):08X}" for c in value) + '"'


def _literal(node: ex.Literal_) -> str:
    match node.kind:
        case "int":
            return str(node.value)
        case "real":
            # rule 142: digits '.' [digits] ['e' [sign] digits] -- the '.' is
            # required, also before an exponent (`1e+18` -> `1.0e+18`)
            mantissa, e, exponent = repr(float(node.value or 0.0)).partition("e")
            if "." not in mantissa:
                mantissa += ".0"
            return mantissa + e + exponent
        case "str":
            return _string(str(node.value))
        case "bin":
            return f"%{node.value}"
        case "logical":
            if node.value is None:
                return "UNKNOWN"
            return "TRUE" if node.value else "FALSE"
        case _:
            return "?"


def _qualifiable(node: ex.Expr) -> bool:
    r"""Whether qualifiers (`.a`, `\e`, `[i]`) can follow `node` unparenthesised."""
    match node:
        case ex.Literal_(kind="str"):
            return True
        case (
            ex.Name()
            | ex.Call()
            | ex.AttributeQualifier()
            | ex.GroupQualifier()
            | ex.IndexQualifier()
            | ex.AggregateInit()
            | ex.Query()
        ):
            return True
        case _:
            return False


def _simple(node: ex.Expr) -> str:
    """A `simple_expression` position: a relational expression is wrapped."""
    text = expression_text(node)
    if isinstance(node, ex.BinaryOp) and _level(node.op) == _REL:
        return f"({text})"
    return text


def _operand(node: ex.Expr, parent: int, right: bool) -> str:
    """An operand of a binary operator at level `parent`."""
    text = expression_text(node)
    if not isinstance(node, ex.BinaryOp):
        return text
    level = _level(node.op)
    if parent in (_REL, _POW):  # neither chains
        wrap = level <= parent
    else:  # left-associative
        wrap = level < parent or (right and level == parent)
    return f"({text})" if wrap else text


def expression_text(node: ex.Expr) -> str:
    """EXPRESS source for an expression.

    Args:
        node: The expression tree.

    Returns:
        Text that `step21.express.parse_expression` reads back as `node`.
    """
    match node:
        case ex.Literal_():
            return _literal(node)
        case ex.Name(name):
            return name
        case ex.Call(name, args):
            return f"{name}({', '.join(expression_text(a) for a in args)})"
        case ex.AttributeQualifier(base, attribute):
            return f"{_base(base)}.{attribute}"
        case ex.GroupQualifier(base, entity):
            return f"{_base(base)}\\{entity}"
        case ex.IndexQualifier(base, low, high):
            index = _simple(low) + ("" if high is None else f" : {_simple(high)}")
            return f"{_base(base)}[{index}]"
        case ex.UnaryOp(op, operand):
            inner = expression_text(operand)
            # rule 306: a unary operator applies to '(' expression ')' or a
            # primary, so anything else (an interval, a query, an aggregate,
            # another unary) is parenthesised; this also keeps `- -x` from
            # reading as a `--` remark
            if not isinstance(
                operand,
                ex.Literal_
                | ex.Name
                | ex.Call
                | ex.AttributeQualifier
                | ex.GroupQualifier
                | ex.IndexQualifier,
            ) or inner.startswith("-"):
                inner = f"({inner})"
            return f"{op} {inner}" if op == "NOT" else f"{op}{inner}"
        case ex.BinaryOp(op, left, right):
            level = _level(op)
            return f"{_operand(left, level, False)} {op} {_operand(right, level, True)}"
        case ex.Interval(low, op1, item, op2, high):
            return f"{{{_simple(low)} {op1} {_simple(item)} {op2} {_simple(high)}}}"
        case ex.Query(variable, aggregate, condition):
            return (
                f"QUERY({variable} <* {_simple(aggregate)} | "
                f"{expression_text(condition)})"
            )
        case ex.AggregateInit(elements):
            parts = [
                expression_text(v) + ("" if r is None else f" : {_simple(r)}")
                for v, r in elements
            ]
            return f"[{', '.join(parts)}]"


def _base(node: ex.Expr) -> str:
    text = expression_text(node)
    return text if _qualifiable(node) else f"({text})"


# --------------------------------------------------------------------------
# Types and supertype expressions
# --------------------------------------------------------------------------
def _bounds(low: ex.Expr | None, high: ex.Expr | None) -> str:
    if low is None or high is None:
        return ""
    return f" [{_simple(low)} : {_simple(high)}]"


def _list(items: Iterable[str]) -> str:
    return f"({', '.join(items)})"


def type_node_text(node: ex.TypeNode) -> str:
    """EXPRESS source for a type (underlying, attribute or parameter type).

    Args:
        node: The type tree.

    Returns:
        The type's text, e.g. `LIST [1 : ?] OF UNIQUE point`.
    """
    match node:
        case ex.SimpleType(name, width, fixed):
            if width is None:
                return name
            return f"{name}({_simple(width)}){' FIXED' if fixed else ''}"
        case ex.NamedType(name):
            return name
        case ex.AggregationType(kind, low, high, optional, unique, element, label):
            head = kind + (f":{label}" if label else "") + _bounds(low, high)
            flags = ("OPTIONAL " if optional else "") + ("UNIQUE " if unique else "")
            return f"{head} OF {flags}{type_node_text(element)}"
        case ex.GenericType(entity, label):
            return ("GENERIC_ENTITY" if entity else "GENERIC") + (
                f":{label}" if label else ""
            )
        case ex.SelectType(items, extensible, generic_entity, based_on):
            head = ("EXTENSIBLE " if extensible else "") + (
                "GENERIC_ENTITY " if generic_entity else ""
            )
            return head + "SELECT" + _extension(items, based_on, "")
        case ex.EnumerationType(items, extensible, based_on):
            head = "EXTENSIBLE " if extensible else ""
            return head + "ENUMERATION" + _extension(items, based_on, " OF")


def _extension(items: Sequence[str], based_on: str | None, of: str) -> str:
    if based_on is not None:
        return f" BASED_ON {based_on}" + (f" WITH {_list(items)}" if items else "")
    return f"{of} {_list(items)}" if items else ""


def supertype_text(node: ex.SupertypeExpr) -> str:
    """EXPRESS source for a supertype expression (`ONEOF(a, b) ANDOR c`).

    Args:
        node: The expression tree.

    Returns:
        The expression's text.
    """
    match node:
        case ex.SupertypeRef(name):
            return name
        case ex.OneOf(operands):
            return "ONEOF" + _list(supertype_text(o) for o in operands)
        case ex.AndExpr(left, right):
            # AND binds tighter than ANDOR; both associate to the left, so a
            # left AND operand may be an AND, a right one only a term.
            lhs = (
                _wrapped(left)
                if isinstance(left, ex.AndOrExpr)
                else supertype_text(left)
            )
            rhs = (
                _wrapped(right)
                if isinstance(right, ex.AndExpr | ex.AndOrExpr)
                else supertype_text(right)
            )
            return f"{lhs} AND {rhs}"
        case ex.AndOrExpr(left, right):
            rhs = (
                _wrapped(right)
                if isinstance(right, ex.AndOrExpr)
                else supertype_text(right)
            )
            return f"{supertype_text(left)} ANDOR {rhs}"


def _wrapped(node: ex.SupertypeExpr) -> str:
    return f"({supertype_text(node)})"


# --------------------------------------------------------------------------
# Statements
# --------------------------------------------------------------------------
def _block(stmts: Iterable[ex.Stmt], depth: int) -> list[str]:
    return [line for s in stmts for line in _statement(s, depth)]


def _statement(node: ex.Stmt, depth: int) -> list[str]:
    pad = _INDENT * depth
    match node:
        case ex.NullStmt():
            return [pad + ";"]
        case ex.Assignment(target, value):
            return [f"{pad}{expression_text(target)} := {expression_text(value)};"]
        case ex.ProcedureCall(name, args):
            call = name + (_list(expression_text(a) for a in args) if args else "")
            return [f"{pad}{call};"]
        case ex.If(condition, then, otherwise):
            lines = [f"{pad}IF {expression_text(condition)} THEN"]
            lines += _block(then, depth + 1)
            if otherwise:
                lines += [pad + "ELSE", *_block(otherwise, depth + 1)]
            return [*lines, pad + "END_IF;"]
        case ex.Case(selector, actions, otherwise):
            lines = [f"{pad}CASE {expression_text(selector)} OF"]
            for labels, action in actions:
                lines.append(
                    f"{pad}{_INDENT}{', '.join(expression_text(x) for x in labels)} :"
                )
                lines += _statement(action, depth + 2)
            if otherwise is not None:
                lines += [
                    f"{pad}{_INDENT}OTHERWISE :",
                    *_statement(otherwise, depth + 2),
                ]
            return [*lines, pad + "END_CASE;"]
        case ex.Compound(body):
            return [pad + "BEGIN", *_block(body, depth + 1), pad + "END;"]
        case ex.Repeat(body, variable, start, stop, step, while_, until):
            head = "REPEAT"
            if variable is not None and start is not None and stop is not None:
                head += f" {variable} := {_simple(start)} TO {_simple(stop)}"
                if step is not None:
                    head += f" BY {_simple(step)}"
            if while_ is not None:
                head += f" WHILE {expression_text(while_)}"
            if until is not None:
                head += f" UNTIL {expression_text(until)}"
            return [f"{pad}{head};", *_block(body, depth + 1), pad + "END_REPEAT;"]
        case ex.Alias(name, target, body):
            return [
                f"{pad}ALIAS {name} FOR {expression_text(target)};",
                *_block(body, depth + 1),
                pad + "END_ALIAS;",
            ]
        case ex.Return(value):
            return [
                pad
                + (
                    "RETURN;"
                    if value is None
                    else f"RETURN ({expression_text(value)});"
                )
            ]
        case ex.Escape():
            return [pad + "ESCAPE;"]
        case ex.Skip():
            return [pad + "SKIP;"]


def statement_text(node: ex.Stmt, depth: int = 0) -> str:
    """EXPRESS source for a statement (and the statements it contains).

    Args:
        node: The statement tree.
        depth: Indentation level of the first line.

    Returns:
        The statement's lines.
    """
    return "\n".join(_statement(node, depth))


# --------------------------------------------------------------------------
# Declarations
# --------------------------------------------------------------------------
def _attr(ref: ex.AttrRef) -> str:
    if ref.entity is None:
        return ref.name
    text = f"SELF\\{ref.entity}.{ref.name}"
    return text + (f" RENAMED {ref.renamed}" if ref.renamed else "")


def _where(rules: Sequence[ex.DomainRule], depth: int) -> list[str]:
    if not rules:
        return []
    pad = _INDENT * depth
    return [pad + "WHERE"] + [
        f"{pad}{_INDENT}{r.label} : {expression_text(r.expr)};" for r in rules
    ]


def _entity(e: ex.EntityDecl, depth: int) -> list[str]:
    pad, inner = _INDENT * depth, _INDENT * (depth + 1)
    head = f"{pad}ENTITY {e.name}"
    if e.abstract_entity and e.supertype_of is None:
        head += f"\n{inner}ABSTRACT"  # Part 11 9.2.4, not ABSTRACT SUPERTYPE
    elif e.abstract or e.supertype_of is not None:
        head += "\n" + inner + ("ABSTRACT " if e.abstract else "") + "SUPERTYPE"
        if e.supertype_of is not None:
            head += f" OF ({supertype_text(e.supertype_of)})"
    if e.subtype_of:
        head += f"\n{inner}SUBTYPE OF {_list(e.subtype_of)}"
    lines = [head + ";"]
    for a in e.explicit:
        names = ", ".join(_attr(n) for n in a.names)
        optional = "OPTIONAL " if a.optional else ""
        lines.append(f"{inner}{names} : {optional}{type_node_text(a.type)};")
    if e.derived:
        lines.append(pad + "DERIVE")
        lines += [
            f"{inner}{_attr(d.target)} : {type_node_text(d.type)} := "
            f"{expression_text(d.expr)};"
            for d in e.derived
        ]
    if e.inverse:
        lines.append(pad + "INVERSE")
        for i in e.inverse:
            agg = (
                ""
                if i.aggregate is None
                else f"{i.aggregate}{_bounds(i.low, i.high)} OF "
            )
            owner = f"{i.attribute_entity}." if i.attribute_entity else ""
            lines.append(
                f"{inner}{_attr(i.target)} : {agg}{i.entity} FOR {owner}{i.attribute};"
            )
    if e.unique:
        lines.append(pad + "UNIQUE")
        lines += [
            f"{inner}{u.label} : {', '.join(_attr(a) for a in u.attributes)};"
            for u in e.unique
        ]
    return [*lines, *_where(e.where, depth), pad + "END_ENTITY;"]


def _type(t: ex.TypeDecl, depth: int) -> list[str]:
    pad = _INDENT * depth
    return [
        f"{pad}TYPE {t.name} = {type_node_text(t.underlying)};",
        *_where(t.where, depth),
        pad + "END_TYPE;",
    ]


def _constants(constants: Sequence[ex.ConstantDecl], depth: int) -> list[str]:
    if not constants:
        return []
    pad = _INDENT * depth
    return [
        pad + "CONSTANT",
        *(
            f"{pad}{_INDENT}{c.name} : {type_node_text(c.type)} := "
            f"{expression_text(c.value)};"
            for c in constants
        ),
        pad + "END_CONSTANT;",
    ]


def _formal(params: Sequence[ex.Param]) -> str:
    if not params:
        return ""
    groups = [
        ("VAR " if p.var else "") + f"{', '.join(p.names)} : {type_node_text(p.type)}"
        for p in params
    ]
    return f" ({'; '.join(groups)})"


def _algorithm_head(
    decls: Sequence[ex.Declaration],
    constants: Sequence[ex.ConstantDecl],
    locals_: Sequence[ex.LocalVar],
    depth: int,
) -> list[str]:
    lines = [line for d in decls for line in _declaration(d, depth)]
    lines += _constants(constants, depth)
    if locals_:
        pad = _INDENT * depth
        lines.append(pad + "LOCAL")
        for v in locals_:
            init = "" if v.init is None else f" := {expression_text(v.init)}"
            lines.append(
                f"{pad}{_INDENT}{', '.join(v.names)} : {type_node_text(v.type)}{init};"
            )
        lines.append(pad + "END_LOCAL;")
    return lines


def _function(f: ex.FunctionDecl, depth: int) -> list[str]:
    pad = _INDENT * depth
    return [
        f"{pad}FUNCTION {f.name}{_formal(f.params)} : {type_node_text(f.return_type)};",
        *_algorithm_head(f.declarations, f.constants, f.locals, depth + 1),
        *_block(f.body, depth + 1),
        pad + "END_FUNCTION;",
    ]


def _procedure(p: ex.ProcedureDecl, depth: int) -> list[str]:
    pad = _INDENT * depth
    return [
        f"{pad}PROCEDURE {p.name}{_formal(p.params)};",
        *_algorithm_head(p.declarations, p.constants, p.locals, depth + 1),
        *_block(p.body, depth + 1),
        pad + "END_PROCEDURE;",
    ]


def _rule(r: ex.RuleDecl, depth: int) -> list[str]:
    pad = _INDENT * depth
    return [
        f"{pad}RULE {r.name} FOR {_list(r.entities)};",
        *_algorithm_head(r.declarations, r.constants, r.locals, depth + 1),
        *_block(r.body, depth + 1),
        *_where(r.where, depth),
        pad + "END_RULE;",
    ]


def _subtype_constraint(c: ex.SubtypeConstraintDecl, depth: int) -> list[str]:
    pad, inner = _INDENT * depth, _INDENT * (depth + 1)
    lines = [f"{pad}SUBTYPE_CONSTRAINT {c.name} FOR {c.entity};"]
    if c.abstract:
        lines.append(inner + "ABSTRACT SUPERTYPE;")
    if c.total_over:
        lines.append(f"{inner}TOTAL_OVER {_list(c.total_over)};")
    if c.expr is not None:
        lines.append(f"{inner}{supertype_text(c.expr)};")
    return [*lines, pad + "END_SUBTYPE_CONSTRAINT;"]


def _declaration(d: ex.Declaration | ex.RuleDecl, depth: int) -> list[str]:
    match d:
        case ex.EntityDecl():
            return _entity(d, depth)
        case ex.TypeDecl():
            return _type(d, depth)
        case ex.FunctionDecl():
            return _function(d, depth)
        case ex.ProcedureDecl():
            return _procedure(d, depth)
        case ex.RuleDecl():
            return _rule(d, depth)
        case ex.SubtypeConstraintDecl():
            return _subtype_constraint(d, depth)


def _interface(spec: ex.InterfaceSpec, depth: int) -> str:
    items = ""
    if spec.items:
        items = " " + _list(n + (f" AS {a}" if a else "") for n, a in spec.items)
    return f"{_INDENT * depth}{spec.kind} FROM {spec.schema}{items};"


def _schema(s: ex.SchemaDecl) -> list[str]:
    depth = 1 if s.name else 0
    body: list[str] = [_interface(spec, depth) for spec in s.interfaces]
    body += _constants(sorted(s.constants.values(), key=lambda c: c.pos), depth)
    decls: list[ex.Declaration | ex.RuleDecl] = [
        *s.types.values(),
        *s.entities.values(),
        *s.subtype_constraints.values(),
        *s.functions.values(),
        *s.procedures.values(),
        *s.rules.values(),
    ]
    for d in sorted(decls, key=lambda d: d.pos):  # stable: kinds in this order
        body += ["", *_declaration(d, depth)]
    if not s.name:
        return body
    version = "" if s.version is None else " " + _string(s.version)
    return [f"SCHEMA {s.name}{version};", *body, "", "END_SCHEMA;"]


def write_express(tree: ex.ExpressFile | ex.SchemaDecl) -> str:
    """EXPRESS source for a parsed file or one schema.

    `parse_express(write_express(t))` gives back `t`'s schemas, declarations,
    expressions and statements (source positions and remarks aside).

    Args:
        tree: A `parse_express` result, or one of its schemas.

    Returns:
        The source text, ending in a newline.
    """
    schemas = tree.schemas if isinstance(tree, ex.ExpressFile) else [tree]
    blocks = ["\n".join(_schema(s)).strip("\n") for s in schemas]
    return "\n\n".join(blocks) + "\n"
