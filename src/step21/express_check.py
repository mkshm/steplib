r"""Legality and type checking of EXPRESS schemas (ISO 10303-11).

`express.check_references` is Part 11 *reference checking* (every name
resolves). This module adds two more levels:

- `check_legality` (issue code `"illegal"`): rules that need no type
  inference — `ESCAPE`/`SKIP` outside `REPEAT`; `RETURN` with or without a
  value in the wrong place; `VAR` parameters of functions; assignments to
  constants, loop variables and other non-variables; non-variable actual
  `VAR` parameters; argument counts; duplicate names in one scope (attributes,
  parameters, locals, enumeration and SELECT items, rule labels);
  rule labels that are also attribute names (9.2 a); redeclarations that
  widen a type (the 9.2.7 table: entities, selects, aggregate kind, bounds,
  `UNIQUE`, `OPTIONAL` elements, widths and `FIXED`), make an attribute
  `OPTIONAL`, change its kind other than explicit to derived, are qualified
  by an entity that neither declares nor redeclares it, or are `RENAMED` to a
  supertype's attribute name (9.2.3.4); `INVERSE ... FOR` attributes that are
  not explicit, cannot refer to the entity, are derived by the named subtype
  or are ambiguous (9.2.1.3); unqualified ambiguous inherited names in WHERE
  and DERIVE (9.2.3.3 b); WHERE rules that mention neither SELF nor an
  attribute, domain rules without SELF (9.2.2.2 b, 9.1 b); supertype
  expressions naming non-subtypes or indirect subtypes (9.2.3.2),
  `TOTAL_OVER` lists naming indirect subtypes (9.7.2 a) and
  `SUBTYPE_CONSTRAINT`s naming non-subtypes; entity constructor argument
  counts (9.2.6 a); functions that can end without `RETURN` (9.5.1 a);
  generalized result and local types without a parameter's type label, and
  generalized locals of rules (9.5.3); populations outside a RULE's `FOR`
  list (9.6); names declared twice in one scope - parameters, type labels,
  constants, locals and nested declarations, a rule's `FOR` entities and rule
  labels (10.1 b, 10.3.11); calls of a function or procedure a nearer
  variable or attribute hides (10.2 d; an entity or type declared in an
  algorithm hides the schema's in its scope, parameter and result types
  included); cyclic constants and locals (9.4, 9.5.4), `SUBTYPE OF` and
  type definitions; `BASED_ON` a non-extensible type or one of the other
  kind; non-entity items in a `GENERIC_ENTITY` SELECT.
- `check_types` (issue code `"type"`): Part 11 *type checking* through
  `express_types` — operands of every operator, conditions (`IF`, `WHILE`,
  `UNTIL`, `QUERY`, `WHERE`) being LOGICAL, attribute access (`x.attr` where
  no type `x` can have declares `attr`), group qualifiers, indexing, actual
  vs formal parameters (and arguments sharing a type label, 9.5.3.4 b),
  entity constructor arguments (9.2.6 c), assignments, `RETURN` values, local
  and constant initialisers and `DERIVE` expressions.

Both report **only definite errors**: whenever a type is unknown (generic,
an open SELECT, an unresolved name), the check is skipped.
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal, cast

from . import annex_b
from . import express as ex
from .express import _issue_at, _Scope
from .express_types import (
    BUILTIN_PROCEDURE_SIGNATURES,
    INTEGER,
    NOVALUE,
    UNBOUND,
    AttrInfo,
    Declarations,
    Inference,
    Lookup,
    Unbound,
    no_variables,
)

__all__ = ["check_legality", "check_semantics", "check_types", "check_values"]

type _Role = Literal[
    "param", "var_param", "local", "constant", "loop", "alias", "attribute", "self",
    "function",  # a nested function or procedure: hides outer variables (10.2 d)
]  # fmt: skip

#: Codes reported as warnings: legal EXPRESS, but almost certainly a mistake.
_WARNINGS: Final = frozenset({"uninstantiable"})

#: Roles that may be assigned to.
_ASSIGNABLE: Final = frozenset({"param", "var_param", "local", "alias"})


@dataclass(frozen=True, slots=True)
class _Var:
    type: ex.TypeNode | None
    role: _Role


type _Frame = dict[str, _Var]


@dataclass(frozen=True, slots=True)
class _Context:
    """Where statements are being checked."""

    kind: Literal["function", "procedure", "rule"]
    return_type: ex.TypeNode | None
    loops: int
    functions: Mapping[str, ex.FunctionDecl]
    procedures: Mapping[str, ex.ProcedureDecl]


def _root(node: ex.Expr) -> ex.Expr:
    """The expression a chain of qualifiers starts from."""
    while isinstance(
        node, ex.AttributeQualifier | ex.GroupQualifier | ex.IndexQualifier
    ):
        node = node.base
    return node


def _int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _indeterminate(node: ex.Expr | None) -> bool:
    """Whether a bound or width is written `?`."""
    return isinstance(node, ex.Literal_) and node.kind == "indeterminate"


def _shown(v: object) -> str:
    if isinstance(v, str):
        return repr(v)
    if isinstance(v, list):
        return "[...]"
    return str(v).upper() if isinstance(v, bool) else str(v)


def _escapes(body: Iterable[ex.Stmt]) -> bool:
    """Whether an ESCAPE occurs anywhere in `body`."""
    for s in body:
        match s:
            case ex.Escape():
                return True
            case ex.If(then=then, otherwise=otherwise):
                if _escapes(then) or _escapes(otherwise):
                    return True
            case ex.Case(actions=actions, otherwise=otherwise):
                rest = [] if otherwise is None else [otherwise]
                if _escapes([a for _, a in actions] + rest):
                    return True
            case ex.Compound(body=inner) | ex.Alias(body=inner) | ex.Repeat(body=inner):
                if _escapes(inner):
                    return True
            case _:
                pass
    return False


def _returns(s: ex.Stmt) -> bool:
    """Whether every path through `s` ends in a RETURN (9.5.1 a)."""
    match s:
        case ex.Return():
            return True
        case ex.If(then=then, otherwise=otherwise):
            return _always_returns(then) and _always_returns(otherwise)
        case ex.Case(actions=actions, otherwise=otherwise):
            # without OTHERWISE the labels may cover the selector's domain
            # (every item of an enumeration, every type of a SELECT): whether
            # a path skips them all is not known statically
            return (otherwise is None or _returns(otherwise)) and all(
                _returns(a) for _, a in actions
            )
        case ex.Compound(body=body) | ex.Alias(body=body):
            return _always_returns(body)
        case ex.Repeat(variable=None, while_=w, until=u, body=body):
            # a loop with no way out but RETURN never falls through
            endless = (w is None or _literal(w, True)) and (
                u is None or _literal(u, False)
            )
            return endless and not _escapes(body)
        case _:
            return False


def _always_returns(body: Iterable[ex.Stmt]) -> bool:
    return any(_returns(s) for s in body)


def _literal(node: ex.Expr, value: bool) -> bool:
    if isinstance(node, ex.Literal_):
        return node.kind == "logical" and node.value is value
    return isinstance(node, ex.Name) and node.name.upper() == str(value).upper()


def _cyclic(deps: Mapping[str, set[str]]) -> list[str]:
    """The names in `deps` that (transitively) depend on themselves."""
    out: list[str] = []
    for start in deps:
        seen: set[str] = set()
        stack = list(deps[start])
        while stack:
            n = stack.pop()
            if n == start:
                out.append(start)
                break
            if n not in seen and n in deps:
                seen.add(n)
                stack.extend(deps[n])
    return out


def _generic_nodes(node: ex.TypeNode) -> Iterator[ex.GenericType | ex.AggregationType]:
    """The generalized types (`GENERIC`, `GENERIC_ENTITY`, `AGGREGATE`) in a type."""
    match node:
        case ex.GenericType():
            yield node
        case ex.AggregationType(kind=kind, element=element):
            if kind == "AGGREGATE":
                yield node
            yield from _generic_nodes(element)
        case _:
            pass


type _Kind = Literal["explicit", "derived", "inverse"]

_KIND_TEXT: Final[dict[_Kind, str]] = {
    "explicit": "an explicit attribute",
    "derived": "a derived attribute",
    "inverse": "an inverse attribute",
}

#: Labels the parser gives unlabelled WHERE and UNIQUE rules.
_SYNTHETIC_LABEL: Final = re.compile(r"(WR|UR)\d+")


def _duplicates(names: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for n in names:
        key = n.upper()
        if key in seen and key not in out:
            out.append(key)
        seen.add(key)
    return out


class _Analyser:
    """Checks one schema; issues with a code in `codes` are kept."""

    def __init__(
        self, file: ex.ExpressFile, schema: ex.SchemaDecl, codes: frozenset[str]
    ) -> None:
        self.file = file
        self.schema = schema
        self.codes = codes
        # Types and structure follow implicitly interfaced declarations too
        # (a supertype that is not USEd by name still gives its attributes);
        # unresolved names are the reference checker's business.
        known = _Scope(file, schema).known
        self.constraints = known.subtype_constraints
        self.d = Declarations(
            known.entities,
            known.types,
            known.functions,
            known.procedures,
            known.constants,
            known.subtype_constraints,
        )
        self.inference = Inference(self.d)
        self.issues: list[ex.ExpressIssue] = []
        self._dead: dict[str, str | None] = {}
        self.where = ""
        self.hint = 0
        # populations a bare entity name may denote: a RULE's FOR list (9.6)
        self.populations: frozenset[str] = frozenset()
        # type labels the enclosing algorithms' parameters declare (9.5.3.4)
        self.labels: frozenset[str] = frozenset()

    # -- reporting -----------------------------------------------------------
    def report(self, code: str, pos: int, message: str) -> None:
        if code in self.codes:
            issue = _issue_at(
                self.file.text, pos or self.hint, code, message, self.where
            )
            if code in _WARNINGS:
                issue = dataclasses.replace(issue, severity="warning")
            self.issues.append(issue)

    def illegal(self, pos: int, message: str) -> None:
        self.report("illegal", pos, message)

    def mismatch(self, pos: int, message: str) -> None:
        self.report("type", pos, message)

    def describe(self, node: ex.TypeNode | None) -> str:
        return self.d.describe(node)

    # -- expressions -----------------------------------------------------------
    @staticmethod
    def lookup(frames: Sequence[_Frame]) -> Lookup:
        def find(name: str) -> ex.TypeNode | Unbound | None:
            for frame in reversed(frames):
                var = frame.get(name)
                if var is not None:
                    return UNBOUND if var.role == "function" else var.type
            return UNBOUND

        return find

    @staticmethod
    def find(frames: Sequence[_Frame], name: str) -> _Var | None:
        key = name.upper()
        for frame in reversed(frames):
            if key in frame:
                return frame[key]
        return None

    def infer(
        self,
        node: ex.Expr,
        frames: Sequence[_Frame],
        functions: Mapping[str, ex.FunctionDecl] | None = None,
        *,
        target: bool = False,
    ) -> ex.TypeNode | None:
        return self.inference.infer(
            node,
            self.lookup(frames),
            self.report,
            functions,
            self.populations,
            target=target,
        )

    def condition(
        self,
        node: ex.Expr,
        frames: Sequence[_Frame],
        what: str,
        functions: Mapping[str, ex.FunctionDecl] | None = None,
        *,
        where: bool = False,
    ) -> None:
        t = self.infer(node, frames, functions)
        kinds = self.d.kinds(t)
        pos = getattr(node, "pos", 0)
        if kinds is not None and "LOGICAL" not in kinds:
            self.mismatch(pos, f"{what} must be LOGICAL, not {self.describe(t)}")
        elif where and self.d.folder.fold(node, self.lookup(frames)) is False:
            self.report("value", pos, f"{what} is always FALSE")

    def assignable(
        self,
        value: ex.TypeNode | None,
        target: ex.TypeNode | None,
        pos: int,
        what: str,
        node: ex.Expr | None = None,
        functions: Mapping[str, ex.FunctionDecl] | None = None,
        frames: Sequence[_Frame] = (),
    ) -> None:
        """13.3.2: `value` assignment compatible with `target`.

        With `node` (the value's expression), a constructed value must also
        be a valid complex entity instance, and a constant value one the
        target's type can hold (UNKNOWN is no BOOLEAN, 14.7).
        """
        if not self.d.compatible(value, target):
            self.mismatch(
                pos,
                f"{what}: {self.describe(value)} is not compatible with "
                f"{self.describe(target)}",
            )
        if node is not None:
            self.inference.complex_value(node, pos, what, self.report, functions)
            self.inference.value_into(
                node, target, pos, what, self.report, self.lookup(frames), functions
            )

    # -- schema ---------------------------------------------------------------
    def run(self) -> list[ex.ExpressIssue]:
        s = self.schema
        self.acyclic("constant", s.constants.values())
        for c in s.constants.values():
            self.where, self.hint = f"constant {c.name}", c.pos
            ce = c.type.name.upper() if isinstance(c.type, ex.NamedType) else ""
            ced = self.d.entities.get(ce)
            if isinstance(c.type, ex.NamedType) and ced and ced.abstract_entity:
                self.illegal(
                    c.pos,
                    f"constant {c.name} is of the ABSTRACT entity type "
                    f"{c.type.name} (8.6.1 a)",
                )
            self.assignable(
                self.infer(c.value, []), c.type, c.pos, "constant value", c.value
            )
            self.type_values(c.type, [], c.pos)
            self.constant_value(c.name, c.value, c.type, [], c.pos)
        for e in s.entities.values():
            self.entity(e, [])
        for t in s.types.values():
            self.type_decl(t, [])
        for f in s.functions.values():
            self.algorithm(f, [], {}, {})
        for p in s.procedures.values():
            self.algorithm(p, [], {}, {})
        for r in s.rules.values():
            self.rule(r)
        for sc in s.subtype_constraints.values():
            self.subtype_constraint(sc)
        return self.issues

    def acyclic(
        self,
        what: str,
        decls: Iterable[ex.ConstantDecl | ex.LocalVar],
    ) -> None:
        """Constants (9.4) and local initialisers (9.5.4) do not form a cycle."""
        deps: dict[str, set[str]] = {}
        pos: dict[str, int] = {}
        for d in decls:
            if isinstance(d, ex.ConstantDecl):
                deps[d.name.upper()] = set(ex.free_names(d.value))
                pos[d.name.upper()] = d.pos
            elif d.init is not None:
                for n in d.names:
                    deps[n.upper()] = set(ex.free_names(d.init))
        for name in _cyclic(deps):
            clause = "9.4" if what == "constant" else "9.5.4"
            self.illegal(
                pos.get(name, 0),
                f"{what} {name.lower()} is initialised in terms of itself ({clause})",
            )

    # -- entities ---------------------------------------------------------------
    def entity(self, e: ex.EntityDecl, outer: Sequence[_Frame]) -> None:
        self.where, self.hint = f"entity {e.name}", e.pos
        key = e.name.upper()
        d = self.d
        for dup in _duplicates(e.subtype_of):
            self.illegal(e.pos, f"supertype {dup} is listed twice")
        if any(key in d.supertypes(s) for s in e.subtype_of):
            self.illegal(e.pos, f"{e.name} is its own supertype (cyclic SUBTYPE OF)")
        if e.supertype_of is not None:
            below = d.descendants(key) - {key}
            direct = d.direct_subtypes(key)
            for ref in ex.supertype_names(e.supertype_of):
                name = ref.name.upper()
                if name in d.entities and name not in below:
                    self.illegal(
                        ref.pos,
                        f"SUPERTYPE OF names {ref.name}, which is not a subtype "
                        f"of {e.name}",
                    )
                elif name in d.entities and name not in direct:
                    self.illegal(
                        ref.pos,
                        f"SUPERTYPE OF names {ref.name}, which does not declare "
                        f"SUBTYPE OF ({e.name}) (9.2.3.2)",
                    )
        own = d.own_attributes(key)
        for dup in _duplicates(info.name for info, _ in own):
            self.illegal(e.pos, f"attribute {dup} is declared twice")
        inherited: set[str] = set()
        for sup in e.subtype_of:
            if sup.upper() in d.entities:
                inherited |= d.attributes(sup).keys()
        for info, target in own:
            if target is None and info.name in inherited:
                self.illegal(
                    e.pos,
                    f"attribute {info.name} is already inherited; a subtype can only "
                    f"redeclare it (SELF\\supertype.{info.name.lower()})",
                )
        labels = [r.label for r in e.where] + [u.label for u in e.unique]
        for dup in _duplicates(labels):
            self.illegal(e.pos, f"rule label {dup} is used twice")
        own_names = {info.name for info, _ in own}
        for label in labels:
            if label.upper() in own_names and not _SYNTHETIC_LABEL.fullmatch(label):
                self.illegal(
                    e.pos,
                    f"rule label {label} is also an attribute of {e.name} (9.2 a)",
                )
        self.redeclarations(e)
        self.inverses(e)
        if not e.abstract_entity:
            self.instantiable_attributes(e)
        why = self.uninstantiable(key)
        if why is not None:
            self.report(
                "uninstantiable", e.pos, f"{e.name} can never be instantiated: {why}"
            )
        frame: _Frame = {
            name: _Var(_common_type(infos), "attribute")
            for name, infos in d.attributes(key).items()
        }
        frame["SELF"] = _Var(ex.NamedType(e.name, e.name), "self")
        frames = [*outer, frame]
        for group in e.explicit:
            self.type_values(group.type, frames, e.pos)
        for inv in e.inverse:
            if inv.aggregate is not None:
                bounds = ex.AggregationType(
                    inv.aggregate, inv.low, inv.high, False, False, ex.NamedType(key)
                )
                self.type_values(bounds, frames, inv.target.pos)
        for der in e.derived:
            self.type_values(der.type, frames, der.target.pos)
            t = self.infer(der.expr, frames)
            self.assignable(
                t,
                der.type,
                der.target.pos,
                f"DERIVE {der.target.visible_name}",
                der.expr,
                frames=frames,
            )
        visible = d.attributes(key)
        # every name the entity or a supertype declares, RENAMED ones too
        # (`attributes` does not follow a RENAMED of a RENAMED attribute)
        declared = visible.keys() | {
            info.name for sup in d.supertypes(key) for info, _ in d.own_attributes(sup)
        }
        for rule in e.where:
            self.condition(rule.expr, frames, f"WHERE rule {rule.label}", where=True)
            names = set(ex.free_names(rule.expr))
            if "SELF" not in names and not names & declared:
                self.illegal(
                    rule.pos or e.pos,
                    f"WHERE rule {rule.label} refers neither to SELF nor to an "
                    "attribute (9.2.2.2 b)",
                )
        exprs = [r.expr for r in e.where] + [der.expr for der in e.derived]
        ambiguous = sorted(
            {
                n
                for x in exprs
                for n in ex.free_names(x)
                if len({i.declaring for i in visible.get(n, ())}) > 1
            }
        )
        for name in ambiguous:
            owners = sorted({i.declaring.lower() for i in visible[name]})
            self.illegal(
                e.pos,
                f"{name.lower()} is inherited from {' and '.join(owners)}: qualify "
                f"it (SELF\\{owners[0]}.{name.lower()}, 9.2.3.3 b)",
            )

    # -- values (constant expressions) -------------------------------------------
    def type_values(
        self, node: ex.TypeNode, frames: Sequence[_Frame], pos: int
    ) -> None:
        """Constant bounds and widths in a type must make sense."""
        fold = self.d.folder.fold
        lookup = self.lookup(frames)
        match node:
            case ex.AggregationType(kind=kind, low=low, high=high, element=element):
                lo = fold(low, lookup) if low is not None else NOVALUE
                hi = fold(high, lookup) if high is not None else NOVALUE
                # 8.2.1 a, 8.2.2-8.2.4 a/b: integer bounds; only a LIST, BAG or
                # SET upper bound may be indeterminate
                for which, v, at in (("lower", lo, low), ("upper", hi, high)):
                    if _indeterminate(at) and (which == "lower" or kind == "ARRAY"):
                        self.report(
                            "value",
                            pos,
                            f"{kind} bounds: the {which} bound shall not be "
                            "indeterminate (?)",
                        )
                    elif v is not NOVALUE and v is not None and not _int(v):
                        self.report(
                            "value",
                            pos,
                            f"{kind} bounds: the {which} bound is {_shown(v)}, "
                            "not an integer",
                        )
                if _int(lo) and _int(hi) and cast("int", lo) > cast("int", hi):
                    self.report(
                        "value",
                        pos,
                        f"{kind} [{lo}:{hi}]: the lower bound exceeds the upper bound",
                    )
                if _int(lo) and cast("int", lo) < 0 and kind != "ARRAY":
                    self.report(
                        "value", pos, f"{kind} [{lo}:...]: the lower bound is negative"
                    )
                self.type_values(element, frames, pos)
            case ex.SimpleType(name=name, width=width) if width is not None:
                w = fold(width, lookup)
                what = "precision" if name == "REAL" else "width"
                if _int(w) and cast("int", w) <= 0:
                    self.report(
                        "value", pos, f"{name}({w}): the {what} must be positive"
                    )
                elif _indeterminate(width) or (w is not NOVALUE and not _int(w)):
                    # 8.1.2 a, 8.1.6, 8.1.7: a positive integer
                    shown = "?" if _indeterminate(width) else _shown(w)
                    self.report(
                        "value",
                        pos,
                        f"{name}({shown}): the {what} must be a positive integer",
                    )
            case _:
                pass

    def constant_value(
        self,
        name: str,
        node: ex.Expr,
        declared: ex.TypeNode,
        frames: Sequence[_Frame],
        pos: int,
    ) -> None:
        """A constant's value must fit its declared type (bounds, width, rules)."""
        value = self.d.folder.fold(node, self.lookup(frames))
        if value is not NOVALUE:
            self.fits(value, declared, f"constant {name}", pos, 0)

    def fits(
        self, value: object, node: ex.TypeNode | None, what: str, pos: int, depth: int
    ) -> None:
        d = self.d
        fold = d.folder.fold
        seen: set[str] = set()
        while isinstance(node, ex.NamedType) and depth < 16:
            decl = d.types.get(node.name.upper())
            if decl is None or decl.name.upper() in seen:
                return
            seen.add(decl.name.upper())
            for rule in decl.where:
                if fold(rule.expr, no_variables, value) is False:
                    self.report(
                        "value",
                        pos,
                        f"{what} = {_shown(value)} violates the domain rule "
                        f"{decl.name}.{rule.label}",
                    )
            u = decl.underlying
            if isinstance(u, ex.SelectType | ex.EnumerationType):
                return
            node = u
        match node:
            case ex.AggregationType(kind=kind, low=low, high=high, element=element):
                if not isinstance(value, list):
                    return
                lo = fold(low, no_variables) if low is not None else NOVALUE
                hi = fold(high, no_variables) if high is not None else NOVALUE
                n = len(value)
                if (_int(lo) and n < cast("int", lo)) or (
                    _int(hi) and n > cast("int", hi)
                ):
                    shown_lo = lo if _int(lo) else 0
                    shown_hi = hi if _int(hi) else "?"
                    self.report(
                        "value",
                        pos,
                        f"{what} has {n} element(s), outside {kind} "
                        f"[{shown_lo}:{shown_hi}]",
                    )
                for item in value[:100]:
                    self.fits(item, element, f"an element of {what}", pos, depth + 1)
            case ex.SimpleType(name="STRING", width=width, fixed=fixed) if (
                width is not None and isinstance(value, str)
            ):
                w = fold(width, no_variables)
                if _int(w):
                    limit = cast("int", w)
                    if len(value) > limit or (fixed and len(value) != limit):
                        size = "exactly" if fixed else "at most"
                        self.report(
                            "value",
                            pos,
                            f"{what} has {len(value)} characters; STRING({limit}) "
                            f"allows {size} {limit}",
                        )
            case _:
                pass

    def instantiable_attributes(self, e: ex.EntityDecl) -> None:
        """Generalized attribute types only in ABSTRACT entities (8.6.1, 9.2.4).

        `GENERIC`, `GENERIC_ENTITY` and `AGGREGATE` may type the attributes
        of an abstract entity data type (`ABSTRACT`, rule 164: not `ABSTRACT
        SUPERTYPE`, 9.2.4 a); every other entity, its subtypes included,
        needs them redeclared to an instantiable type.
        """
        key = e.name.upper()
        seen: set[tuple[str, int]] = set()
        for name, infos in sorted(self.d.attributes(key).items()):
            for info in infos:
                node = info.type
                if (
                    node is None
                    or not _generalized(node)
                    or (info.declaring, id(node)) in seen
                ):
                    continue
                seen.add((info.declaring, id(node)))
                where = (
                    ""
                    if info.declaring == key
                    else f", inherited from {info.declaring.lower()},"
                )
                self.illegal(
                    e.pos,
                    f"attribute {name.lower()}{where} is of the generalized type "
                    f"{_type_text(node)}: only an ABSTRACT entity (not ABSTRACT "
                    "SUPERTYPE) may leave it uninstantiable",
                )

    def uninstantiable(self, entity: str) -> str | None:
        """Why no instance can have type `entity` (Annex B), or None."""
        key = entity.upper()
        if key in self._dead:
            return self._dead[key]
        self._dead[key] = None  # recursion guard (cyclic schemas)
        d = self.d
        closure = d.supertypes(key)
        why: str | None = None
        for x in sorted(closure):
            for expr in d.supertype_exprs(x):
                s = closure & annex_b.names(expr)
                clash = annex_b.conflict(expr, s)
                if clash is not None:
                    shown = ", ".join(n.lower() for n in sorted(s))
                    # one name: an AND forces a partner the ONEOF forbids, or
                    # the ONEOF lists it twice (Annex B steps j, k)
                    what = f"combining {shown}" if len(s) > 1 else f"{shown} altogether"
                    why = (
                        f"{x.lower()} declares {clash} for its subtypes, which "
                        f"excludes {what}"
                    )
                    break
            if why:
                break
        subs = d.direct_subtypes(key)
        if (
            why is None
            and d.abstract(key)
            and subs
            and all(self.uninstantiable(sub) is not None for sub in subs)
        ):
            why = "it is ABSTRACT and none of its subtypes can be instantiated"
        self._dead[key] = why
        return why

    def explicit_decl(self, entity: str, name: str) -> ex.ExplicitAttr | None:
        """The explicit declaration of `entity.name` (searching supertypes)."""
        for sup in self.d.supertypes(entity):
            decl = self.d.entities.get(sup)
            if decl is None:
                continue
            for group in decl.explicit:
                for a in group.names:
                    if a.entity is None and a.name.upper() == name.upper():
                        return group
        return None

    def attr_kind(self, entity: str, name: str) -> _Kind | None:
        """How `entity` itself declares `name` (not redeclarations), or None."""
        decl = self.d.entities.get(entity.upper())
        if decl is None:
            return None
        key = name.upper()
        refs: list[tuple[ex.AttrRef, _Kind]] = [
            (a, "explicit") for g in decl.explicit for a in g.names
        ]
        refs += [(der.target, "derived") for der in decl.derived]
        refs += [(inv.target, "inverse") for inv in decl.inverse]
        for ref, kind in refs:
            if ref.entity is None and ref.name.upper() == key:
                return kind
        return None

    def redeclares(self, entity: str, name: str) -> bool:
        """Whether `entity` declares or redeclares attribute `name` (9.2.3.4 d)."""
        key = name.upper()
        return any(
            info.name == key or (target is not None and target[1] == key)
            for info, target in self.d.own_attributes(entity)
        )

    def redeclarations(self, e: ex.EntityDecl) -> None:
        refs: list[tuple[ex.AttrRef, ex.TypeNode, bool | None, _Kind]] = [
            (a, g.type, g.optional, "explicit") for g in e.explicit for a in g.names
        ]
        refs += [(der.target, der.type, None, "derived") for der in e.derived]
        refs += [
            (inv.target, ex.NamedType(inv.entity), None, "inverse") for inv in e.inverse
        ]
        inherited: set[str] = set()
        for sup in e.subtype_of:
            if sup.upper() in self.d.entities:
                inherited |= self.d.attributes(sup).keys()
        for ref, new_type, optional, kind in refs:
            if ref.entity is None or ref.entity.upper() not in self.d.entities:
                continue
            qualifier, shown = ref.entity, f"{ref.entity}.{ref.name}"
            if ref.name.upper() in self.d.attributes(qualifier) and not self.redeclares(
                qualifier, ref.name
            ):
                self.illegal(
                    ref.pos,
                    f"SELF\\{shown}: {qualifier} neither declares nor redeclares "
                    f"{ref.name} (9.2.3.4 d)",
                )
            if ref.renamed is not None and ref.renamed.upper() in inherited:
                self.illegal(
                    ref.pos,
                    f"{shown} RENAMED {ref.renamed}: a supertype already has an "
                    f"attribute {ref.renamed} (9.2.3.4 f)",
                )
            owner = self.d.attribute_owner(qualifier, ref.name)
            was = self.attr_kind(owner, ref.name) if owner else None
            if (
                was is not None
                and was != kind
                and (was, kind) != ("explicit", "derived")
            ):
                self.illegal(
                    ref.pos,
                    f"{shown} is {_KIND_TEXT[was]}; a subtype cannot redeclare it as "
                    f"{_KIND_TEXT[kind]} (9.2.3.4)",
                )
                continue
            if kind == "inverse":
                continue
            original = self.explicit_decl(ref.entity, ref.name)
            old_type = self.d.attribute_type(ref.entity, ref.name)
            if original is not None:
                old_type = original.type
                if optional and not original.optional:
                    self.illegal(
                        ref.pos,
                        f"redeclaration makes the mandatory {ref.entity}.{ref.name} "
                        "OPTIONAL",
                    )
            if isinstance(old_type, Unbound):
                continue
            if not self.specializes(new_type, old_type):
                self.illegal(
                    ref.pos,
                    f"redeclared {ref.entity}.{ref.name} : {self.describe(new_type)} "
                    f"is not a specialization of {self.describe(old_type)}",
                )

    def specializes(self, new: ex.TypeNode | None, old: ex.TypeNode | None) -> bool:
        """False only when `new` is definitely not a specialization of `old`."""
        d = self.d
        kn, ko = d.kinds(new), d.kinds(old)
        if kn is None or ko is None:
            return True
        if not kn & ko:
            return False
        rn, ro = d.resolve(new), d.resolve(old)
        if isinstance(rn, ex.SimpleType) and isinstance(ro, ex.SimpleType):
            # old -> new pairs that widen instead of narrowing the type
            widening = {
                ("INTEGER", "REAL"),
                ("INTEGER", "NUMBER"),
                ("REAL", "NUMBER"),
                ("BOOLEAN", "LOGICAL"),
            }
            if (ro.name, rn.name) in widening:
                return False
            return rn.name != ro.name or self.width_specializes(rn, ro)
        if kn == ko == frozenset({"ENTITY"}):
            en, eo = d.entities_of(new), d.entities_of(old)
            if en and eo:
                # every value the new type allows is one the old allows
                return all(any(n in d.descendants(o) for o in eo) for n in en)
        if kn == ko == frozenset({"AGGREGATE"}):
            if (
                isinstance(rn, ex.AggregationType)
                and isinstance(ro, ex.AggregationType)
                and not self.aggregate_specializes(rn, ro)
            ):
                return False
            return self.specializes(d.element(new), d.element(old))
        return True

    def width_specializes(self, new: ex.SimpleType, old: ex.SimpleType) -> bool:
        """BINARY, STRING or REAL widths, FIXED or not (9.2.7)."""
        if old.width is None:
            return True  # BSR (length) and BSR are specializations of BSR
        fold = self.d.folder.fold
        wn = fold(new.width, no_variables) if new.width is not None else NOVALUE
        wo = fold(old.width, no_variables)
        if not _int(wo):
            return True
        if new.width is None or (old.fixed and not new.fixed):
            return False  # the variable or unbounded type is the general one
        if not _int(wn):
            return True
        n, o = cast("int", wn), cast("int", wo)
        return n == o if old.fixed else n <= o

    def aggregate_specializes(
        self, new: ex.AggregationType, old: ex.AggregationType
    ) -> bool:
        """Kind, UNIQUE, OPTIONAL and bounds of aggregates (9.2.7)."""
        if "AGGREGATE" in (new.kind, old.kind):
            return True  # generalized: the element type decides
        if new.kind != old.kind and (new.kind, old.kind) != ("SET", "BAG"):
            return False
        if old.unique and not new.unique and new.kind in ("LIST", "ARRAY"):
            return False
        if new.optional and not old.optional:
            return False
        if new.kind == "ARRAY":
            return True
        fold = self.d.folder.fold

        def bound(node: ex.Expr | None, default: float) -> float | None:
            """A bound's value; inf for `?`; None when not constant."""
            if node is None:
                return default
            if _indeterminate(node):
                return math.inf
            v = fold(node, no_variables)
            return float(cast("int", v)) if _int(v) else None

        b, t = bound(new.low, 0), bound(new.high, math.inf)
        lo, hi = bound(old.low, 0), bound(old.high, math.inf)
        # [b:t] within [l:u]: l <= b <= u and l <= t <= u
        return not any(
            x is not None and y is not None and x > y
            for x, y in ((lo, b), (b, hi), (lo, t), (t, hi))
        )

    def inverses(self, e: ex.EntityDecl) -> None:
        key = e.name.upper()
        d = self.d
        for inv in e.inverse:
            owner = (inv.attribute_entity or inv.entity).upper()
            if owner not in d.entities:
                continue
            shown = f"INVERSE {inv.target.visible_name}"
            infos = d.attributes(owner).get(inv.attribute.upper(), [])
            declaring = {i.declaring for i in infos}
            if len(declaring) > 1 and inv.attribute_entity is None:
                self.illegal(
                    inv.target.pos,
                    f"{shown}: {inv.entity}.{inv.attribute} is inherited from "
                    f"{' and '.join(sorted(n.lower() for n in declaring))}: qualify "
                    "it (entity.attribute, 9.2.1.3 d)",
                )
                continue
            was = self.attr_kind(declaring.pop(), inv.attribute) if declaring else None
            if was is not None and was != "explicit":
                self.illegal(
                    inv.target.pos,
                    f"{shown}: {inv.entity}.{inv.attribute} is {_KIND_TEXT[was]}, "
                    "not an explicit attribute (9.2.1.3 a)",
                )
                continue
            for sub in sorted(d.supertypes(inv.entity) & d.entities.keys()):
                if any(
                    der.target.name.upper() == inv.attribute.upper()
                    and der.target.entity is not None
                    for der in d.entities[sub].derived
                ):
                    self.illegal(
                        inv.target.pos,
                        f"{shown}: {sub.lower()} redeclares {inv.attribute} as a "
                        "derived attribute (9.2.1.3 c)",
                    )
            t = d.attribute_type(owner, inv.attribute)
            if isinstance(t, Unbound):
                continue
            for _ in range(8):  # nested aggregates: LIST OF LIST OF entity
                if self.d.kinds(t) != frozenset({"AGGREGATE"}):
                    break
                t = self.d.element(t)
            kinds = self.d.kinds(t)
            entities = self.d.entities_of(t)
            cannot = (kinds is not None and "ENTITY" not in kinds) or (
                bool(entities)
                and not any(self.d.related(x, key) for x in entities or ())
            )
            if cannot:
                self.illegal(
                    inv.target.pos,
                    f"INVERSE {inv.target.visible_name}: {inv.entity}.{inv.attribute} "
                    f"({self.describe(t)}) can never refer to a {e.name}",
                )

    # -- types ------------------------------------------------------------------
    def type_decl(self, t: ex.TypeDecl, outer: Sequence[_Frame]) -> None:
        self.where, self.hint = f"type {t.name}", t.pos
        key = t.name.upper()
        u = t.underlying
        if isinstance(u, ex.NamedType) and self.d.resolve(ex.NamedType(key)) is None:
            self.illegal(t.pos, f"type {t.name} is defined in terms of itself")
        if isinstance(u, ex.NamedType) and u.name.upper() in self.d.entities:
            self.illegal(
                t.pos,
                f"type {t.name} is an entity, {u.name}: only a defined type, not an "
                "entity, can be an underlying type (8.6.3)",
            )
        if isinstance(u, ex.SelectType | ex.EnumerationType):
            what = "SELECT" if isinstance(u, ex.SelectType) else "enumeration"
            for dup in _duplicates(u.items):
                self.illegal(t.pos, f"{what} item {dup} is listed twice")
            self.based_on(t, u)
            base = self.d.types.get(u.based_on.upper()) if u.based_on else None
            if (
                not u.extensible
                and not u.items
                and (base is None or type(base.underlying) is type(u))
            ):
                # 8.4.1 f/g, 8.4.2 e/f: only an EXTENSIBLE type may be empty
                clause = "(8.4.2 e, f)" if what == "SELECT" else "(8.4.1 f, g)"
                extra = " to its base" if u.based_on else ""
                self.illegal(
                    t.pos,
                    f"{what} {t.name} is not EXTENSIBLE, so it has to add items"
                    f"{extra} {clause}",
                )
        if isinstance(u, ex.EnumerationType) and t.where:
            self.illegal(t.pos, f"enumeration {t.name} has a WHERE rule (8.4.1 j)")
        if (  # rule 302 allows the keyword only after EXTENSIBLE
            isinstance(u, ex.SelectType)
            and u.extensible
            and u.based_on
            and not u.generic_entity
            and self.generic_entity(u.based_on.upper())
        ):
            self.illegal(
                t.pos,
                f"{t.name} extends the GENERIC_ENTITY SELECT {u.based_on}, so it "
                "has to be GENERIC_ENTITY too (8.4.2)",
            )
        if isinstance(u, ex.SelectType) and self.generic_entity(key):
            for item in u.items:
                if self.entities_only(item, set()) is False:
                    self.illegal(
                        t.pos,
                        f"{item} is not an entity type, but {t.name} is a "
                        "GENERIC_ENTITY SELECT",
                    )
        for dup in _duplicates(r.label for r in t.where):
            self.illegal(t.pos, f"rule label {dup} is used twice")
        frames = [*outer, {"SELF": _Var(ex.NamedType(t.name, t.name), "self")}]
        self.type_values(u, outer, t.pos)
        for rule in t.where:
            self.condition(rule.expr, frames, f"WHERE rule {rule.label}", where=True)
            if "SELF" not in ex.free_names(rule.expr):
                self.illegal(
                    rule.pos or t.pos,
                    f"domain rule {t.name}.{rule.label} does not refer to SELF (9.1 b)",
                )

    def based_on(self, t: ex.TypeDecl, u: ex.SelectType | ex.EnumerationType) -> None:
        if u.based_on is None:
            return
        base = self.d.types.get(u.based_on.upper())
        if base is None:
            return
        b = base.underlying
        if type(b) is not type(u):
            self.illegal(
                t.pos,
                f"{t.name} is BASED_ON {base.name}, which is not "
                f"{'a SELECT' if isinstance(u, ex.SelectType) else 'an enumeration'}",
            )
            return
        if isinstance(b, ex.SelectType | ex.EnumerationType) and not b.extensible:
            self.illegal(
                t.pos, f"{t.name} is BASED_ON {base.name}, which is not EXTENSIBLE"
            )
        if isinstance(u, ex.EnumerationType):
            inherited = self.enum_items(base.name, set())
            for item in u.items:
                if item.upper() in inherited:
                    self.illegal(t.pos, f"{item} is already an item of {base.name}")
        seen = {t.name.upper()}
        node: ex.TypeDecl | None = base
        while node is not None:
            if node.name.upper() in seen:
                self.illegal(t.pos, f"{t.name} is BASED_ON itself")
                return
            seen.add(node.name.upper())
            nu = node.underlying
            nxt = (
                nu.based_on
                if isinstance(nu, ex.SelectType | ex.EnumerationType)
                else None
            )
            node = self.d.types.get(nxt.upper()) if nxt else None

    def enum_items(self, name: str, seen: set[str]) -> set[str]:
        """Items of an enumeration and the types it is BASED_ON."""
        decl = self.d.types.get(name.upper())
        if decl is None or decl.name.upper() in seen:
            return set()
        seen.add(decl.name.upper())
        u = decl.underlying
        if not isinstance(u, ex.EnumerationType):
            return set()
        items = {i.upper() for i in u.items}
        if u.based_on:
            items |= self.enum_items(u.based_on, seen)
        return items

    def generic_entity(self, name: str) -> bool:
        """Whether a SELECT is (an extension of) a GENERIC_ENTITY SELECT."""
        seen: set[str] = set()
        key: str | None = name
        while key is not None and key not in seen:
            seen.add(key)
            decl = self.d.types.get(key)
            if decl is None or not isinstance(decl.underlying, ex.SelectType):
                return False
            if decl.underlying.generic_entity:
                return True
            based = decl.underlying.based_on
            key = based.upper() if based else None
        return False

    def entities_only(self, name: str, seen: set[str]) -> bool | None:
        """Whether every value of the named type is an entity instance.

        True for an entity, and for a SELECT whose own items all are (a
        `BASED_ON` base's items are not judged); `GENERIC_ENTITY` selects,
        or extensions of one, are entity-only by definition. False when some
        leaf is
        definitely not an entity (a simple, aggregate, enumeration or alias
        type); None when that cannot be told (an unknown name). A select of
        entity selects is how the modular APs extend `GENERIC_ENTITY` selects,
        e.g. `action_items_242 ... WITH (certification_item, ...)` in AP242.
        """
        key = name.upper()
        if key in self.d.entities or key in seen:
            return True
        seen.add(key)
        decl = self.d.types.get(key)
        if decl is None:
            return None
        u = decl.underlying
        if not isinstance(u, ex.SelectType):
            return False
        if self.generic_entity(key):
            return True
        result: bool | None = True
        for item in u.items:
            sub = self.entities_only(item, seen)
            if sub is False:
                return False
            if sub is None:
                result = None
        return result

    # -- algorithms -------------------------------------------------------------
    def algorithm(
        self,
        fn: ex.FunctionDecl | ex.ProcedureDecl,
        outer: Sequence[_Frame],
        functions: Mapping[str, ex.FunctionDecl],
        procedures: Mapping[str, ex.ProcedureDecl],
    ) -> None:
        is_function = isinstance(fn, ex.FunctionDecl)
        kind: Literal["function", "procedure"] = (
            "function" if is_function else "procedure"
        )
        self.where, self.hint = f"{kind} {fn.name}", fn.pos
        if is_function:
            for p in fn.params:
                if p.var:
                    self.illegal(
                        fn.pos,
                        f"VAR parameter {', '.join(p.names)} in a function "
                        "(only procedures have VAR parameters)",
                    )
        frame: _Frame = {}
        for p in fn.params:
            for n in p.names:
                frame[n.upper()] = _Var(p.type, "var_param" if p.var else "param")
        names = [n for p in fn.params for n in p.names]
        return_type = fn.return_type if isinstance(fn, ex.FunctionDecl) else None
        if isinstance(fn, ex.FunctionDecl) and not _always_returns(fn.body):
            self.illegal(
                fn.pos,
                f"function {fn.name} can end without a RETURN (9.5.1 a)",
            )
        outer_labels = self.labels
        self.labels = outer_labels | {
            n.label.upper()
            for p in fn.params
            for n in _generic_nodes(p.type)
            if n.label is not None
        }
        typed = [(f"the result of {fn.name}", return_type)] if return_type else []
        typed += [(f"local {lv.names[0]}", lv.type) for lv in fn.locals]
        for what, node in typed:
            self.labelled(what, node, fn.pos)
        self.body(
            fn.name, kind, names, frame, fn.declarations, fn.constants, fn.locals,
            fn.body, (), outer, functions, procedures, return_type,
            # Table 9: type labels are identifiers of the algorithm's scope
            implicit=sorted(self.labels - outer_labels),
        )  # fmt: skip
        self.labels = outer_labels

    def labelled(self, what: str, node: ex.TypeNode, pos: int) -> None:
        """A generalized result or local type refers to a parameter's label.

        9.5.3.1 b, 9.5.3.2 b, 9.5.3.3 b: AGGREGATE, GENERIC and
        GENERIC_ENTITY there need a type label reference, declared by a
        formal parameter (9.5.3.4).
        """
        for g in _generic_nodes(node):
            word = (
                "AGGREGATE"
                if isinstance(g, ex.AggregationType)
                else "GENERIC_ENTITY"
                if g.entity
                else "GENERIC"
            )
            if g.label is None:
                self.illegal(
                    pos, f"{what} is of type {word} without a type label (9.5.3)"
                )
            elif g.label.upper() not in self.labels:
                self.illegal(
                    pos,
                    f"{what}: type label {g.label} is not declared by a formal "
                    "parameter (9.5.3.4)",
                )

    def rule(self, r: ex.RuleDecl) -> None:
        self.where, self.hint = f"rule {r.name}", r.pos
        for lv in r.locals:
            for _ in _generic_nodes(lv.type):
                self.illegal(
                    r.pos,
                    f"local {lv.names[0]} of rule {r.name} is of a generalized type: "
                    "only functions and procedures have those (9.5.3)",
                )
                break
        self.populations = frozenset(n.upper() for n in r.entities)
        self.body(
            r.name, "rule", [], {}, r.declarations, r.constants, r.locals, r.body,
            r.where, [], {}, {}, None,
            # 10.3.11: the FOR list declares variables, WHERE rules labels
            implicit=[
                *r.entities,
                *{
                    w.label.upper()
                    for w in r.where
                    if not _SYNTHETIC_LABEL.fullmatch(w.label)
                },
            ],
        )  # fmt: skip
        self.populations = frozenset()

    def body(
        self,
        name: str,
        kind: Literal["function", "procedure", "rule"],
        names: list[str],
        frame: _Frame,
        declarations: Sequence[ex.Declaration],
        constants: Sequence[ex.ConstantDecl],
        locals_: Sequence[ex.LocalVar],
        statements: Sequence[ex.Stmt],
        where: Sequence[ex.DomainRule],
        outer: Sequence[_Frame],
        functions: Mapping[str, ex.FunctionDecl],
        procedures: Mapping[str, ex.ProcedureDecl],
        return_type: ex.TypeNode | None,
        implicit: Sequence[str] = (),
    ) -> None:
        nested = [d for d in declarations if isinstance(d, ex.EntityDecl | ex.TypeDecl)]
        if nested:
            # 10.2 d: an entity or type declared in the algorithm hides one of
            # the same name outside it, parameter and result types included
            saved = self.d, self.inference
            self.d = Declarations(
                {
                    **self.d.entities,
                    **{
                        d.name.upper(): d
                        for d in nested
                        if isinstance(d, ex.EntityDecl)
                    },
                },
                {
                    **self.d.types,
                    **{d.name.upper(): d for d in nested if isinstance(d, ex.TypeDecl)},
                },
                self.d.functions,
                self.d.procedures,
                self.d.constants,
                self.constraints,
            )
            self.inference = Inference(self.d)
            try:
                self.scoped_body(
                    name, kind, names, frame, declarations, constants, locals_,
                    statements, where, outer, functions, procedures, return_type,
                    implicit,
                )  # fmt: skip
            finally:
                self.d, self.inference = saved
            return
        self.scoped_body(
            name, kind, names, frame, declarations, constants, locals_,
            statements, where, outer, functions, procedures, return_type, implicit,
        )  # fmt: skip

    def scoped_body(
        self,
        name: str,
        kind: Literal["function", "procedure", "rule"],
        names: list[str],
        frame: _Frame,
        declarations: Sequence[ex.Declaration],
        constants: Sequence[ex.ConstantDecl],
        locals_: Sequence[ex.LocalVar],
        statements: Sequence[ex.Stmt],
        where: Sequence[ex.DomainRule],
        outer: Sequence[_Frame],
        functions: Mapping[str, ex.FunctionDecl],
        procedures: Mapping[str, ex.ProcedureDecl],
        return_type: ex.TypeNode | None,
        implicit: Sequence[str],
    ) -> None:
        all_names = [
            *names,
            *implicit,
            *(c.name for c in constants),
            *(n for lv in locals_ for n in lv.names),
            *(d.name for d in declarations),
        ]
        for dup in _duplicates(all_names):
            self.illegal(self.hint, f"{dup} is declared twice in {kind} {name}")
        funcs = dict(functions)
        procs = dict(procedures)
        for d in declarations:
            if isinstance(d, ex.FunctionDecl):
                funcs[d.name.upper()] = d
            elif isinstance(d, ex.ProcedureDecl):
                procs[d.name.upper()] = d
            if isinstance(d, ex.FunctionDecl | ex.ProcedureDecl):
                frame.setdefault(d.name.upper(), _Var(None, "function"))
        frames = [*outer, frame]
        where_name, hint = self.where, self.hint
        self.acyclic("constant", constants)
        self.acyclic("local", locals_)
        for node in [*(frame[n.upper()].type for n in names), return_type]:
            if node is not None:
                self.type_values(node, frames, hint)
        for d in declarations:
            match d:
                case ex.FunctionDecl() | ex.ProcedureDecl():
                    self.algorithm(d, frames, funcs, procs)
                case ex.EntityDecl():
                    self.entity(d, frames)
                case ex.TypeDecl():
                    self.type_decl(d, frames)
                case ex.SubtypeConstraintDecl():  # pragma: no cover - not local
                    self.subtype_constraint(d)
        self.where, self.hint = where_name, hint
        for c in constants:
            t = self.infer(c.value, frames, funcs)
            self.assignable(
                t, c.type, c.pos, f"constant {c.name}", c.value, funcs, frames
            )
            self.type_values(c.type, frames, c.pos)
            self.constant_value(c.name, c.value, c.type, frames, c.pos)
            frame[c.name.upper()] = _Var(c.type, "constant")
        for lv in locals_:
            self.type_values(lv.type, frames, self.hint)
            if lv.init is not None:
                t = self.infer(lv.init, frames, funcs)
                self.assignable(
                    t,
                    lv.type,
                    self.hint,
                    f"initial value of {lv.names[0]}",
                    lv.init,
                    funcs,
                    frames,
                )
            for n in lv.names:
                frame[n.upper()] = _Var(lv.type, "local")
        ctx = _Context(kind, return_type, 0, funcs, procs)
        self.statements(statements, frames, ctx)
        for rule in where:
            self.condition(
                rule.expr, frames, f"WHERE rule {rule.label}", funcs, where=True
            )
        for dup in _duplicates(r.label for r in where):
            self.illegal(self.hint, f"rule label {dup} is used twice")

    # -- statements -------------------------------------------------------------
    def statements(
        self, body: Iterable[ex.Stmt], frames: Sequence[_Frame], ctx: _Context
    ) -> None:
        for s in body:
            self.statement(s, frames, ctx)

    def statement(self, s: ex.Stmt, frames: Sequence[_Frame], ctx: _Context) -> None:
        infer = self.infer
        f = ctx.functions
        match s:
            case ex.Assignment(target=target, value=value, pos=pos):
                self.assignment_target(target, frames, pos)
                self.element_targets(target, frames, f, pos)
                root = _root(target)
                builtin = (  # reported by assignment_target alone
                    isinstance(root, ex.Name)
                    and root.name.upper() in ex.BUILTIN_CONSTANTS
                    and self.find(frames, root.name) is None
                )
                self.assignable(
                    infer(value, frames, f),
                    None if builtin else infer(target, frames, f, target=True),
                    pos,
                    "assignment",
                    # `x\e := ...` replaces one partial value (13.3.2)
                    None if isinstance(target, ex.GroupQualifier) else value,
                    f,
                    frames,
                )
            case ex.ProcedureCall(name=name, args=args, pos=pos):
                self.procedure_call(name, args, pos, frames, ctx)
            case ex.If(condition=cond, then=then, otherwise=otherwise):
                self.condition(cond, frames, "IF condition", f)
                self.statements(then, frames, ctx)
                self.statements(otherwise, frames, ctx)
            case ex.Case(
                selector=selector, actions=actions, otherwise=otherwise, pos=pos
            ):
                st = infer(selector, frames, f)
                for labels, action in actions:
                    for label in labels:
                        lt = infer(label, frames, f)
                        # 13.4: compatible with the selector (12.11)
                        if not (self.d.compatible(lt, st) or self.d.compatible(st, lt)):
                            self.mismatch(
                                pos,
                                f"CASE label of type {self.describe(lt)} cannot "
                                f"match a {self.describe(st)} selector (13.4)",
                            )
                    self.statement(action, frames, ctx)
                if otherwise is not None:
                    self.statement(otherwise, frames, ctx)
            case ex.Compound(body=body):
                self.statements(body, frames, ctx)
            case ex.Repeat():
                self.repeat(s, frames, ctx)
            case ex.Alias(name=name, target=target, body=body, pos=pos):
                self.alias_target(target, frames, pos)
                t = infer(target, frames, f)
                inner = [*frames, {name.upper(): _Var(t, "alias")}]
                self.statements(body, inner, ctx)
            case ex.Return(value=value, pos=pos):
                self.return_(value, pos, frames, ctx)
            case ex.Escape(pos=pos) | ex.Skip(pos=pos):
                if ctx.loops == 0:
                    word = "ESCAPE" if isinstance(s, ex.Escape) else "SKIP"
                    self.illegal(pos, f"{word} outside a REPEAT statement")
            case _:
                pass

    def repeat(self, s: ex.Repeat, frames: Sequence[_Frame], ctx: _Context) -> None:
        f = ctx.functions
        for bound in (s.start, s.stop, s.step):
            if bound is not None:
                t = self.infer(bound, frames, f)
                kinds = self.d.kinds(t)
                if kinds is not None and "NUMBER" not in kinds:
                    self.mismatch(
                        s.pos, f"REPEAT bound must be a number, not {self.describe(t)}"
                    )
        if s.step is not None and self.d.folder.fold(s.step, self.lookup(frames)) == 0:
            self.report("value", s.pos, "REPEAT ... BY 0 is never executed (13.9.1 d)")
        inner = list(frames)
        if s.variable:
            inner.append({s.variable.upper(): _Var(INTEGER, "loop")})
        if s.while_ is not None:
            self.condition(s.while_, inner, "WHILE condition", f)
        if s.until is not None:
            self.condition(s.until, inner, "UNTIL condition", f)
        loop = _Context(ctx.kind, ctx.return_type, ctx.loops + 1, f, ctx.procedures)
        self.statements(s.body, inner, loop)

    def return_(
        self,
        value: ex.Expr | None,
        pos: int,
        frames: Sequence[_Frame],
        ctx: _Context,
    ) -> None:
        if ctx.kind == "function":
            if value is None:
                self.illegal(pos, "RETURN in a function needs a value")
                return
            t = self.infer(value, frames, ctx.functions)
            self.assignable(
                t, ctx.return_type, pos, "RETURN value", value, ctx.functions, frames
            )
        elif ctx.kind == "rule":
            self.illegal(pos, "RETURN in a rule: only a FUNCTION or PROCEDURE (13.10)")
            if value is not None:
                self.infer(value, frames, ctx.functions)
        elif value is not None:
            self.illegal(pos, f"RETURN with a value in a {ctx.kind}")
            self.infer(value, frames, ctx.functions)

    def element_targets(
        self,
        target: ex.Expr,
        frames: Sequence[_Frame],
        functions: Mapping[str, ex.FunctionDecl],
        pos: int,
    ) -> None:
        """13.3.2 "Element qualified": ARRAY, BINARY, LIST or STRING only."""
        node = target
        while isinstance(
            node, ex.AttributeQualifier | ex.GroupQualifier | ex.IndexQualifier
        ):
            if isinstance(node, ex.IndexQualifier) and node.high is None:
                t = self.inference.infer(
                    node.base, self.lookup(frames), None, functions, target=True
                )
                r = self.d.resolve(t)
                if isinstance(r, ex.AggregationType) and r.kind in ("BAG", "SET"):
                    self.illegal(
                        pos,
                        f"cannot assign to an element of {self.describe(t)}: only "
                        "of an ARRAY, BINARY, LIST or STRING (13.3.2)",
                    )
            node = node.base

    def alias_target(self, target: ex.Expr, frames: Sequence[_Frame], pos: int) -> None:
        """13.2, rule 174: ALIAS renames a (qualified) parameter or variable."""
        root = _root(target)
        if not isinstance(root, ex.Name):
            return  # not grammatical: the parser reports it
        var = self.find(frames, root.name)
        if var is not None:
            if var.role in ("param", "var_param", "local", "alias", "loop"):
                return
            what = {"self": "SELF", "function": "function or procedure"}.get(
                var.role, f"{var.role} {root.name}"
            )
        elif root.name.upper() in self.d.constants:
            what = f"constant {root.name}"
        else:
            kind = self.declared_as(root.name)
            if kind is None:
                return
            what = f"{kind} {root.name}"
        self.illegal(pos, f"ALIAS FOR the {what}: only a parameter or variable (13.2)")

    def assignment_target(
        self, target: ex.Expr, frames: Sequence[_Frame], pos: int
    ) -> None:
        root = _root(target)
        if not isinstance(root, ex.Name):
            self.illegal(pos, "the target of an assignment must be a variable")
            return
        var = self.find(frames, root.name)
        if var is not None:
            if var.role not in _ASSIGNABLE:
                what = {
                    "constant": "constant",
                    "loop": "REPEAT loop variable",
                    "attribute": "attribute",
                    "self": "SELF",
                    "function": "function or procedure",
                }.get(var.role, var.role)
                self.illegal(pos, f"cannot assign to the {what} {root.name}")
        elif root.name.upper() in ("SELF", "PI", "CONST_E", "TRUE", "FALSE", "UNKNOWN"):
            self.illegal(pos, f"cannot assign to {root.name}")
        elif root.name.upper() in self.d.constants:
            self.illegal(pos, f"cannot assign to the constant {root.name}")
        else:
            kind = self.declared_as(root.name)
            if kind is not None:
                self.illegal(
                    pos,
                    f"cannot assign to the {kind} {root.name}: only a variable or "
                    "parameter can be assigned (13.3.1)",
                )

    def declared_as(self, name: str) -> str | None:
        """What a name that is no variable denotes (None: unknown)."""
        key = name.upper()
        d = self.d
        if key in self.populations:
            return None  # 9.6: a RULE's population is a local variable
        for what, table in (
            ("function", d.functions),
            ("procedure", d.procedures),
            ("entity", d.entities),
            ("type", d.types),
        ):
            if key in table:
                return what
        return "enumeration item" if key in d.enum_owner else None

    def procedure_call(
        self,
        name: str,
        args: tuple[ex.Expr, ...],
        pos: int,
        frames: Sequence[_Frame],
        ctx: _Context,
    ) -> None:
        key = name.upper()
        types = [self.infer(a, frames, ctx.functions) for a in args]
        proc = ctx.procedures.get(key) or self.d.procedures.get(key)
        if proc is not None and self.lookup(frames)(key) is not UNBOUND:
            self.illegal(
                pos,
                f"{proc.name} cannot be called here: a variable of that name "
                "hides the procedure (10.2 d)",
            )
            return
        formals: list[tuple[ex.TypeNode | None, bool]]
        if proc is not None:
            formals = [(p.type, p.var) for p in proc.params for _ in p.names]
        elif key in BUILTIN_PROCEDURE_SIGNATURES:
            kinds = BUILTIN_PROCEDURE_SIGNATURES[key]
            formals = [(None, i == 0) for i in range(len(kinds))]
            for i, (allowed, actual) in enumerate(zip(kinds, types, strict=False)):
                k = self.d.kinds(actual)
                if allowed is not None and k is not None and not k & allowed:
                    self.mismatch(
                        pos,
                        f"argument {i + 1} of {key} needs "
                        f"{' or '.join(sorted(allowed))}, not {self.describe(actual)}",
                    )
            self.list_procedure(key, types, pos)
            self.list_position(key, args, pos, frames)
        else:
            return
        if len(formals) != len(args):
            self.illegal(
                pos, f"{name} takes {len(formals)} argument(s), not {len(args)}"
            )
            return
        for i, (arg, actual, (formal, var)) in enumerate(
            zip(args, types, formals, strict=True)
        ):
            if var:
                root = _root(arg)
                found = (
                    self.find(frames, root.name) if isinstance(root, ex.Name) else None
                )
                if found is not None and found.role == "loop":
                    self.illegal(
                        pos,
                        f"argument {i + 1} of {name} is a VAR parameter: the REPEAT "
                        "loop variable shall not be modified (13.9.1 f)",
                    )
                elif found is None or found.role not in _ASSIGNABLE:
                    self.illegal(
                        pos,
                        f"argument {i + 1} of {name} is a VAR parameter and needs "
                        "a variable",
                    )
            if formal is not None:
                self.assignable(
                    actual,
                    formal,
                    pos,
                    f"argument {i + 1} of {name}",
                    arg,
                    ctx.functions,
                    frames,
                )

    def list_procedure(
        self, key: str, types: Sequence[ex.TypeNode | None], pos: int
    ) -> None:
        """16.1/16.2: INSERT and REMOVE take a LIST; INSERT one of its elements."""
        clause = "16.1" if key == "INSERT" else "16.2"
        if not types:
            return
        r = self.d.resolve(types[0])
        if isinstance(r, ex.AggregationType) and r.kind not in ("LIST", "AGGREGATE"):
            self.mismatch(
                pos,
                f"argument 1 of {key} needs a LIST, not {self.describe(types[0])} "
                f"({clause})",
            )
            return
        element = self.d.element(types[0])
        if (
            key == "INSERT"
            and len(types) > 1
            and element is not None
            and not self.d.compatible(types[1], element)
        ):
            self.mismatch(
                pos,
                f"argument 2 of INSERT: {self.describe(types[1])} is not "
                f"compatible with the elements of {self.describe(types[0])} "
                "(16.1 b)",
            )

    def list_position(
        self, key: str, args: tuple[ex.Expr, ...], pos: int, frames: Sequence[_Frame]
    ) -> None:
        """16.1/16.2 Conditions on a constant position: 0 <= P, or 1 <= P.

        The upper limit is SIZEOF(L): a run-time matter.
        """
        index = 2 if key == "INSERT" else 1
        if len(args) <= index:
            return
        lookup = self.lookup(frames)
        self.inference.value_into(
            args[index], INTEGER, pos, f"argument {index + 1} of {key}", self.report,
            lookup,
        )  # fmt: skip
        p = self.d.folder.fold(args[index], lookup)
        low = 0 if key == "INSERT" else 1
        if isinstance(p, int | float) and not isinstance(p, bool) and p < low:
            clause = "16.1" if key == "INSERT" else "16.2"
            self.report(
                "value",
                pos,
                f"{key} position {p}: the condition is {low} <= P <= SIZEOF(L) "
                f"({clause})",
            )

    # -- subtype constraints ----------------------------------------------------
    def subtype_constraint(self, sc: ex.SubtypeConstraintDecl) -> None:
        self.where, self.hint = f"subtype_constraint {sc.name}", sc.pos
        key = sc.entity.upper()
        if key not in self.d.entities:
            return
        below = self.d.descendants(key) - {key}
        named = [*sc.total_over]
        if sc.expr is not None:
            named += [r.name for r in ex.supertype_names(sc.expr)]
        for n in named:
            if n.upper() in self.d.entities and n.upper() not in below:
                self.illegal(sc.pos, f"{n} is not a subtype of {sc.entity}")
        direct = self.d.direct_subtypes(key)
        for n in sc.total_over:
            if n.upper() in below and n.upper() not in direct:
                self.illegal(
                    sc.pos,
                    f"TOTAL_OVER names {n}, which is not a direct subtype of "
                    f"{sc.entity} (9.7.2 a)",
                )


def _common_type(infos: Sequence[AttrInfo]) -> ex.TypeNode | None:
    """An attribute's type, or None when several entities declare the name."""
    return infos[0].type if len({i.declaring for i in infos}) == 1 else None


def _check(file: ex.ExpressFile, codes: frozenset[str]) -> list[ex.ExpressIssue]:
    issues: list[ex.ExpressIssue] = []
    for schema in file.schemas:
        issues.extend(_Analyser(file, schema, codes).run())
    issues.sort(key=lambda i: (i.line, i.column))
    return issues


def check_semantics(file: ex.ExpressFile) -> list[ex.ExpressIssue]:
    """`check_legality`, `check_types` and `check_values` in one pass.

    Args:
        file: A parsed file.

    Returns:
        `"illegal"`, `"uninstantiable"`, `"type"` and `"value"` issues, in
        source order.
    """
    return _check(file, frozenset({"illegal", "uninstantiable", "type", "value"}))


def check_values(file: ex.ExpressFile) -> list[ex.ExpressIssue]:
    """Check constant expressions (Part 11 value checking).

    Everything computable without data is evaluated: aggregate bounds
    (lower above upper, negative lower bounds), STRING/BINARY widths and REAL
    precisions, division by a constant zero, constant indexes outside known
    bounds, negative repetition counts, `REPEAT ... BY 0`, constants that do
    not fit their declared type (bounds, widths, the type's domain rules),
    and WHERE rules that are always FALSE.

    Args:
        file: A parsed file.

    Returns:
        `code == "value"` issues, in source order.
    """
    return _check(file, frozenset({"value"}))


def check_legality(file: ex.ExpressFile) -> list[ex.ExpressIssue]:
    """Check the rules of ISO 10303-11 that need no type inference.

    See the module docstring for the list. Run `check_references` first:
    unresolved names are skipped here.

    Args:
        file: A parsed file.

    Returns:
        `code == "illegal"` issues, in source order.
    """
    return _check(file, frozenset({"illegal", "uninstantiable"}))


def check_types(file: ex.ExpressFile) -> list[ex.ExpressIssue]:
    """Type-check every expression and statement (Part 11 type checking).

    Only definite errors are reported; see the module docstring.

    Args:
        file: A parsed file.

    Returns:
        `code == "type"` issues, in source order.
    """
    return _check(file, frozenset({"type"}))


def _generalized(node: ex.TypeNode) -> bool:
    """Whether a type is or contains a generalized type (8.5)."""
    match node:
        case ex.GenericType():
            return True
        case ex.AggregationType(kind=kind, element=element):
            return kind == "AGGREGATE" or _generalized(element)
    return False


def _type_text(node: ex.TypeNode) -> str:
    match node:
        case ex.GenericType(entity=entity, label=label):
            word = "GENERIC_ENTITY" if entity else "GENERIC"
            return f"{word}:{label}" if label else word
        case ex.AggregationType(text=text) if text:
            return text
    return getattr(node, "text", "") or type(node).__name__
