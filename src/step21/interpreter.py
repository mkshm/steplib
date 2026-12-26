"""An EXPRESS (ISO 10303-11) interpreter over a Part 21 model.

`Interpreter` evaluates `step21.express` syntax trees against the instances of
a `StepModel`: the expression language (clause 12) with three-valued logic and
indeterminate (`?`) values, the statements (clause 13), schema functions and
procedures, the built-in functions and procedures (clauses 15-16), entity
constructors and the `||` operator, and the computation of `DERIVE` and
`INVERSE` attributes. `step21.where` uses it to check WHERE rules, type domain
rules and global rules.

Runtime values:

- INTEGER/REAL as `int`/`float`, STRING as `str`, BINARY as `Bits`;
- LOGICAL/BOOLEAN as `True`/`False`/`UNKNOWN`; indeterminate (`?`) as `None`;
- enumeration items as `EnumValue`;
- values of defined types as `Typed` (so `TYPEOF` can see the type);
- aggregates as `Agg` (kind, items, index base, declared bounds);
- entity instances as `ModelEntity` (an instance of the model) or
  `NewEntity` (built by entity constructors);
- `TYPEOF`/`ROLESOF` results as `NameSet`, whose strings compare without the
  schema-name prefix (`'S1.POINT'` matches `'S2.POINT'`), so rules written
  against one AP long form work with a merged schema.

Anything the interpreter cannot do raises `EvalError`; callers treat that as
"not evaluated", never as a violation.
"""

from __future__ import annotations

import decimal
import functools
import math
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, cast, override

from . import annex_b
from . import express as ex
from .express_types import (
    BUILTIN_CONDITIONS,
    UNBOUND,
    Declarations,
    Inference,
    Lookup,
    Unbound,
)
from .model import (
    Binary,
    ConstantRef,
    Derived,
    EntityInstance,
    EntityRef,
    Enumeration,
    Omitted,
    Parameter,
    StepModel,
    TypedParameter,
    ValueRef,
)
from .schema import AttributeDef, InverseAttribute, Schema, _entity_def

__all__ = [
    "UNKNOWN",
    "Agg",
    "Bits",
    "Entity",
    "EnumValue",
    "EvalError",
    "Interpreter",
    "ModelEntity",
    "NameSet",
    "NewEntity",
    "Typed",
    "Unknown",
]


class EvalError(Exception):
    """The interpreter cannot evaluate this (unsupported, ill-typed, too long)."""


class _AmbiguousAttribute(EvalError):
    """Several of an instance's types declare the attribute name."""


class _Budget(EvalError):
    """The evaluation step budget was exhausted."""


class Unknown:
    """The LOGICAL value UNKNOWN (a singleton)."""

    _instance: Unknown | None = None

    def __new__(cls) -> Unknown:
        """Return the single UNKNOWN instance."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "UNKNOWN"


#: The LOGICAL value UNKNOWN.
UNKNOWN: Final = Unknown()

type Logical = bool | Unknown


@dataclass(frozen=True, slots=True)
class Bits:
    """A BINARY value as a string of `0`/`1`."""

    bits: str


@dataclass(frozen=True, slots=True)
class EnumValue:
    """An enumeration item.

    Attributes:
        item: The upper-cased item name.
        type: The upper-cased enumeration type, when known.
    """

    item: str
    type: str | None = None


@dataclass(frozen=True, slots=True)
class Typed:
    """A value of a (non-SELECT) defined type, e.g. `LENGTH_MEASURE(5.0)`."""

    type: str
    value: object


@dataclass(eq=False, slots=True)
class Agg:
    """An aggregate value.

    Attributes:
        items: The elements (mutable: `INSERT`/`REMOVE` change them in place).
        kind: `LIST`, `SET`, `BAG` or `ARRAY`.
        low: Index of the first element (ARRAY lower bound; 1 otherwise).
        bound_lo: Declared lower bound (for `LOBOUND`), if known.
        bound_hi: Declared upper bound (for `HIBOUND`), if known.
    """

    items: list[object]
    kind: str = "LIST"
    low: int = 1
    bound_lo: int | None = None
    bound_hi: int | None = None

    def copy(self) -> Agg:
        """A shallow copy (EXPRESS assignment copies aggregate values)."""
        return Agg(list(self.items), self.kind, self.low, self.bound_lo, self.bound_hi)


@dataclass(eq=False, slots=True)
class NameSet(Agg):
    """A `TYPEOF`/`ROLESOF` result: strings compared without the schema prefix.

    Attributes:
        segments: How many trailing `.`-separated segments identify a name
            (1 for type names, 2 for `ENTITY.ATTR` roles).
    """

    segments: int = 1
    _keys: tuple[int, frozenset[str]] | None = None

    @override
    def copy(self) -> NameSet:
        """A copy that still compares names without their schema prefix."""
        return NameSet(
            list(self.items),
            self.kind,
            self.low,
            self.bound_lo,
            self.bound_hi,
            segments=self.segments,
        )

    def key(self, text: str) -> str:
        """The comparison key of a qualified name."""
        return _name_key(text, self.segments)

    def key_set(self) -> frozenset[str]:
        """Keys of all members (cached until the member count changes)."""
        cached = self._keys
        if cached is None or cached[0] != len(self.items):
            keys = frozenset(
                _name_key(s, self.segments) for s in self.items if isinstance(s, str)
            )
            cached = (len(self.items), keys)
            self._keys = cached
        return cached[1]


@functools.lru_cache(maxsize=65536)
def _name_key(text: str, segments: int) -> str:
    return ".".join(text.upper().split(".")[-segments:])


class Entity:
    """An entity instance value (abstract)."""

    __slots__ = ()

    def types(self) -> frozenset[str]:
        """Upper-cased entity types the instance belongs to."""
        raise NotImplementedError  # pragma: no cover - abstract


class ModelEntity(Entity):
    """An instance of the model being checked."""

    __slots__ = ("_types", "inst")

    def __init__(self, inst: EntityInstance, types: frozenset[str]) -> None:
        self.inst = inst
        self._types = types

    @override
    def types(self) -> frozenset[str]:
        return self._types

    def __repr__(self) -> str:
        return f"#{self.inst.id}"


class NewEntity(Entity):
    """An instance built by entity constructors (and `||`).

    Attributes:
        partials: Upper-cased entity name -> its own explicit attribute values.
    """

    __slots__ = ("_types", "partials")

    def __init__(
        self, partials: dict[str, list[object]], types: frozenset[str]
    ) -> None:
        self.partials = partials
        self._types = types

    @override
    def types(self) -> frozenset[str]:
        return self._types

    def __repr__(self) -> str:
        return "(" + " ".join(self.partials) + ")"


@dataclass(slots=True)
class _GroupView:
    r"""`instance\entity` - attribute access restricted to one supertype."""

    entity: Entity
    group: str


class _Return(Exception):
    def __init__(self, value: object) -> None:
        self.value = value


class _Escape(Exception):
    pass


class _SkipIteration(Exception):
    pass


@dataclass(slots=True)
class _Env:
    """A scope: variables, nested functions/procedures, entity context."""

    vars: dict[str, object] = field(default_factory=dict)
    parent: _Env | None = None
    types: dict[str, ex.TypeNode] = field(default_factory=dict)  # declared types
    functions: dict[str, ex.FunctionDecl] = field(default_factory=dict)
    procedures: dict[str, ex.ProcedureDecl] = field(default_factory=dict)
    # entities declared in an algorithm or rule (10.3.6, 10.3.11)
    entities: dict[str, ex.EntityDecl] = field(default_factory=dict)
    entity: Entity | None = None  # bare attribute names resolve against this
    owner: str | None = None  # ... in the scope of this entity declaration
    # QUERY/ALIAS variables: (expression, its env, element-of?) for static typing
    static: dict[str, tuple[ex.Expr, _Env, bool]] = field(default_factory=dict)

    def find(self, key: str) -> _Env | None:
        env: _Env | None = self
        while env is not None:
            if key in env.vars:
                return env
            env = env.parent
        return None

    def function(self, key: str) -> ex.FunctionDecl | None:
        env: _Env | None = self
        while env is not None:
            if key in env.functions:
                return env.functions[key]
            env = env.parent
        return None

    def procedure(self, key: str) -> ex.ProcedureDecl | None:
        env: _Env | None = self
        while env is not None:
            if key in env.procedures:
                return env.procedures[key]
            env = env.parent
        return None

    def entity_decl(self, key: str) -> ex.EntityDecl | None:
        """An entity declared in an enclosing algorithm or rule, if any."""
        env: _Env | None = self
        while env is not None:
            if key in env.entities:
                return env.entities[key]
            env = env.parent
        return None

    def declaring(self, fn: ex.FunctionDecl | ex.ProcedureDecl) -> _Env | None:
        """The scope that declares `fn`: its body sees that scope's names."""
        env: _Env | None = self
        while env is not None:
            if env.functions.get(fn.name.upper()) is fn:
                return env
            if env.procedures.get(fn.name.upper()) is fn:
                return env
            env = env.parent
        return None

    def context_entity(self) -> Entity | None:
        env: _Env | None = self
        while env is not None:
            if env.entity is not None:
                return env.entity
            env = env.parent
        return None

    def context_owner(self) -> str | None:
        """The entity whose declaration (WHERE/DERIVE) is being evaluated."""
        env: _Env | None = self
        while env is not None:
            if env.entity is not None:
                return env.owner
            env = env.parent
        return None


# --------------------------------------------------------------------------
# Value helpers
# --------------------------------------------------------------------------


def _plain(v: object) -> object:
    while isinstance(v, Typed):
        v = v.value
    return v


def _entity_of(v: object) -> Entity | None:
    """The entity instance `v` is (through `Typed` wrappers), else None."""
    p = _plain(v)
    return p if isinstance(p, Entity) else None


def _holds(items: list[object], e: Entity | None) -> bool:
    """Some element of `items` is `e`, an instance or `?`, through `Typed`.

    `instance_eq` of an entity is identity, so this is exact; `in` scans in
    C (no element's `==` is TRUE against an entity or None but itself), and
    only an aggregate holding `Typed` values (which may wrap either) is
    walked.
    """
    return e in items or (
        Typed in map(type, items) and any(_plain(y) is e for y in items)
    )


def _is_num(v: object) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def _is_logical(v: object) -> bool:
    return isinstance(v, bool) or v is UNKNOWN


def _logical(v: object, what: str) -> Logical:
    """A LOGICAL operand; indeterminate counts as UNKNOWN."""
    v = _plain(v)
    if v is None:
        return UNKNOWN
    if isinstance(v, bool | Unknown):
        return v
    raise EvalError(f"{what} needs a LOGICAL operand, got {_kind(v)}")


def _kind(v: object) -> str:
    v = _plain(v)
    match v:
        case None:
            return "?"
        case bool() | Unknown():
            return "LOGICAL"
        case int():
            return "INTEGER"
        case float():
            return "REAL"
        case str():
            return "STRING"
        case Bits():
            return "BINARY"
        case EnumValue():
            return "ENUMERATION"
        case Agg():
            return v.kind
        case Entity():
            return "entity"
    return type(v).__name__


def _and(a: Logical, b: Logical) -> Logical:
    if a is False or b is False:
        return False
    if a is UNKNOWN or b is UNKNOWN:
        return UNKNOWN
    return True


def _or(a: Logical, b: Logical) -> Logical:
    if a is True or b is True:
        return True
    if a is UNKNOWN or b is UNKNOWN:
        return UNKNOWN
    return False


def _not(a: Logical) -> Logical:
    return UNKNOWN if a is UNKNOWN else (not a)


_LOGICAL_ORDER = {False: 0, UNKNOWN: 1, True: 2}


_LIKE_CLASSES: Final[dict[str, Callable[[str], bool]]] = {
    "@": lambda c: c.isascii() and c.isalpha(),
    "^": lambda c: c.isascii() and c.isupper(),
    "?": lambda c: True,
    "#": lambda c: c in "0123456789",
}


def _like_tokens(pattern: str) -> list[tuple[str, Callable[[str], bool]]]:
    """Table 11 tokens: (`one`, test) for one character, or `&`/`*`/`$`."""
    tokens: list[tuple[str, Callable[[str], bool]]] = []
    i = 0
    while i < len(pattern):
        negated = pattern[i] == "!"
        if negated:
            i += 1
            if i == len(pattern):
                raise EvalError("LIKE pattern ends in the negation character !")
        c = pattern[i]
        if c == "\\" and i + 1 < len(pattern):  # a pattern escape sequence
            test = _is_char(pattern[i + 1])
            i += 2
        elif c in "&*$":
            if negated:
                raise EvalError(f"LIKE: the negation of {c} is not defined (Table 11)")
            tokens.append((c, _LIKE_CLASSES["?"]))
            i += 1
            continue
        else:
            test = _LIKE_CLASSES.get(c) or _is_char(c)
            i += 1
        tokens.append(("one", _negation(test) if negated else test))
    return tokens


def _is_char(char: str) -> Callable[[str], bool]:
    def test(x: str) -> bool:
        return x == char

    return test


def _negation(test: Callable[[str], bool]) -> Callable[[str], bool]:
    def negated(x: str) -> bool:
        return not test(x)

    return negated


def _like(text: str, pattern: str) -> bool:
    r"""Match `text` against a LIKE pattern (Part 11 12.2.5, Table 11).

    `@` letter, `^` upper-case letter, `?` any character, `#` digit, `&` the
    rest of the string, `$` a substring up to and including a space (or to
    the end), `*` any number of characters; `\` escapes the next character
    and `!` negates the next one (any character, Table 11 NOTE). A negated
    `&`, `*` or `$` is not defined and raises `EvalError`.
    """
    tokens = _like_tokens(pattern)

    @functools.cache
    def match(t: int, k: int) -> bool:
        if k == len(tokens):
            return t == len(text)
        kind, test = tokens[k]
        if kind == "one":
            return t < len(text) and test(text[t]) and (match(t + 1, k + 1))
        if kind == "&":
            return match(len(text), k + 1)
        if kind == "*":
            return any(match(u, k + 1) for u in range(t, len(text) + 1))
        space = text.find(" ", t)  # `$`: to a space (included) or the end
        return match(len(text) if space < 0 else space + 1, k + 1)

    return match(0, 0)


def _num(v: object, what: str) -> int | float:
    """A numeric operand (indeterminate excluded); EvalError otherwise."""
    v = _plain(v)
    if isinstance(v, int | float) and not isinstance(v, bool):
        return v
    raise EvalError(f"{what} needs a number, got {_kind(v)}")


def _round_real(x: float, p: int) -> float:
    """`x` to `p` significant digits by 12.1's rounding algorithm.

    The digit after the `p`th decides: 5-9 round a positive number up, 6-9 a
    negative one (in magnitude), so 0.5 becomes 1 and -0.5 becomes 0.
    """
    if x == 0 or not math.isfinite(x):
        return x
    d = decimal.Decimal(repr(abs(x)))
    digits = "".join(map(str, d.as_tuple().digits)).lstrip("0")
    if len(digits) <= p:
        return x
    kept = int(digits[:p])
    if int(digits[p]) >= (5 if x > 0 else 6):
        kept += 1
    scaled = decimal.Decimal(kept).scaleb(d.adjusted() - p + 1)
    return float(scaled) if x > 0 else -float(scaled)


def _div_mod(op: str, x: float, y: float) -> int:
    """`x DIV y` / `x MOD y` (12.1): REAL operands are truncated first.

    For `y >= 0` the clause's rules (`(a DIV b)*b + a MOD b = a`, `a MOD b`
    of `b`'s sign and smaller than it) give floor division. For `y < 0` it
    writes `(a DIV b)*b - a MOD b = a`, which with the same sign rule gives
    neither floor nor truncation (`-7 DIV -2 = 4`): doubtful, so such a
    quotient that is not exact raises `EvalError` (the result is not used).
    """
    a, b = int(x), int(y)  # 12.1: "truncated to an INTEGER"
    if b == 0:
        raise ZeroDivisionError("integer division or modulo by zero")
    if b < 0 and a % b:
        raise EvalError(f"{a} {op} {b}: 12.1's rule for a negative divisor is doubtful")
    return a // b if op == "DIV" else a % b


def _size(v: object) -> int:
    """How many elements an aggregate operand holds (0 for anything else)."""
    items = getattr(v, "items", None)
    return len(items) if isinstance(items, list | set | frozenset | tuple) else 0


def _int_of(v: object, what: str) -> int:
    v = _plain(v)
    if isinstance(v, int) and not isinstance(v, bool):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    raise EvalError(f"{what} needs an INTEGER, got {_kind(v)}")


# --------------------------------------------------------------------------
# The interpreter
# --------------------------------------------------------------------------


class Interpreter:
    """Evaluates EXPRESS against one model and schema.

    Args:
        model: The instances.
        schema: The schema (its `express` tree supplies functions, procedures,
            constants and rules).
        budget: Evaluation steps allowed per `run` before giving up.
    """

    def __init__(self, model: StepModel, schema: Schema, budget: int = 500_000) -> None:
        self.model = model
        self.schema = schema
        self.budget = budget
        self.steps = 0
        self.prefix = (schema.name or "SCHEMA").upper()
        self._closures: dict[int, frozenset[str] | None] = {}
        self._entities: dict[int, ModelEntity] = {}
        self._derived: dict[tuple[int, str], object] = {}
        self._derived_active: set[tuple[int, str]] = set()
        self._constants: dict[str, object] = {}
        self._populations: dict[str, Agg] = {}
        self._users: dict[int, list[tuple[int, str, str]]] | None = None
        self._selects_of: dict[str, frozenset[str]] = {}
        self._typeof_cache: dict[int, NameSet] = {}
        self._renames: dict[str, frozenset[str]] | None = None
        self._memo: dict[tuple[object, ...], object] = {}
        self._static: tuple[Declarations, Inference] | None = None
        self._domain_rules: dict[tuple[str, str], ex.Expr | None] = {}
        self._domain_results: dict[tuple[object, ...], Logical] = {}
        self._all_attributes: frozenset[str] | None = None
        self._static_owners: dict[tuple[int, str], tuple[ex.Expr, str | None]] = {}
        # per algorithm (by id): its constants and locals in initialisation order
        self._init_orders: dict[
            int,
            tuple[
                ex.FunctionDecl | ex.ProcedureDecl | ex.RuleDecl,
                list[ex.ConstantDecl],
                list[ex.LocalVar],
            ],
        ] = {}
        # entities declared in algorithms and rules: name -> (declaration,
        # its explicit attributes); one declaration per name (see `declare`)
        self._nested: dict[str, tuple[ex.EntityDecl, list[AttributeDef]]] = {}
        self.enum_types: dict[str, str | None] = {}
        for name, td in schema.types.items():
            if td.kind == "enum":
                for item in td.members:
                    self.enum_types[item] = None if item in self.enum_types else name
        self.globals = _Env(
            functions=dict(schema.functions), procedures=dict(schema.procedures)
        )

    # -- driver -------------------------------------------------------------
    def evaluate(
        self,
        expression: str | ex.Expr,
        *,
        self_id: int | None = None,
        owner: str | None = None,
        variables: Mapping[str, object] | None = None,
    ) -> object:
        """Evaluate an expression with a fresh step budget.

        Args:
            expression: EXPRESS expression text, or an already parsed tree.
            self_id: Instance id bound to `SELF`; its attributes are then
                visible by bare name.
            owner: The entity whose scope bare attribute names resolve in
                (as for a WHERE rule declared on `owner`).
            variables: Extra variables, by (case-insensitive) name.

        Returns:
            The runtime value (see the module docstring for the mapping).

        Raises:
            EvalError: If the expression cannot be parsed or evaluated.
        """
        node = (
            ex.parse_expression(expression)
            if isinstance(expression, str)
            else expression
        )
        if node is None:
            raise EvalError("expression could not be parsed")
        ent = None
        if self_id is not None:
            ent = self.entity(self_id)
            if ent is None:
                raise EvalError(f"#{self_id} cannot be resolved in the schema")
        env = _Env(
            parent=self.globals, entity=ent, owner=owner.upper() if owner else None
        )
        for name, value in (variables or {}).items():
            env.vars[name.upper()] = value
        if ent is not None:
            env.vars["SELF"] = ent
        return self.run(lambda: self.eval(node, env))

    def run[T](self, thunk: Callable[[], T]) -> T:
        """Run one top-level evaluation with a fresh step budget."""
        self.steps = 0
        return thunk()

    def tick(self, units: int = 1) -> None:
        """Count evaluation steps; raise when the budget is exhausted.

        Args:
            units: Steps to count: 1, or the size of what an operation is
                about to build (elements, characters, 64-bit words), so a
                hostile expression cannot allocate beyond the budget in one
                step.
        """
        self.steps += units
        if self.steps > self.budget:
            raise _Budget("evaluation step budget exhausted")

    # -- instances ------------------------------------------------------------
    def closure(self, inst_id: int) -> frozenset[str] | None:
        """Entity types of a model instance (None if not resolvable)."""
        if inst_id not in self._closures:
            inst = self.model.instances.get(inst_id)
            self._closures[inst_id] = (
                None
                if inst is None
                else self.schema.entity_closure(r.keyword for r in inst.records)
            )
        return self._closures[inst_id]

    def entity(self, inst_id: int) -> ModelEntity | None:
        """The runtime value of a model instance (None if unknown/unresolvable)."""
        ent = self._entities.get(inst_id)
        if ent is None:
            types = self.closure(inst_id)
            if types is None:
                return None
            ent = ModelEntity(self.model.instances[inst_id], types)
            self._entities[inst_id] = ent
        return ent

    def population(self, entity: str) -> Agg:
        """All instances of `entity` (subtypes included), as a SET."""
        key = entity.upper()
        agg = self._populations.get(key)
        if agg is None:
            items: list[object] = []
            for inst in self.model:
                types = self.closure(inst.id)
                if types is not None and key in types:
                    ent = self.entity(inst.id)
                    if ent is not None:
                        items.append(ent)
            agg = Agg(items, "SET")
            self._populations[key] = agg
        return agg

    def users(self) -> dict[int, list[tuple[int, str, str]]]:
        """`target id -> [(source id, DECLARING_ENTITY, ATTR)]` for every reference."""
        if self._users is None:
            index: dict[int, list[tuple[int, str, str]]] = {}
            for inst in self.model:
                for _, params, attrs in self._records(inst):
                    if attrs is None or len(attrs) != len(params):
                        continue
                    for a, v in zip(attrs, params, strict=True):
                        seen: set[int] = set()
                        for ref in _refs(v):
                            if ref not in seen:
                                seen.add(ref)
                                index.setdefault(ref, []).append(
                                    (inst.id, a.declaring.upper(), a.name.upper())
                                )
            self._users = index
        return self._users

    def _records(
        self, inst: EntityInstance
    ) -> Iterator[tuple[str, Sequence[Parameter], Sequence[AttributeDef] | None]]:
        for rec in inst.records:
            key = rec.keyword.upper()
            attrs = (
                self.schema.own_attributes(key)
                if inst.is_complex
                else self.schema.flat_attributes(key)
            )
            yield key, rec.parameters, attrs

    # -- conversion of Part 21 values ---------------------------------------
    def convert(
        self, value: Parameter, node: ex.TypeNode | None, depth: int = 0
    ) -> object:
        """Turn a Part 21 parameter into a runtime value, guided by its type."""
        if depth > 32:
            raise EvalError("type nesting too deep")
        match value:
            case Omitted():
                return None
            case Derived():
                raise EvalError("'*' outside a derived attribute")
            case ConstantRef() | ValueRef():
                raise EvalError("constant/value references are not supported")
            case EntityRef(id=ref_id):
                ent = self.entity(ref_id)
                if ent is None:
                    raise EvalError(f"#{ref_id} cannot be resolved")
                return ent
            case TypedParameter(keyword=kw, parameters=ps):
                if len(ps) != 1:
                    raise EvalError(f"typed parameter {kw} must hold one value")
                key = kw.upper()
                inner = self.convert(ps[0], ex.NamedType(key), depth + 1)
                return (
                    inner
                    if isinstance(inner, Typed) and inner.type == key
                    else Typed(key, inner)
                )
            case list():
                kind, low, lo, hi, element = "LIST", 1, None, None, None
                if isinstance(node, ex.NamedType):
                    defined = node.name.upper()
                    td = self.schema.types.get(defined)
                    if td is not None and td.kind == "alias":
                        inner = self.convert(
                            value, td.alias.node if td.alias else None, depth + 1
                        )
                        return Typed(defined, inner)
                    node = self._underlying(node.name)
                if isinstance(node, ex.AggregationType):
                    kind = "LIST" if node.kind == "AGGREGATE" else node.kind
                    lo, hi = self._const_int(node.low), self._const_int(node.high)
                    if kind == "ARRAY" and lo is not None:
                        low = lo
                    element = node.element
                items = [self.convert(v, element, depth + 1) for v in value]
                return Agg(items, kind, low, lo, hi)
            case Enumeration(name=name):
                key = name.upper()
                target = (
                    self._underlying(node.name)
                    if isinstance(node, ex.NamedType)
                    else node
                )
                if isinstance(target, ex.SimpleType) and target.name in (
                    "BOOLEAN",
                    "LOGICAL",
                ):
                    return self._logical_item(key)
                enum_type = None
                if isinstance(node, ex.NamedType):
                    enum_type = self._enum_type_of(node.name.upper())
                if (
                    enum_type is None
                    and key in ("T", "F", "U")
                    and key not in self.enum_types
                ):
                    return self._logical_item(key)
                return EnumValue(key, enum_type or self.enum_types.get(key))
            case Binary(value=bits_value, nbits=nbits):
                return Bits(format(bits_value, f"0{nbits}b") if nbits else "")
        if isinstance(node, ex.NamedType):
            key = node.name.upper()
            td = self.schema.types.get(key)
            if td is not None and td.kind == "alias":
                inner = self.convert(
                    value, td.alias.node if td.alias else None, depth + 1
                )
                return Typed(key, inner)
        return value

    @staticmethod
    def _logical_item(key: str) -> object:
        if key == "T":
            return True
        if key == "F":
            return False
        if key == "U":
            return UNKNOWN
        raise EvalError(f".{key}. is not a LOGICAL value")

    def _enum_type_of(self, name: str) -> str | None:
        td = self.schema.types.get(name)
        depth = 0
        while (
            td is not None
            and td.kind == "alias"
            and td.alias is not None
            and depth < 20
        ):
            td = self.schema.types.get(td.alias.name)
            depth += 1
        return td.name if td is not None and td.kind == "enum" else None

    def _underlying(self, name: str) -> ex.TypeNode | None:
        """The structure behind a (chain of) defined type alias(es)."""
        key = name.upper()
        for _ in range(20):
            td = self.schema.types.get(key)
            if td is None or td.kind != "alias" or td.alias is None:
                return ex.NamedType(key)
            node = td.alias.node
            if not isinstance(node, ex.NamedType):
                return node
            key = node.name.upper()
        return None

    def _const_int(self, expr: ex.Expr | None, env: _Env | None = None) -> int | None:
        """An integer bound, evaluated in `env` (bounds may name parameters)."""
        if expr is None:
            return None
        if isinstance(expr, ex.Literal_) and expr.kind == "indeterminate":
            return None
        try:
            v = _plain(self.eval(expr, env or self.globals))
        except EvalError:
            return None
        return v if isinstance(v, int) and not isinstance(v, bool) else None

    # -- attributes -----------------------------------------------------------
    def attribute(self, ent: Entity, name: str, group: str | None = None) -> object:
        """The value of attribute `name` (explicit, derived or inverse)."""
        self.tick()
        key = name.upper()
        types = ent.types()
        if group is not None:
            if group not in types:
                return None
            scope = self.schema.supertype_closure(group)
        else:
            scope = types
        explicit = self._explicit(ent, key, scope)
        if explicit is not _MISSING:
            return explicit
        derived = self._find_derived(types if group is None else scope, key)
        if derived is not None:
            return self._derive(ent, derived[0], derived[1])
        inverse = self._find_inverse(types if group is None else scope, key)
        if inverse is not None:
            return self._inverse(ent, inverse)
        for owner in scope & self.schema.entities.keys():  # RENAMED (2004)
            renamed = self.schema.entities[owner].renames.get(key)
            if renamed is not None:
                return self.attribute(ent, renamed[1], renamed[0])
        if (
            group is None
            and types <= (self.schema.entities.keys() | self._nested.keys())
            and key in self._attribute_names()
        ):
            # 12.7.3: an attribute of another entity of the schema that this
            # instance does not have is indeterminate
            return None
        raise EvalError(f"{'/'.join(sorted(types))} has no attribute {name!r}")

    def _attribute_names(self) -> frozenset[str]:
        """Every attribute name an entity of the schema declares."""
        if self._all_attributes is None:
            names: set[str] = set()
            for e in self.schema.entities.values():
                names.update(a.name.upper() for a in e.attributes)
                names.update(d.name.upper() for d in e.derived)
                names.update(i.name.upper() for i in e.inverses)
                names.update(e.renames)
            self._all_attributes = frozenset(names)
        return self._all_attributes

    # -- static types (to disambiguate attribute names) -------------------------
    def _static_types(self) -> tuple[Declarations, Inference] | None:
        if self._static is None:
            express = self.schema.express
            if express is None:
                return None
            decls = Declarations.from_schemas(express.schemas)
            self._static = (decls, Inference(decls))
        return self._static

    def static_owner(self, base: ex.Expr, attribute: str, env: _Env) -> str | None:
        """The entity declaring `base.attribute`, by the static type of `base`.

        `r.name` with `r <* representation` means `representation.name`
        even when an instance is also a `characterized_object` (which has its
        own `name`): the declared type of `r` disambiguates.

        Args:
            base: The qualified expression.
            attribute: The attribute name.
            env: The scope `base` is evaluated in.

        Returns:
            The declaring entity (upper-cased), or None if unknown.
        """
        cache_key = (id(base), attribute.upper())
        cached = self._static_owners.get(cache_key)
        if cached is not None and cached[0] is base:
            return cached[1]
        static = self._static_types()
        owner: str | None = None
        if static is not None:
            decls, inference = static
            entities = decls.entities_of(inference.infer(base, self._lookup(env)))
            if entities is not None and len(entities) == 1:
                owner = decls.attribute_owner(next(iter(entities)), attribute)
        self._static_owners[cache_key] = (base, owner)
        return owner

    def _lookup(self, env: _Env) -> Lookup:
        """Static types of the names visible in a runtime scope."""
        static = self._static_types()

        def lookup(name: str) -> ex.TypeNode | Unbound | None:
            e: _Env | None = env
            while e is not None:
                if name in e.vars:
                    if name in e.types:
                        return e.types[name]
                    if name in e.static and static is not None:
                        expr, outer, element = e.static[name]
                        t = static[1].infer(expr, self._lookup(outer))
                        return static[0].element(t) if element else t
                    if name == "SELF" and e.owner is not None:
                        return ex.NamedType(e.owner, e.owner)
                    return None
                e = e.parent
            owner = env.context_owner()
            if owner is not None and static is not None:
                found = static[0].attribute_type(owner, name)
                if not isinstance(found, Unbound):
                    return found
            return UNBOUND

        return lookup

    def _explicit(self, ent: Entity, key: str, scope: frozenset[str]) -> object:
        if isinstance(ent, NewEntity):
            for entity_name, values in ent.partials.items():
                if entity_name not in scope:
                    continue
                own = self.own_attributes(entity_name)
                for a, v in zip(own, values, strict=False):
                    if a.name.upper() == key:
                        # 9.2.6 f: a subtype deriving it overrides the value
                        redeclared = self._find_redeclaring(
                            ent.types(), entity_name, key
                        )
                        if redeclared is not None:
                            return self._derive(ent, *redeclared)
                        return v
            return _MISSING
        if not isinstance(ent, ModelEntity):  # pragma: no cover - two Entity kinds
            return _MISSING
        found: list[tuple[AttributeDef, Parameter]] = []
        for _, params, attrs in self._records(ent.inst):
            if attrs is None or len(attrs) != len(params):
                continue
            for a, v in zip(attrs, params, strict=True):
                if a.name.upper() == key and a.declaring.upper() in scope:
                    found.append((a, v))
        if not found:
            return _MISSING
        if len({a.declaring.upper() for a, _ in found}) > 1:
            raise _AmbiguousAttribute(
                f"attribute {key!r} is ambiguous; a group qualifier is needed"
            )
        attr, raw = found[0]
        if isinstance(raw, Derived):
            redeclared = self._find_redeclaring(
                ent.types(), attr.declaring.upper(), key
            )
            if redeclared is None:
                raise EvalError(f"'*' for {key!r}, which no type derives")
            return self._derive(ent, redeclared[0], redeclared[1])
        return self.convert(raw, attr.type.node)

    def _most_specific[T](
        self, candidates: list[tuple[str, T]]
    ) -> tuple[str, T] | None:
        if not candidates:
            return None
        best = candidates[0]
        for cand in candidates[1:]:
            if best[0] in self.schema.supertype_closure(cand[0]):
                best = cand
        return best

    def _find_derived(
        self, scope: frozenset[str], key: str
    ) -> tuple[str, ex.Expr] | None:
        cands: list[tuple[str, ex.Expr]] = []
        for name in scope & self.schema.entities.keys():  # not algorithm-local
            for d in self.schema.entities[name].derived:
                if d.name.upper() == key or (
                    d.redeclares is not None and d.redeclares[1].upper() == key
                ):
                    expr = ex.parse_expression(d.expression)
                    if expr is None:
                        raise EvalError(f"cannot parse DERIVE {name}.{d.name}")
                    cands.append((name, expr))
        return self._most_specific(cands)

    def _find_redeclaring(
        self, types: frozenset[str], declaring: str, key: str
    ) -> tuple[str, ex.Expr] | None:
        cands: list[tuple[str, ex.Expr]] = []
        for name in types & self.schema.entities.keys():  # not algorithm-local
            for d in self.schema.entities[name].derived:
                if d.redeclares is None or d.redeclares[1].upper() != key:
                    continue
                if declaring in self.schema.supertype_closure(d.redeclares[0]):
                    expr = ex.parse_expression(d.expression)
                    if expr is None:
                        raise EvalError(f"cannot parse DERIVE {name}.{d.name}")
                    cands.append((name, expr))
        return self._most_specific(cands)

    def _derive(self, ent: Entity, owner: str, expr: ex.Expr) -> object:
        cache_key = (
            (ent.inst.id, f"{owner}.{id(expr)}")
            if isinstance(ent, ModelEntity)
            else None
        )
        if cache_key is not None:
            if cache_key in self._derived:
                return self._derived[cache_key]
            if cache_key in self._derived_active:
                raise EvalError("cyclic derived attribute")
            self._derived_active.add(cache_key)
        try:
            env = _Env(vars={"SELF": ent}, parent=self.globals, entity=ent, owner=owner)
            value = self.eval(expr, env)
        finally:
            if cache_key is not None:
                self._derived_active.discard(cache_key)
        if cache_key is not None:
            self._derived[cache_key] = value
        return value

    def _find_inverse(
        self, scope: frozenset[str], key: str
    ) -> tuple[str, InverseAttribute] | None:
        cands: list[tuple[str, InverseAttribute]] = []
        for name in scope & self.schema.entities.keys():  # not algorithm-local
            for inv in self.schema.entities[name].inverses:
                if inv.name.upper() == key or (
                    inv.redeclares is not None and inv.redeclares[1].upper() == key
                ):
                    cands.append((name, inv))
        return self._most_specific(cands)

    def _inverse(self, ent: Entity, found: tuple[str, InverseAttribute]) -> object:
        inv = found[1]
        if not isinstance(ent, ModelEntity):
            return Agg([], inv.aggregate or "SET") if inv.aggregate else None
        users = self.usedin(
            ent, inv.entity, inv.attribute, distinct=inv.aggregate != "BAG"
        )
        if inv.aggregate is None:
            return users[0] if users else None
        return Agg(list(users), inv.aggregate)

    def usedin(
        self,
        target: Entity,
        entity: str | None,
        attribute: str | None,
        distinct: bool = False,
    ) -> list[ModelEntity]:
        """Instances referencing `target` through `entity.attribute` (or any role)."""
        if not isinstance(target, ModelEntity):
            return []
        out: list[ModelEntity] = []
        seen: set[int] = set()
        for source_id, declaring, attr in self.users().get(target.inst.id, []):
            if entity is not None and attribute is not None:
                if attr != attribute.upper():
                    continue
                types = self.closure(source_id)
                if types is None or entity.upper() not in types:
                    continue
                if declaring not in self.schema.supertype_closure(entity):
                    continue
            source = self.entity(source_id)
            if source is None:
                continue
            if distinct and source_id in seen:
                continue
            seen.add(source_id)
            out.append(source)
        return out

    # -- TYPEOF ---------------------------------------------------------------
    def _selects_containing(self, name: str) -> frozenset[str]:
        cached = self._selects_of.get(name)
        if cached is None:
            found = set()
            for sel, td in self.schema.types.items():
                if td.kind == "select":
                    entities, defined = self.schema.select_domain(sel)
                    if name in entities or name in defined:
                        found.add(sel)
            cached = frozenset(found)
            self._selects_of[name] = cached
        return cached

    def typeof(self, value: object) -> object:
        """The `TYPEOF` set of a value (empty for `?`, 15.25)."""
        if _plain(value) is None:
            return NameSet([], "SET")
        target = value.entity if isinstance(value, _GroupView) else value
        if isinstance(target, ModelEntity):
            cached = self._typeof_cache.get(target.inst.id)
            if cached is None:
                cached = self._typeof(target)
                self._typeof_cache[target.inst.id] = cached
            return NameSet(list(cached.items), "SET", segments=1, _keys=cached._keys)
        return self._typeof(value)

    def _typeof(self, value: object) -> NameSet:
        names: set[str] = set()
        bare: set[str] = set()
        v = value
        if isinstance(v, _GroupView):
            v = v.entity
        if isinstance(v, Entity):
            for t in v.types():
                names.add(t)
                names |= self._selects_containing(t)
        else:
            while isinstance(v, Typed):
                key = v.type
                names.add(key)
                names |= self._selects_containing(key)
                td = self.schema.types.get(key)
                while td is not None and td.kind == "alias" and td.alias is not None:
                    alias = td.alias.name
                    if alias in self.schema.types:
                        names.add(alias)
                        names |= self._selects_containing(alias)
                        td = self.schema.types[alias]
                    else:
                        break
                v = v.value
            match v:
                case bool():
                    bare |= {"BOOLEAN", "LOGICAL"}
                case Unknown():
                    bare.add("LOGICAL")
                case int():
                    bare |= {"INTEGER", "NUMBER"}
                case float():
                    bare |= {"REAL", "NUMBER"}
                case str():
                    bare.add("STRING")
                case Bits():
                    bare.add("BINARY")
                case EnumValue(type=enum_type):
                    if enum_type:
                        names.add(enum_type)
                        names |= self._selects_containing(enum_type)
                case Agg(kind=kind):
                    bare.add(kind)
        names |= {a for n in names for a in self._renamed().get(n, ())}
        items: list[object] = [f"{self.prefix}.{n}" for n in sorted(names)]
        items += sorted(bare)
        result = NameSet(items, "SET", segments=1)
        result.key_set()  # warm the key cache (shared by copies)
        return result

    def _renamed(self) -> dict[str, frozenset[str]]:
        """Each entity or type name with the other names `AS` gives it.

        TYPEOF names a renamed item by its name in each schema (15.25 b 4).
        """
        if self._renames is None:
            groups: dict[str, set[str]] = {}
            for table in (self.schema.entities, self.schema.types):
                for key, decl in table.items():
                    groups.setdefault(decl.name.upper(), set()).add(key)
            self._renames = {
                n: frozenset(g - {n}) for g in groups.values() if len(g) > 1 for n in g
            }
        return self._renames

    # -- equality and ordering ----------------------------------------------
    def value_eq(
        self, a: object, b: object, plist: set[tuple[int, int]] | None = None
    ) -> Logical:
        """Value equality (`=`, 12.2.1).

        Entity instances are compared by the deep equality algorithm of
        12.2.1.7 Example 1: `plist` holds the pairs under comparison, so a
        pair met again (a cycle) counts as equal.
        """
        a, b = _plain(a), _plain(b)
        if a is None or b is None:
            return UNKNOWN
        self.tick()
        if _is_num(a) and _is_num(b):
            return a == b
        if _is_logical(a) and _is_logical(b):
            return a is b
        if isinstance(a, str) and isinstance(b, str):
            return a == b
        if isinstance(a, Bits) and isinstance(b, Bits):
            return a.bits == b.bits
        if isinstance(a, EnumValue) and isinstance(b, EnumValue):
            # the same name in unrelated enumerations is a different value
            # (8.4.1 h); within one extensible family, the same (8.4.1 i)
            if a.type and b.type and self._enum_root(a.type) != self._enum_root(b.type):
                return False
            return a.item == b.item
        if plist is None:
            plist = set()
        if isinstance(a, Agg) and isinstance(b, Agg):
            return self._agg_eq(a, b, plist)
        if isinstance(a, _GroupView) and isinstance(b, _GroupView):
            return self._group_eq(a, b, plist)
        if isinstance(a, Entity) and isinstance(b, Entity):
            if a is b:
                return True
            if a.types() != b.types():
                return False  # 12.2.1.7 a
            pair = (id(a), id(b))
            if pair in plist:
                return True  # Example 1, step e
            plist.add(pair)
            if isinstance(a, ModelEntity) and isinstance(b, ModelEntity):
                return self._entity_values_eq(a, b, plist)
            if isinstance(a, NewEntity) and isinstance(b, NewEntity):
                return self._new_entity_values_eq(a, b, plist)
            return self._mixed_entity_eq(a, b, plist)
        if isinstance(a, _GroupView) or isinstance(b, _GroupView):
            raise EvalError("= of a group reference and a whole instance (12.7.4)")
        return False

    def _agg_eq(self, a: Agg, b: Agg, plist: set[tuple[int, int]]) -> Logical:
        """12.2.1.6: element by element; BAG/SET by occurrences."""
        if len(a.items) != len(b.items):
            return False
        result: Logical = True
        if a.kind in ("LIST", "ARRAY") and b.kind in ("LIST", "ARRAY"):
            for x, y in zip(a.items, b.items, strict=True):
                result = _and(result, self.value_eq(x, y, plist))
                if result is False:
                    return False
            return result
        remaining = list(b.items)
        for x in a.items:
            unsure = False
            for i, y in enumerate(remaining):
                r = self.value_eq(x, y, plist)
                if r is True:
                    del remaining[i]
                    break
                unsure = unsure or r is UNKNOWN
            else:
                if not unsure:
                    return False
                result = UNKNOWN
        return result

    def _group_eq(
        self, a: _GroupView, b: _GroupView, plist: set[tuple[int, int]]
    ) -> Logical:
        r"""`x\e = y\e` (12.2.1.7): the attributes `e` itself declares."""
        if a.group != b.group:
            return False
        result: Logical = True
        for attr in self.own_attributes(a.group):
            va = self.attribute(a.entity, attr.name, a.group)
            vb = self.attribute(b.entity, attr.name, b.group)
            result = _and(result, self.value_eq(va, vb, plist))
            if result is False:
                return False
        return result

    def _entity_values_eq(
        self, a: ModelEntity, b: ModelEntity, plist: set[tuple[int, int]]
    ) -> Logical:
        va = [v for rec in a.inst.records for v in rec.parameters]
        vb = [v for rec in b.inst.records for v in rec.parameters]
        if len(va) != len(vb):
            return False
        result: Logical = True
        for x, y in zip(va, vb, strict=True):
            if isinstance(x, EntityRef) and isinstance(y, EntityRef) and x.id == y.id:
                continue
            try:
                cx, cy = self.convert(x, None), self.convert(y, None)
            except EvalError:
                return UNKNOWN
            result = _and(result, self.value_eq(cx, cy, plist))
            if result is False:
                return False
        return result

    def _mixed_entity_eq(
        self, a: Entity, b: Entity, plist: set[tuple[int, int]]
    ) -> Logical:
        """A model instance and a constructed one: attribute by attribute."""
        result: Logical = True
        for key in sorted(
            a.types() & (self.schema.entities.keys() | self._nested.keys())
        ):
            for attr in self.own_attributes(key):
                va = self.attribute(a, attr.name, key)
                vb = self.attribute(b, attr.name, key)
                result = _and(result, self.value_eq(va, vb, plist))
                if result is False:
                    return False
        return result

    def _new_entity_values_eq(
        self, a: NewEntity, b: NewEntity, plist: set[tuple[int, int]]
    ) -> Logical:
        """Constructed entities: equal when their attributes are (12.2.1.7)."""
        result: Logical = True
        for key, va in a.partials.items():
            vb = b.partials.get(key)
            if vb is None or len(va) != len(vb):
                return UNKNOWN
            for x, y in zip(va, vb, strict=True):
                result = _and(result, self.value_eq(x, y, plist))
                if result is False:
                    return False
        return result

    def _enum_root(self, type_name: str) -> str:
        """The extensible enumeration a type is (transitively) BASED_ON."""
        key = type_name.upper()
        seen: set[str] = set()
        while key not in seen:
            seen.add(key)
            td = self.schema.types.get(key)
            if td is None or not td.based_on:
                break
            key = td.based_on.upper()
        return key

    def instance_eq(self, a: object, b: object) -> Logical:
        """Instance equality (`:=:`)."""
        a, b = _plain(a), _plain(b)
        if a is None or b is None:
            return UNKNOWN
        if isinstance(a, Entity) or isinstance(b, Entity):
            return a is b
        if isinstance(a, Agg) and isinstance(b, Agg):
            if len(a.items) != len(b.items):
                return False
            result: Logical = True
            if a.kind in ("LIST", "ARRAY") and b.kind in ("LIST", "ARRAY"):
                for x, y in zip(a.items, b.items, strict=True):
                    result = _and(result, self.instance_eq(x, y))
                return result
            # SET/BAG are unordered: pair each element with an instance-equal
            # one (Part 11 12.2.2), so {1, 2} :=: {2, 1}.
            remaining = list(b.items)
            for x in a.items:
                unsure = False
                for i, y in enumerate(remaining):
                    r = self.instance_eq(x, y)
                    if r is True:
                        del remaining[i]
                        break
                    unsure = unsure or r is UNKNOWN
                else:
                    if not unsure:
                        return False
                    result = UNKNOWN
            return result
        return self.value_eq(a, b)

    def compare(self, a: object, b: object) -> int | Unknown:
        """-1/0/1 for `<`-style comparisons; UNKNOWN when indeterminate."""
        a, b = _plain(a), _plain(b)
        if a is None or b is None:
            return UNKNOWN
        if _is_num(a) and _is_num(b):
            x, y = float(_num(a, "<")), float(_num(b, "<"))
            return (x > y) - (x < y)
        if isinstance(a, str) and isinstance(b, str):
            return (a > b) - (a < b)
        if isinstance(a, bool | Unknown) and isinstance(b, bool | Unknown):
            x2, y2 = _LOGICAL_ORDER[a], _LOGICAL_ORDER[b]
            return (x2 > y2) - (x2 < y2)
        if isinstance(a, Bits) and isinstance(b, Bits):
            return (a.bits > b.bits) - (a.bits < b.bits)
        if isinstance(a, EnumValue) and isinstance(b, EnumValue):
            order = self._enum_order(a, b)
            if order is not None:
                return order
        raise EvalError(f"cannot order {_kind(a)} and {_kind(b)}")

    def enum_reference(self, type_name: str, item: str) -> EnumValue:
        """A qualified `type.item` reference (needed when items clash, 2004).

        The item may come from the type itself, the type it is `BASED_ON`
        or one of its extensions; the value carries the declaring type.
        """
        enum_type = self._enum_type_of(type_name)
        if enum_type is None or item not in self.schema.enum_items(enum_type):
            raise EvalError(f"{item} is not an item of enumeration {type_name}")
        for td in self.schema.related_types(enum_type):
            if item in td.members:
                return EnumValue(item, td.name)
        return EnumValue(item, enum_type)  # pragma: no cover - found above

    def _enum_order(self, a: EnumValue, b: EnumValue) -> int | None:
        enum_type = a.type or b.type
        td = self.schema.types.get(enum_type) if enum_type else None
        if td is None or a.item not in td.members or b.item not in td.members:
            return None
        if any(t.extensible or t.based_on for t in self.schema.related_types(td.name)):
            # Items of an extensible enumeration have no defined order.
            raise EvalError(f"enumeration {td.name} is extensible and not ordered")
        x, y = td.members.index(a.item), td.members.index(b.item)
        return (x > y) - (x < y)

    def member(self, item: object, agg: object) -> Logical:
        """`item IN agg` (instance equality)."""
        if agg is None or item is None:
            return UNKNOWN
        agg = _plain(agg)
        if not isinstance(agg, Agg):
            raise EvalError(f"IN needs an aggregate, got {_kind(agg)}")
        plain = _plain(item)
        if isinstance(agg, NameSet) and isinstance(plain, str):
            return agg.key(plain) in agg.key_set()
        if isinstance(plain, Entity):
            # Against an instance, `instance_eq` is TRUE for the instance
            # itself, UNKNOWN for `?` and FALSE for anything else.
            if _holds(agg.items, plain):
                return True
            return UNKNOWN if _holds(agg.items, None) else False
        result: Logical = False
        for x in agg.items:
            r = self.instance_eq(item, x)
            if r is True:
                return True
            if r is UNKNOWN:
                result = UNKNOWN
        return result

    # -- aggregate operators ------------------------------------------------
    #
    # `+`, `-`, `*` and SET coercion pair elements that are instance equal
    # (`instance_eq(x, y) is True`). For an entity instance that is identity,
    # and an instance is never instance equal to anything else, so instances
    # are matched through an index of `id`s and only the other elements are
    # compared pairwise, among themselves and in the same order as before:
    # the pairs left out are all FALSE without raising, so every result and
    # every error is what comparing all pairs gives (`tests/test_set_logic.py`
    # checks this against the pairwise algorithm). This makes the usual sets
    # of instances linear instead of quadratic.

    def _same(self, a: object, b: object, keyed: NameSet | None) -> bool:
        if keyed is not None:
            pa, pb = _plain(a), _plain(b)
            if isinstance(pa, str) and isinstance(pb, str):
                return keyed.key(pa) == keyed.key(pb)
        return self.instance_eq(a, b) is True

    def _set_union(
        self, items: Sequence[object], right: Sequence[object], keyed: NameSet | None
    ) -> list[object]:
        """`items` and then each element of `right` that none so far equals."""
        out = list(items)
        if len(right) <= _SCAN_UNION:
            # A few elements (`s + x`): a scan each, in C for an instance.
            for x in right:
                e = _entity_of(x)
                if e is not None:
                    if not _holds(out, e):
                        out.append(x)
                elif not any(self._same(x, y, keyed) for y in out):
                    out.append(x)
            return out
        ids: set[int] = set()
        others: list[object] = []
        for y in out:
            e = _entity_of(y)
            if e is None:
                others.append(y)
            else:
                ids.add(id(e))
        for x in right:
            e = _entity_of(x)
            if e is not None:
                if id(e) in ids:
                    continue
                ids.add(id(e))
            elif any(self._same(x, y, keyed) for y in others):
                continue
            else:
                others.append(x)
            out.append(x)
        return out

    def _difference(
        self,
        items: Sequence[object],
        right: Sequence[object],
        bag: bool,
        keyed: NameSet | None,
    ) -> list[object]:
        """`items` without the elements of `right` (one occurrence each, BAG)."""
        drop_all: set[int] = set()
        drop_one: dict[int, int] = {}
        rest: list[object] = []
        for x in right:
            e = _entity_of(x)
            if e is None:
                rest.append(x)
            elif bag:
                drop_one[id(e)] = drop_one.get(id(e), 0) + 1
            else:
                drop_all.add(id(e))
        others = [(i, y) for i, y in enumerate(items) if _entity_of(y) is None]
        for x in rest:
            for k, (_, y) in enumerate(others):
                if self._same(x, y, keyed):
                    del others[k]
                    if not bag:
                        others = [
                            (i, z) for i, z in others if not self._same(x, z, keyed)
                        ]
                    break
        kept = {i for i, _ in others}
        out: list[object] = []
        for i, y in enumerate(items):
            e = _entity_of(y)
            if e is None:
                if i in kept:
                    out.append(y)
            elif id(e) in drop_all:
                continue
            elif drop_one.get(id(e), 0):
                drop_one[id(e)] -= 1  # the first occurrences go
            else:
                out.append(y)
        return out

    def _intersection(
        self, items: Sequence[object], pool: Sequence[object], keyed: NameSet | None
    ) -> list[object]:
        """Each element of `items` that takes an equal one left in `pool`."""
        counts: dict[int, int] = {}
        others: list[object] = []
        for y in pool:
            e = _entity_of(y)
            if e is None:
                others.append(y)
            else:
                counts[id(e)] = counts.get(id(e), 0) + 1
        kept: list[object] = []
        for x in items:
            e = _entity_of(x)
            if e is not None:
                if counts.get(id(e), 0):
                    counts[id(e)] -= 1
                    kept.append(x)
                continue
            for k, y in enumerate(others):
                if self._same(x, y, keyed):
                    kept.append(x)
                    del others[k]
                    break
        return kept

    def _agg_op(self, op: str, a: object, b: object) -> object:
        pa, pb = _plain(a), _plain(b)
        keyed = next((x for x in (pa, pb) if isinstance(x, NameSet)), None)
        if isinstance(pa, Agg):
            left = pa
            right = pb.items if isinstance(pb, Agg) else [b]
            if op == "+":
                if left.kind == "SET":
                    items = self._set_union(left.items, right, keyed)
                else:
                    items = [*left.items, *right]
            elif op == "-":
                items = self._difference(left.items, right, left.kind == "BAG", keyed)
            else:  # '*' intersection
                if not isinstance(pb, Agg):
                    raise EvalError("'*' needs two aggregates")
                items = self._intersection(left.items, pb.items, keyed)
            result = Agg(items, left.kind, left.low)
            if keyed is not None:
                return NameSet(items, left.kind, left.low, segments=keyed.segments)
            return result
        if isinstance(pb, Agg) and op == "+":  # element + aggregate
            if pb.kind == "SET" and len(self._set_union(pb.items, [a], keyed)) == len(
                pb.items
            ):
                return pb.copy()  # element + SET is a SET: no duplicate
            return Agg([a, *pb.items], pb.kind, pb.low)
        raise EvalError(f"operator {op} on {_kind(a)} and {_kind(b)}")

    # -- expressions --------------------------------------------------------
    def eval(self, node: ex.Expr, env: _Env) -> object:
        """Evaluate an expression in `env`."""
        self.steps += 1
        if self.steps > self.budget:
            raise _Budget("evaluation step budget exhausted")
        # Fast paths for the most frequent nodes (plain isinstance tests are
        # much cheaper than structural pattern matching).
        if isinstance(node, ex.Name):
            return self.lookup(node.name, env)
        if isinstance(node, ex.BinaryOp):
            return self.binary(node.op, node.left, node.right, env)
        if isinstance(node, ex.Call):
            return self.call(node.name, node.args, env)
        if isinstance(node, ex.Literal_) and node.kind in ("int", "real", "str"):
            return node.value
        return self._eval_other(node, env)

    def _eval_other(self, node: ex.Expr, env: _Env) -> object:
        match node:
            case ex.Literal_(kind=kind, value=value):
                if kind == "logical":
                    return UNKNOWN if value is None else value
                if kind == "bin":
                    return Bits(str(value))
                return value
            case ex.Name(name=name):
                return self.lookup(name, env)
            case ex.Call(name=name, args=args):
                return self.call(name, args, env)
            case ex.AttributeQualifier(base=base, attribute=attribute):
                if (
                    isinstance(base, ex.Name)
                    and base.name.upper() in self.schema.types
                    and env.find(base.name.upper()) is None
                ):
                    return self.enum_reference(base.name.upper(), attribute.upper())
                target = self.eval(base, env)
                if target is None:
                    return None
                if isinstance(target, _GroupView):
                    return self.attribute(target.entity, attribute, target.group)
                if isinstance(target, Entity):
                    try:
                        return self.attribute(target, attribute)
                    except _AmbiguousAttribute:
                        owner = self.static_owner(base, attribute, env)
                        if owner is None or owner not in target.types():
                            raise
                        return self.attribute(target, attribute, owner)
                raise EvalError(f"attribute {attribute!r} of {_kind(target)}")
            case ex.GroupQualifier(base=base, entity=entity):
                target = self.eval(base, env)
                if target is None:
                    return None
                if isinstance(target, _GroupView):
                    target = target.entity
                if not isinstance(target, Entity):
                    raise EvalError(f"group qualifier on {_kind(target)}")
                key = entity.upper()
                return _GroupView(target, key) if key in target.types() else None
            case ex.IndexQualifier(base=base, low=low, high=high):
                return self.index(self.eval(base, env), low, high, env)
            case ex.UnaryOp(op=op, operand=operand):
                v = self.eval(operand, env)
                if op == "NOT":
                    return _not(_logical(v, "NOT"))
                p = _plain(v)
                if p is None:
                    return None
                n = _num(p, f"unary {op}")
                return -n if op == "-" else n
            case ex.BinaryOp(op=op, left=left, right=right):
                return self.binary(op, left, right, env)
            case ex.Interval(low=low, op1=op1, item=item, op2=op2, high=high):
                lo, it, hi = (self.eval(x, env) for x in (low, item, high))
                first = self._relation(op1, lo, it)
                second = self._relation(op2, it, hi)
                return _and(first, second)
            case ex.Query(variable=variable, aggregate=aggregate, condition=condition):
                source = _plain(self.eval(aggregate, env))
                if source is None:
                    return None
                if not isinstance(source, Agg):
                    raise EvalError(f"QUERY over {_kind(source)}")
                kept = []
                scope = _Env(parent=env)
                scope.static[variable.upper()] = (aggregate, env, True)
                array = source.kind == "ARRAY"
                for element in source.items:
                    scope.vars[variable.upper()] = element
                    if _logical(self.eval(condition, scope), "QUERY") is True:
                        kept.append(element)
                    elif array:  # 12.6.7: same bounds, unselected elements ?
                        kept.append(None)
                if isinstance(source, NameSet):
                    return NameSet(
                        kept, source.kind, source.low, segments=source.segments
                    )
                return Agg(kept, source.kind, source.low)
            case ex.AggregateInit(elements=elements):
                items: list[object] = []
                for value_expr, repeat in elements:
                    count = 1
                    if repeat is not None:
                        times = _plain(self.eval(repeat, env))
                        if times is None:
                            continue  # 12.9: the element is not initialized
                        count = _int_of(times, "repetition")
                        if count < 0:
                            raise EvalError(f"repetition {count} is negative (12.9)")
                        self.tick(count)
                    v = self.eval(value_expr, env)
                    items.extend([v] * count)
                return Agg(items, "LIST")
        raise EvalError(f"cannot evaluate {type(node).__name__}")  # pragma: no cover

    def _relation(self, op: str, a: object, b: object) -> Logical:
        c = self.compare(a, b)
        if isinstance(c, Unknown):
            return UNKNOWN
        return c < 0 if op == "<" else c <= 0

    def binary(self, op: str, left: ex.Expr, right: ex.Expr, env: _Env) -> object:
        """Evaluate a binary operator expression."""
        if op in ("AND", "OR", "XOR"):
            la = _logical(self.eval(left, env), op)
            if op == "AND" and la is False:
                return False  # FALSE AND x is FALSE whatever x is
            if op == "OR" and la is True:
                return True
            lb = _logical(self.eval(right, env), op)
            if op == "AND":
                return _and(la, lb)
            if op == "OR":
                return _or(la, lb)
            if la is UNKNOWN or lb is UNKNOWN:
                return UNKNOWN
            return la is not lb
        a = self.eval(left, env)
        b = self.eval(right, env)
        match op:
            case "=":
                return self._eq(a, b)
            case "<>":
                return _not(self._eq(a, b))
            case ":=:":
                return self.instance_eq(a, b)
            case ":<>:":
                return _not(self.instance_eq(a, b))
            case "<" | ">" | "<=" | ">=":
                pa, pb = _plain(a), _plain(b)
                if isinstance(pa, Agg) and isinstance(pb, Agg) and op in ("<=", ">="):
                    sub, sup = (pa, pb) if op == "<=" else (pb, pa)
                    keyed = next(
                        (x for x in (sub, sup) if isinstance(x, NameSet)), None
                    )
                    if keyed is not None:  # type names: compare without prefixes
                        names = {keyed.key(s) for s in sup.items if isinstance(s, str)}
                        return all(
                            isinstance(s, str) and keyed.key(s) in names
                            for s in sub.items
                        )
                    return self._subset(sub, sup)
                c = self.compare(a, b)
                if isinstance(c, Unknown):
                    return UNKNOWN
                return {"<": c < 0, ">": c > 0, "<=": c <= 0, ">=": c >= 0}[op]
            case "IN":
                return self.member(a, b)
            case "LIKE":
                pa, pb = _plain(a), _plain(b)
                if pa is None or pb is None:
                    return UNKNOWN
                if not (isinstance(pa, str) and isinstance(pb, str)):
                    raise EvalError("LIKE needs strings")
                return _like(pa, pb)
            case "||":
                return self._combine(a, b)
        return self.arithmetic(op, a, b)

    def _subset(self, sub: Agg, sup: Agg) -> Logical:
        """`sub <= sup` (12.6.5): each element occurs in `sup` as often.

        Each element of `sub` takes one instance-equal element of `sup`; an
        element left without one makes it FALSE, or UNKNOWN when an
        indeterminate comparison might have supplied it.
        """
        result: Logical = True
        remaining = list(sup.items)
        for x in sub.items:
            if x is None:
                result = UNKNOWN
                continue
            unsure = False
            for i, y in enumerate(remaining):
                r = self.instance_eq(x, y)
                if r is True:
                    del remaining[i]
                    break
                unsure = unsure or r is UNKNOWN
            else:
                if not unsure:
                    return False
                result = UNKNOWN
        return result

    def _eq(self, a: object, b: object) -> Logical:
        pa, pb = _plain(a), _plain(b)
        if isinstance(pa, NameSet) and isinstance(pb, Agg):
            return pa.key_set() == {pa.key(s) for s in pb.items if isinstance(s, str)}
        return self.value_eq(a, b)

    def arithmetic(self, op: str, a: object, b: object) -> object:
        """Arithmetic and aggregate operators (`+ - * / ** DIV MOD`)."""
        pa, pb = _plain(a), _plain(b)
        if pa is None or pb is None:
            return None
        if op in ("+", "-", "*") and (
            isinstance(pa, Agg) or (isinstance(pb, Agg) and op == "+")
        ):
            self.tick(_size(pa) + _size(pb))
            return self._agg_op(op, a, b)
        if op == "+" and isinstance(pa, str) and isinstance(pb, str):
            self.tick(len(pa) + len(pb))
            return pa + pb
        if op == "+" and isinstance(pa, Bits) and isinstance(pb, Bits):
            self.tick(len(pa.bits) + len(pb.bits))
            return Bits(pa.bits + pb.bits)
        if not (_is_num(pa) and _is_num(pb)):
            raise EvalError(f"operator {op} on {_kind(pa)} and {_kind(pb)}")
        x, y = _num(pa, op), _num(pb, op)
        if isinstance(x, int) and isinstance(y, int):
            # The result's size, in 64-bit words, before it is built.
            if op == "**" and y > 0 and abs(x) > 1:
                self.tick(x.bit_length() * y // 64)
            elif op == "*":
                self.tick((x.bit_length() + y.bit_length()) // 64)
        try:
            match op:
                case "+":
                    return x + y
                case "-":
                    return x - y
                case "*":
                    return x * y
                case "/":
                    return float(x) / float(y)
                case "**":
                    return _power(x, y)
                case "DIV" | "MOD":
                    return _div_mod(op, x, y)
        except (ZeroDivisionError, OverflowError) as exc:
            raise EvalError(f"arithmetic error: {exc}") from None
        raise EvalError(f"unknown operator {op}")  # pragma: no cover

    def _combine(self, a: object, b: object) -> object:
        """`a || b` (12.10): a shallow copy of each operand's partial values."""
        pa, pb = _plain(a), _plain(b)
        if pa is None or pb is None:
            return None
        left, right = self._partials(pa), self._partials(pb)
        twice = left.keys() & right.keys()
        if twice:
            raise EvalError(
                f"{', '.join(sorted(twice))} occurs twice in one complex entity "
                "instance construction (12.10)"
            )
        types: set[str] = set()
        for key in (*left, *right):
            types |= self._closure(key)
        return NewEntity({**left, **right}, frozenset(types))

    def _closure(self, key: str) -> frozenset[str]:
        if key in self._nested:
            return frozenset({key})
        return self.schema.supertype_closure(key)

    def _partials(self, v: object) -> dict[str, list[object]]:
        """The partial complex entity values making up an `||` operand."""
        if isinstance(v, NewEntity):
            return dict(v.partials)
        if isinstance(v, _GroupView):
            if isinstance(v.entity, NewEntity):
                if v.group not in v.entity.partials:
                    raise EvalError(f"no partial value {v.group} to copy")
                return {v.group: list(v.entity.partials[v.group])}
            return {v.group: self._own_values(v.entity, v.group)}
        if isinstance(v, ModelEntity):
            return {
                key: self._own_values(v, key)
                for key in sorted(v.types() & self.schema.entities.keys())
            }
        raise EvalError(f"'||' needs partial entity values, not {_kind(v)}")

    def _own_values(self, ent: Entity, key: str) -> list[object]:
        """Values of the explicit attributes entity `key` itself declares."""
        return [self.attribute(ent, a.name, key) for a in self.own_attributes(key)]

    def index(
        self, base: object, low: ex.Expr, high: ex.Expr | None, env: _Env
    ) -> object:
        """`base[low]` / `base[low:high]` on aggregates, strings and binaries."""
        target = _plain(base)
        if target is None:
            return None
        i = _plain(self.eval(low, env))
        j = _plain(self.eval(high, env)) if high is not None else None
        if i is None or (high is not None and j is None):
            return None
        a = _int_of(i, "index")
        if isinstance(target, Agg):
            if high is not None:
                raise EvalError("index range on an aggregate")
            k = a - target.low
            return target.items[k] if 0 <= k < len(target.items) else None
        if isinstance(target, str | Bits):
            text = target if isinstance(target, str) else target.bits
            b = a if high is None else _int_of(j, "index")
            if not (1 <= a <= b <= len(text)):
                return None
            piece = text[a - 1 : b]
            return piece if isinstance(target, str) else Bits(piece)
        raise EvalError(f"index on {_kind(target)}")

    # -- names and calls ------------------------------------------------------
    def lookup(self, name: str, env: _Env) -> object:
        """Resolve a simple name: variables, attributes, constants, items."""
        key = name.upper()
        scope = env.find(key)
        if scope is not None:
            return scope.vars[key]
        if key == "SELF":
            ent = env.context_entity()
            if ent is None:
                raise EvalError("SELF outside an entity or type")
            return ent
        ent = env.context_entity()
        if ent is not None:
            # Bare attribute names in a WHERE/DERIVE clause of entity E mean
            # E's attributes (E's supertypes included), even when the
            # instance has other types with same-named attributes.
            owner = env.context_owner()
            if owner is not None and owner in ent.types():
                if self._has_attribute(self.schema.supertype_closure(owner), key):
                    return self.attribute(ent, key, owner)
            elif self._has_attribute(ent.types(), key):
                return self.attribute(ent, key)
        if key in self.schema.constants:
            return self.constant(key)
        if key == "PI":
            return math.pi
        if key == "CONST_E":
            return math.e
        if key in self.enum_types:
            return EnumValue(key, self.enum_types[key])
        if key in self.schema.entities:
            return self.population(key)
        raise EvalError(f"unresolved name {name!r}")

    def _has_attribute(self, types: Iterable[str], key: str) -> bool:
        for name in types:
            if name in self._nested:
                if any(a.name.upper() == key for a in self._nested[name][1]):
                    return True
                continue
            e = self.schema.entities[name]
            if any(a.name.upper() == key for a in e.attributes):
                return True
            if any(d.name.upper() == key for d in e.derived):
                return True
            if any(i.name.upper() == key for i in e.inverses):
                return True
            if key in e.renames:
                return True
        return False

    def constant(self, key: str) -> object:
        """The value of a schema constant (evaluated once)."""
        if key not in self._constants:
            self._constants[key] = _CONSTANT_PENDING
            try:
                self._constants[key] = self.eval(
                    self.schema.constants[key].value, self.globals
                )
            except BaseException:
                del self._constants[key]
                raise
        value = self._constants[key]
        if value is _CONSTANT_PENDING:
            raise EvalError(f"constant {key} depends on itself")
        return self._copy(value) if isinstance(value, Agg) else value

    def call(self, name: str, args: Sequence[ex.Expr], env: _Env) -> object:
        """Call a function, built-in function or entity constructor."""
        key = name.upper()
        fn = env.function(key)
        if fn is not None:
            values = [self.eval(a, env) for a in args]
            # EXPRESS functions are pure, so calls on hashable arguments are
            # memoized (aggregate results are copied: callers may mutate them).
            # A nested function also reads its enclosing scope: not memoized.
            nested = env.declaring(fn) not in (None, self.globals)
            memo = None if nested else _memo_key(fn, values)
            if memo is not None and memo in self._memo:
                return self._copy(self._memo[memo])
            result = self.invoke(fn, values, env)
            if memo is not None:
                self._memo[memo] = self._copy(result)
            return result
        if key in BUILTINS:
            return BUILTINS[key](self, [self.eval(a, env) for a in args])
        local = env.entity_decl(key)
        if local is not None or key in self.schema.entities:
            closure = (
                frozenset({key})
                if local is not None
                else self.schema.supertype_closure(key)
            )
            made = NewEntity({key: []}, closure)
            scope = env
            if env.context_entity() is None:
                # 14.5: in an algorithm, SELF in a constructor's arguments is
                # the instance being constructed (12.2.1.7 Example 2)
                scope = _Env(parent=env)
                scope.vars["SELF"] = made
            values = [self.eval(a, scope) for a in args]
            own = self.own_attributes(key)
            if len(values) != len(own):
                raise EvalError(
                    f"entity constructor {name} takes {len(own)} argument(s), "
                    f"got {len(values)}"
                )
            # 9.2.6 c: each parameter has its attribute's type
            made.partials[key] = [
                v if a.type.node is None else self.coerce(v, a.type.node)
                for a, v in zip(own, values, strict=True)
            ]
            return made
        raise EvalError(f"unknown function {name!r}")

    def invoke(
        self, fn: ex.FunctionDecl | ex.ProcedureDecl, values: list[object], caller: _Env
    ) -> object:
        """Call a schema function or procedure with already-evaluated arguments."""
        names = [n.upper() for p in fn.params for n in p.names]
        if len(names) != len(values):
            raise EvalError(
                f"{fn.name} takes {len(names)} argument(s), got {len(values)}"
            )
        # a nested algorithm sees (and may change, 9.5.1 e) its outer scope
        frame = _Env(parent=caller.declaring(fn) or self.globals)
        self.declare(fn.declarations, frame)
        for p in fn.params:
            for n in p.names:
                frame.types[n.upper()] = p.type
        for n, v in zip(names, values, strict=True):
            frame.vars[n] = v
        for n in names:  # after all are bound: bounds may name other parameters
            v = frame.vars[n]
            if not _is_var(fn, n):
                copied = self._copy(v) if isinstance(v, Agg) else v
                frame.vars[n] = self.assigned(
                    copied, frame.types[n], frame, declared=False
                )
        self.initialise(fn, frame)
        try:
            self.exec_block(fn.body, frame)
        except _Return as ret:
            if isinstance(fn, ex.FunctionDecl):
                return self.assigned(ret.value, fn.return_type, frame)
            return frame.vars
        except (_Escape, _SkipIteration):
            raise EvalError("ESCAPE/SKIP outside a loop") from None
        return frame.vars if isinstance(fn, ex.ProcedureDecl) else None

    def declare(self, declarations: Sequence[ex.Declaration], frame: _Env) -> None:
        """Make an algorithm's or rule's own declarations visible in `frame`.

        Raises:
            EvalError: For an entity or type declared there that hides a
                schema one (10.2 d), or an entity whose name another
                algorithm uses for a different entity: values are looked up
                by entity name, so these would be confused - not evaluated
                rather than evaluated wrongly.
        """
        for d in declarations:
            key = d.name.upper()
            match d:
                case ex.FunctionDecl():
                    frame.functions[key] = d
                case ex.ProcedureDecl():
                    frame.procedures[key] = d
                case ex.EntityDecl():
                    known = self._nested.get(key)
                    if key in self.schema.entities or (
                        known is not None and known[0] is not d
                    ):
                        raise EvalError(
                            f"entity {d.name} declared in an algorithm hides "
                            "another entity of that name: not supported"
                        )
                    if d.subtype_of:
                        raise EvalError(
                            f"entity {d.name} declared in an algorithm has "
                            "supertypes: not supported"
                        )
                    if known is None:
                        self._nested[key] = (d, _entity_def(d).attributes)
                    frame.entities[key] = d
                case ex.TypeDecl() if key in self.schema.types:
                    raise EvalError(
                        f"type {d.name} declared in an algorithm hides a schema "
                        "type: not supported"
                    )
                case _:
                    pass

    def initialise(
        self, fn: ex.FunctionDecl | ex.ProcedureDecl | ex.RuleDecl, frame: _Env
    ) -> None:
        """Bind `fn`'s constants and locals in `frame` (9.4, 9.5.4 order)."""
        constants, locals_ = self._init_order(fn)
        for c in constants:
            frame.types[c.name.upper()] = c.type
            value = self.eval(c.value, frame)
            frame.vars[c.name.upper()] = self.assigned(value, c.type, frame)
        for lv in locals_:
            for n in lv.names:
                frame.types[n.upper()] = lv.type
                if lv.init is None:
                    init = self._blank_array(lv.type, frame)
                else:
                    init = self._copy(self.eval(lv.init, frame))
                frame.vars[n.upper()] = self.assigned(
                    init, lv.type, frame, building=True
                )

    def own_attributes(self, entity: str) -> list[AttributeDef]:
        """An entity's own explicit attributes, algorithm-local entities too."""
        nested = self._nested.get(entity)
        if nested is not None:
            return nested[1]
        return self.schema.own_attributes(entity) or []

    def _init_order(
        self, fn: ex.FunctionDecl | ex.ProcedureDecl | ex.RuleDecl
    ) -> tuple[list[ex.ConstantDecl], list[ex.LocalVar]]:
        """`fn`'s constants and locals in the order to initialise them.

        9.4, 9.5.4: an initialiser may name a constant or local declared after
        it; only cycles are illegal.
        """
        cached = self._init_orders.get(id(fn))
        if cached is None or cached[0] is not fn:
            cached = (
                fn,
                _in_dependency_order(fn.constants, lambda c: [c.name], _constant_init),
                _in_dependency_order(fn.locals, lambda lv: lv.names, _local_init),
            )
            self._init_orders[id(fn)] = cached
        return cached[1], cached[2]

    def _blank_array(self, node: ex.TypeNode, env: _Env | None = None) -> object:
        """An uninitialised `ARRAY [lo:hi]` local: hi-lo+1 indeterminate items."""
        if isinstance(node, ex.NamedType):
            resolved = self._underlying(node.name)
            if resolved is None:
                return None
            node = resolved
        if isinstance(node, ex.AggregationType) and node.kind == "ARRAY":
            lo = self._const_int(node.low, env)
            hi = self._const_int(node.high, env)
            if lo is not None and hi is not None and 0 <= hi - lo < 1_000_000:
                self.tick(hi - lo + 1)
                return Agg([None] * (hi - lo + 1), "ARRAY", lo, lo, hi)
        return None

    def coerce(
        self,
        value: object,
        node: ex.TypeNode | None,
        env: _Env | None = None,
        *,
        building: bool = False,
    ) -> object:
        """Give a value its declared type, or fail if it is outside its domain.

        `the_set : SET OF x := []` makes `the_set` a SET, so `+` then adds
        only new members; a value assigned to a SET loses duplicates; a value
        assigned to `ARRAY [lo:hi]` is indexed from `lo` and padded with
        indeterminate elements to its declared size; the declared bounds are
        kept for `LOBOUND`/`HIBOUND`. Bounds are evaluated in `env`, where
        they may name parameters.

        A value the declared type cannot hold (clause 8: `UNKNOWN` in a
        BOOLEAN, a fraction in an INTEGER, a STRING/BINARY longer than its
        width or not of its FIXED width, too many or too few elements, a
        duplicate in a UNIQUE LIST or ARRAY) raises `EvalError`: what the
        algorithm does next is undefined. With `building`, for a variable
        being filled in (local initialisers and assignments), a LIST, BAG or
        SET may still be below its lower bound: real schemas start
        `SET [1:?]` locals as `[]`.

        Raises:
            EvalError: The value is outside the declared type's domain.
        """
        if isinstance(node, ex.NamedType):
            node = self._underlying(node.name)
        if isinstance(value, NameSet):
            return value
        if isinstance(value, Typed) and isinstance(_plain(value), Agg):
            inner = self.coerce(value.value, node, env, building=building)
            return value if inner is value.value else Typed(value.type, inner)
        if isinstance(value, Agg):
            if not isinstance(node, ex.AggregationType) or node.kind == "AGGREGATE":
                return value
            return self._coerce_agg(value, node, env, building)
        if isinstance(node, ex.SimpleType):
            return self._coerce_simple(value, node, env)
        return value

    def _coerce_simple(
        self, value: object, node: ex.SimpleType, env: _Env | None
    ) -> object:
        v = _plain(value)
        if v is None:
            return value
        name = node.name
        if name == "BOOLEAN" and v is UNKNOWN:
            raise EvalError("UNKNOWN is not a BOOLEAN value (8.1.5)")
        if name == "REAL" and node.width is not None and _is_num(v):
            precision = self._const_int(node.width, env)
            if precision is not None and precision > 0:
                rounded = _round_real(float(_num(v, "REAL")), precision)
                if value is v:
                    return rounded
                if isinstance(value, Typed) and value.value is v:
                    return Typed(value.type, rounded)
                return value
        if name == "INTEGER" and isinstance(v, float):
            if not v.is_integer():
                raise EvalError(f"{v} is not an INTEGER value (8.1.3)")
            return int(v) if value is v else value
        if name in ("STRING", "BINARY") and node.width is not None:
            size = (
                len(v) if isinstance(v, str) and name == "STRING"
                else len(v.bits) if isinstance(v, Bits) and name == "BINARY"
                else None
            )  # fmt: skip
            width = self._const_int(node.width, env)
            if (
                size is not None
                and width is not None
                and (size > width or (node.fixed and size != width))
            ):
                unit = "characters" if name == "STRING" else "bits"
                fixed = " FIXED" if node.fixed else ""
                raise EvalError(
                    f"a value of {size} {unit} is not a {name}({width}){fixed} "
                    "value (8.1.6, 8.1.7)"
                )
        return value

    def _coerce_agg(
        self, value: Agg, node: ex.AggregationType, env: _Env | None, building: bool
    ) -> Agg:
        kind = node.kind
        items = value.items
        if kind == "SET" and value.kind != "SET":
            items = self._set_union((), items, None)  # duplicates dropped
        declared_lo = self._const_int(node.low, env)
        declared_hi = self._const_int(node.high, env)
        low = value.low
        if kind == "ARRAY":
            if declared_lo is not None:
                low = declared_lo
            elif value.kind != "ARRAY":
                low = 1
            if declared_lo is not None and declared_hi is not None:
                size = declared_hi - declared_lo + 1
                if len(items) > size:
                    raise EvalError(
                        f"{len(items)} elements do not fit ARRAY "
                        f"[{declared_lo}:{declared_hi}] (8.2.1)"
                    )
                if size - len(items) < 1_000_000:
                    self.tick(size - len(items))
                    items = items + [None] * (size - len(items))
        else:
            if value.kind == "ARRAY":
                low = 1
            n = len(items)
            if (declared_lo is not None and n < declared_lo and not building) or (
                declared_hi is not None and n > declared_hi
            ):
                shown_hi = "?" if declared_hi is None else declared_hi
                raise EvalError(
                    f"{n} elements are outside {kind} [{declared_lo or 0}:{shown_hi}]"
                    " (8.2.2-8.2.4)"
                )
        if node.unique and kind in ("LIST", "ARRAY") and self._duplicated(items):
            article = "an" if kind == "ARRAY" else "a"
            raise EvalError(f"{article} {kind} OF UNIQUE has a duplicate (8.2)")
        if items and self._constraining(node.element):
            coerced = [
                self.coerce(x, node.element, env, building=building) for x in items
            ]
            if any(c is not x for c, x in zip(coerced, items, strict=True)):
                items = coerced
        if kind == "ARRAY":
            bound_lo = declared_lo if node.low is not None else value.bound_lo
            bound_hi = declared_hi if node.high is not None else value.bound_hi
        else:  # no bounds declared: [0:?] (8.2.2-8.2.4, 15.10 b, 15.13 b)
            bound_lo = declared_lo if node.low is not None else 0
            bound_hi = declared_hi if node.high is not None else None
        if (
            items is value.items
            and kind == value.kind
            and low == value.low
            and (value.bound_lo, value.bound_hi) == (bound_lo, bound_hi)
        ):
            return value
        return Agg(items, kind, low, bound_lo, bound_hi)

    def _constraining(self, node: ex.TypeNode | None) -> bool:
        """Whether `coerce` can reject or change a value of this type."""
        if isinstance(node, ex.NamedType):
            node = self._underlying(node.name)
        if isinstance(node, ex.SimpleType):
            return node.name in ("BOOLEAN", "INTEGER") or node.width is not None
        return isinstance(node, ex.AggregationType) and node.kind != "AGGREGATE"

    def _duplicated(self, items: list[object]) -> bool:
        """Whether two elements are instance equal (`?` never is)."""
        seen: set[object] = set()
        rest: list[object] = []
        for x in items:
            v = _plain(x)
            if v is None:
                continue
            if isinstance(v, Entity):
                key: object = ("entity", id(v))
            elif isinstance(v, bool | int | float | str | Bits):
                key = (type(v).__name__ if not _is_num(v) else "num", v)
            else:
                rest.append(x)
                continue
            if key in seen:
                return True
            seen.add(key)
        return any(
            self.instance_eq(x, y) is True
            for i, x in enumerate(rest[:500])
            for y in rest[i + 1 : 500]
        )

    def _copy(self, v: object) -> object:
        """Copy mutable values (aggregates, constructed entities).

        An aggregate's copy counts its elements against the step budget.
        """
        if isinstance(v, Agg):
            self.tick(len(v.items))
            return v.copy()
        if isinstance(v, NewEntity):
            return NewEntity({k: list(vs) for k, vs in v.partials.items()}, v.types())
        return v

    # -- statements -----------------------------------------------------------
    def exec_block(self, body: Iterable[ex.Stmt], env: _Env) -> None:
        """Execute statements in order."""
        for stmt in body:
            self.exec(stmt, env)

    def exec(self, stmt: ex.Stmt, env: _Env) -> None:
        """Execute one statement."""
        self.tick()
        match stmt:
            case ex.NullStmt():
                return
            case ex.Assignment(target=target, value=value):
                # 13.3.1: an entity is assigned by reference, other values copied
                v = self.eval(value, env)
                self.assign(target, self._copy(v) if isinstance(v, Agg) else v, env)
            case ex.ProcedureCall(name=name, args=args):
                self.call_procedure(name, args, env)
            case ex.If(condition=cond, then=then, otherwise=otherwise):
                branch = (
                    then if _logical(self.eval(cond, env), "IF") is True else otherwise
                )
                self.exec_block(branch, env)
            case ex.Case(selector=selector, actions=actions, otherwise=otherwise):
                selected = self.eval(selector, env)
                for labels, action in actions:
                    if any(
                        self.value_eq(selected, self.eval(lb, env)) is True
                        for lb in labels
                    ):
                        self.exec(action, env)
                        return
                if otherwise is not None:
                    self.exec(otherwise, env)
            case ex.Compound(body=body):
                self.exec_block(body, env)
            case ex.Repeat():
                self.repeat(stmt, env)
            case ex.Alias(name=name, target=target, body=body):
                scope = _Env(vars={name.upper(): self.eval(target, env)}, parent=env)
                scope.static[name.upper()] = (target, env, False)
                self.exec_block(body, scope)
            case ex.Return(value=value):
                raise _Return(None if value is None else self.eval(value, env))
            case ex.Escape():
                raise _Escape
            case ex.Skip():
                raise _SkipIteration

    def repeat(self, stmt: ex.Repeat, env: _Env) -> None:
        """Execute a REPEAT statement."""
        scope = _Env(parent=env)
        counter: Iterator[int | float] | None = None
        if (
            stmt.variable is not None
            and stmt.start is not None
            and stmt.stop is not None
        ):
            # 13.9.1 b: evaluated once; c: an indeterminate one -> not executed
            start = _plain(self.eval(stmt.start, env))
            stop = _plain(self.eval(stmt.stop, env))
            step = _plain(self.eval(stmt.step, env)) if stmt.step is not None else 1
            if start is None or stop is None or step is None:
                return
            counter = _loop_values(
                _num(start, "REPEAT"), _num(stop, "REPEAT"), _num(step, "REPEAT")
            )
        while True:
            self.tick()
            if counter is not None:
                try:
                    scope.vars[(stmt.variable or "").upper()] = next(counter)
                except StopIteration:
                    return
            if (
                stmt.while_ is not None
                and _logical(self.eval(stmt.while_, scope), "WHILE") is not True
            ):
                return
            try:
                self.exec_block(stmt.body, scope)
            except _Escape:
                return
            except _SkipIteration:
                pass
            if (
                stmt.until is not None
                and _logical(self.eval(stmt.until, scope), "UNTIL") is True
            ):
                return

    def assigned(
        self,
        value: object,
        node: ex.TypeNode | None,
        env: _Env | None = None,
        *,
        building: bool = False,
        declared: bool = True,
    ) -> object:
        """`coerce`, then the rest of 13.3.2 for a variable or parameter.

        The value must satisfy the domain rules of the variable's defined
        type (b; a rule that cannot be evaluated is not held against it), and
        a constructed entity must be a valid complex instance (Annex B).
        With `declared`, a value of a defined type (not a SELECT, an
        enumeration or an entity) becomes `Typed`: TYPEOF reports the type
        it belongs to by declaration (15.25 a). Arguments are not
        `declared`: NOTE 2 keeps the actual parameter's type.

        Raises:
            EvalError: The value cannot be assigned.
        """
        value = self.coerce(value, node, env, building=building)
        if declared and isinstance(node, ex.NamedType):
            value = self._declared_as(value, node.name.upper())
        if isinstance(value, NewEntity):
            why = self._invalid_complex(value)
            if why is not None:
                raise EvalError(
                    f"a partial complex entity value ({why}) cannot be assigned "
                    "or passed (13.3.2, Annex B)"
                )
        if isinstance(node, ex.NamedType) and _plain(value) is not None:
            self._domain_check(value, node.name)
        return value

    def _declared_as(self, value: object, key: str) -> object:
        """`value` as a member of the defined type `key` (15.25 a)."""
        td = self.schema.types.get(key)
        if td is None or td.kind != "alias" or _plain(value) is None:
            return value
        inner = value
        while isinstance(inner, Typed):
            if inner.type == key:
                return value
            inner = inner.value
        return Typed(key, value)

    def _domain_check(self, value: object, type_name: str) -> None:
        """13.3.2 b: FALSE from a domain rule of the type (or its bases)."""
        key = type_name.upper()
        for _ in range(20):
            td = self.schema.types.get(key)
            if td is None:
                return
            for label, text in td.where_rules:
                if self._domain_rule(td.name, label, text, value) is False:
                    raise EvalError(
                        f"{_kind(value)} value violates the domain rule "
                        f"{td.name}.{label} of the variable's type (13.3.2 b)"
                    )
            node = td.alias.node if td.kind == "alias" and td.alias else None
            if not isinstance(node, ex.NamedType):
                return
            key = node.name.upper()

    def _domain_rule(
        self, type_name: str, label: str, text: str, value: object
    ) -> Logical:
        """One domain rule on `value` (UNKNOWN when it cannot be evaluated)."""
        rule = (type_name.upper(), label.upper())
        if rule not in self._domain_rules:
            self._domain_rules[rule] = ex.parse_expression(text)
        parsed = self._domain_rules[rule]
        if parsed is None:
            return UNKNOWN  # unparsable text: not judged
        memo = _arg_key(value)
        cache_key = (*rule, memo)
        if memo is not _MISSING and cache_key in self._domain_results:
            return self._domain_results[cache_key]
        env = _Env(vars={"SELF": value}, parent=self.globals)
        try:
            result: Logical = _logical(self.eval(parsed, env), "WHERE")
        except EvalError:
            result = UNKNOWN
        if memo is not _MISSING:
            self._domain_results[cache_key] = result
        return result

    def _invalid_complex(self, value: NewEntity) -> str | None:
        """Why a constructed value is no complex entity instance (Annex B)."""
        schema = self.schema
        names: set[str] = set()
        for k in value.partials:
            decl = schema.entities.get(k)
            if decl is None:
                return None  # an algorithm-local or unknown entity: not judged
            names.add(decl.name.upper())
        for n in sorted(names):
            missing = sorted(schema.supertype_closure(n) - names)
            if missing:
                return f"{n} lacks the partial value of its supertype {missing[0]}"
        for n in sorted(names):
            decl = schema.entities[n]
            constraints = schema.constraints_for(n)
            abstract = decl.abstract or any(c.abstract for c in constraints)
            if abstract and not any(
                o != n and n in schema.supertype_closure(o) for o in names
            ):
                return f"{n} is ABSTRACT and none of its subtypes is present"
            for expr in [decl.supertype_expr, *(c.expr for c in constraints)]:
                if expr is None:
                    continue
                chosen = frozenset(names) & annex_b.names(expr)
                if chosen and not annex_b.legal(expr, chosen):
                    return (
                        f"{n} declares SUPERTYPE OF ({annex_b.supertype_text(expr)}),"
                        f" which excludes {', '.join(sorted(chosen))}"
                    )
        return None

    def assign(self, target: ex.Expr, value: object, env: _Env) -> None:
        """Assign to a variable or a qualified part of one (13.3).

        13.3.2: an element of an ARRAY or LIST (in place) or of a STRING or
        BINARY (one character or bit, written back), a range of a STRING or
        BINARY (whose length may change, NOTEs 2-3), an attribute of a
        constructed entity (shared by reference, 13.3.1) and a group's
        partial value. Anything else, an indeterminate value being
        qualified, or an index outside the value, is an error. Model
        instances are not changed: statements "do not affect the entity
        instances within the domain" (clause 13).

        Raises:
            EvalError: The assignment is not possible.
        """
        match target:
            case ex.Name(name=name):
                key = name.upper()
                scope = env.find(key)
                if scope is None:
                    raise EvalError(f"assignment to undeclared {name!r}")
                scope.vars[key] = self.assigned(
                    value, scope.types.get(key), scope, building=True
                )
            case ex.IndexQualifier(base=base, low=low, high=high):
                self._assign_index(base, low, high, value, env)
            case ex.AttributeQualifier(base=base, attribute=attribute):
                self._assign_attribute(base, attribute, value, env)
            case ex.GroupQualifier(base=base, entity=entity):
                owner = _plain(self.eval(base, env))
                if isinstance(owner, _GroupView):
                    owner = owner.entity
                key = entity.upper()
                part = value.partials.get(key) if isinstance(value, NewEntity) else None
                if not isinstance(owner, NewEntity) or key not in owner.partials:
                    raise EvalError(
                        f"group assignment: the value has no partial {key} to "
                        "replace (13.3.2)"
                    )
                if part is None:
                    raise EvalError(f"group assignment needs a {key} partial value")
                owner.partials[key] = list(part)
            case _:
                raise EvalError(f"cannot assign to {type(target).__name__}")

    def _assign_index(
        self,
        base: ex.Expr,
        low: ex.Expr,
        high: ex.Expr | None,
        value: object,
        env: _Env,
    ) -> None:
        container = _plain(self.eval(base, env))
        if container is None:
            raise EvalError(
                "an element of an indeterminate value cannot be assigned (13.3.2)"
            )
        i = _int_of(self.eval(low, env), "index")
        j = i if high is None else _int_of(self.eval(high, env), "index")
        if isinstance(container, Agg):
            if high is not None:
                raise EvalError("a range can only be assigned in a BINARY or STRING")
            if container.kind in ("BAG", "SET"):
                raise EvalError(
                    f"an element of a {container.kind} cannot be assigned: only of "
                    "an ARRAY, BINARY, LIST or STRING (13.3.2)"
                )
            at = i - container.low
            if not 0 <= at < len(container.items):
                raise EvalError(f"index {i} is outside the {container.kind} (13.3.2)")
            element = self._element_type(base, env)
            container.items[at] = (
                value if element is None else self.coerce(value, element, env)
            )
            return
        if isinstance(container, str | Bits):
            text = container if isinstance(container, str) else container.bits
            v = _plain(value)
            part = v if isinstance(v, str) else v.bits if isinstance(v, Bits) else None
            if part is None or isinstance(v, str) != isinstance(container, str):
                raise EvalError(f"cannot put {_kind(v)} into {_kind(container)}")
            if not 1 <= i <= j <= len(text):
                raise EvalError(f"[{i}:{j}] is outside the {_kind(container)} (13.3.2)")
            new = text[: i - 1] + part + text[j:]
            self.assign(base, new if isinstance(container, str) else Bits(new), env)
            return
        raise EvalError(f"cannot assign to an element of {_kind(container)}")

    def _element_type(self, target: ex.Expr, env: _Env) -> ex.TypeNode | None:
        """The declared element type of the aggregate `target` names."""
        node: ex.TypeNode | None = None
        match target:
            case ex.Name(name=name):
                scope = env.find(name.upper())
                node = None if scope is None else scope.types.get(name.upper())
            case ex.IndexQualifier(base=base, high=None):
                node = self._element_type(base, env)
            case _:
                return None
        if isinstance(node, ex.NamedType):
            node = self._underlying(node.name)
        return node.element if isinstance(node, ex.AggregationType) else None

    def _assign_attribute(
        self, base: ex.Expr, attribute: str, value: object, env: _Env
    ) -> None:
        owner = _plain(self.eval(base, env))
        groups: frozenset[str] | None = None
        if isinstance(owner, _GroupView):
            groups = frozenset({owner.group})
            owner = owner.entity
        if owner is None:
            raise EvalError(
                "an attribute of an indeterminate value cannot be assigned (13.3.2)"
            )
        if isinstance(owner, ModelEntity):
            raise EvalError("statements do not change the instances being checked (13)")
        if not isinstance(owner, NewEntity):
            raise EvalError(f"attribute assignment on {_kind(owner)}")
        key = attribute.upper()
        for entity_name, values in owner.partials.items():
            if groups is not None and entity_name not in groups:
                continue
            for i, a in enumerate(self.own_attributes(entity_name)):
                if a.name.upper() == key and i < len(values):
                    node = a.type.node
                    values[i] = value if node is None else self.coerce(value, node)
                    return
        raise EvalError(f"the value has no attribute {attribute!r} to assign")

    def call_procedure(self, name: str, args: Sequence[ex.Expr], env: _Env) -> None:
        """Call a built-in (INSERT/REMOVE) or schema procedure."""
        key = name.upper()
        if key in ("INSERT", "REMOVE"):
            values = [self.eval(a, env) for a in args]
            if any(_plain(v) is None for v in values):
                return  # not performed with an indeterminate parameter (16)
            agg = _plain(values[0]) if values else None
            if not isinstance(agg, Agg) or agg.kind != "LIST":
                raise EvalError(f"{key} needs a LIST (16.1, 16.2)")
            if key == "INSERT":
                if len(values) != 3:
                    raise EvalError("INSERT takes 3 arguments")
                p = _int_of(values[2], "INSERT")
                if not 0 <= p <= len(agg.items):
                    raise EvalError("INSERT position out of range")
                agg.items.insert(p, values[1])
            else:
                if len(values) != 2:
                    raise EvalError("REMOVE takes 2 arguments")
                p = _int_of(values[1], "REMOVE")
                if not 1 <= p <= len(agg.items):
                    raise EvalError("REMOVE position out of range")
                del agg.items[p - 1]
            # the variable keeps its declared type (bounds, UNIQUE)
            self.assign(args[0], agg, env)
            return
        proc = env.procedure(key)
        if proc is None:
            raise EvalError(f"unknown procedure {name!r}")
        values = [self.eval(a, env) for a in args]
        frame = self.invoke(proc, values, env)
        if not isinstance(frame, dict):  # pragma: no cover - procedures return vars
            return
        params = [(n.upper(), p.var) for p in proc.params for n in p.names]
        for (pname, var), arg in zip(params, args, strict=False):
            if var and isinstance(arg, ex.Name):
                self.assign(arg, frame.get(pname), env)


_MISSING: Final = object()
_CONSTANT_PENDING: Final = object()


def _arg_key(v: object) -> object:
    """A hashable identity for a memoizable argument (or `_MISSING`)."""
    match v:
        case ModelEntity():
            return ("#", v.inst.id)
        case None | bool() | int() | float() | str() | Unknown() | Bits() | EnumValue():
            return (type(v).__name__, v)
        case Typed(type=t, value=inner):
            k = _arg_key(inner)
            return _MISSING if k is _MISSING else ("T", t, k)
    return _MISSING


def _constant_init(c: ex.ConstantDecl) -> ex.Expr | None:
    return c.value


def _local_init(lv: ex.LocalVar) -> ex.Expr | None:
    return lv.init


def _in_dependency_order[T](
    items: Sequence[T],
    names: Callable[[T], Iterable[str]],
    init: Callable[[T], ex.Expr | None],
) -> list[T]:
    """`items` reordered so each comes after the items its initialiser names.

    Stable: items already in a valid order keep it; a cycle (illegal, 9.4,
    9.5.4) leaves the rest in declaration order.
    """
    declared = {n.upper() for item in items for n in names(item)}
    pending = list(items)
    done: set[str] = set()
    out: list[T] = []
    while pending:
        ready = 0  # on a cycle: the first in declaration order
        for i, candidate in enumerate(pending):
            expr = init(candidate)
            needs = set(ex.free_names(expr)) & declared if expr is not None else set()
            if needs <= done:
                ready = i
                break
        item = pending.pop(ready)
        out.append(item)
        done |= {n.upper() for n in names(item)}
    return out


def _memo_key(fn: ex.FunctionDecl, values: list[object]) -> tuple[object, ...] | None:
    if any(p.var for p in fn.params):
        return None
    keys = [_arg_key(v) for v in values]
    if any(k is _MISSING for k in keys):
        return None
    return (id(fn), *keys)


def _is_var(fn: ex.FunctionDecl | ex.ProcedureDecl, name: str) -> bool:
    return any(p.var and name in (n.upper() for n in p.names) for p in fn.params)


def _loop_values(
    start: int | float, stop: int | float, step: int | float
) -> Iterator[int | float]:
    """13.9.1: the loop variable's values (a NUMBER: REAL bounds are fine).

    d: none when the increment is zero or points away from `stop`; else
    `start`, then each value plus the increment while it lies between the
    two bounds, both included.
    """
    if step == 0 or (step > 0 and start > stop) or (step < 0 and start < stop):
        return
    low, high = min(start, stop), max(start, stop)
    value = start
    while low <= value <= high:
        yield value
        value += step


def _all_logical(values: Iterable[Logical]) -> Logical:
    result: Logical = True
    for v in values:
        result = _and(result, v)
        if result is False:
            return False
    return result


def _refs(value: object) -> Iterator[int]:
    if isinstance(value, EntityRef):
        yield value.id
    elif isinstance(value, list):
        for v in value:
            yield from _refs(v)
    elif isinstance(value, TypedParameter):
        for v in value.parameters:
            yield from _refs(v)


# --------------------------------------------------------------------------
# Built-in functions (clause 15)
# --------------------------------------------------------------------------

type _Builtin = Callable[[Interpreter, list[object]], object]


def _arity(args: list[object], n: int, name: str) -> list[object]:
    if len(args) != n:
        raise EvalError(f"{name} takes {n} argument(s), got {len(args)}")
    return [_plain(a) for a in args]


def _math(fn: Callable[[float], float], name: str) -> _Builtin:
    def call(_: Interpreter, args: list[object]) -> object:
        """Call a function, built-in function or entity constructor."""
        (v,) = _arity(args, 1, name)
        if v is None:
            return None
        if not _is_num(v):
            raise EvalError(f"{name} needs a number")
        x = float(_num(v, name))
        if name in BUILTIN_CONDITIONS:
            clause, holds, wording = BUILTIN_CONDITIONS[name]
            if not holds(x):
                raise EvalError(f"{name}({_plain(v)}): {wording} ({clause})")
        try:
            return fn(x)
        except (ValueError, OverflowError) as exc:
            raise EvalError(f"{name}: {exc}") from None

    return call


def _exact(result: float, v: float) -> float:
    """A result within rounding error of zero is zero.

    Clause 15 assumes exact results: SIN(PI) is 0.0 (15.21's example), not
    the 1.2E-16 a float computes from the float nearest to pi.
    """
    return 0.0 if abs(result) <= 4 * _EPSILON * max(1.0, abs(v)) else result


def _power(x: float, y: float) -> float:
    """`x ** y` (12.1), raising where it has no value of the result's type.

    Two INTEGERs give an INTEGER (12.1), which a negative exponent cannot
    (`2 ** -1`) unless the base is 1 or -1; a negative base with a
    fractional exponent has no real value (Python would give a complex one).
    """
    if isinstance(x, int) and isinstance(y, int) and y < 0 and abs(x) > 1:
        raise EvalError(f"{x} ** {y}: two INTEGERs give an INTEGER (12.1)")
    result: object = x**y
    if isinstance(result, complex):
        raise EvalError(f"{x} ** {y} has no real value")
    if isinstance(x, int) and isinstance(y, int):
        return int(cast("float", result))  # (-1) ** -1 is the float -1.0
    return cast("float", result)


#: Up to this many elements a SET union scans for each instead of indexing.
_SCAN_UNION: Final = 4

_EPSILON: Final = 2.0**-52


def _sin(v: float) -> float:
    return _exact(math.sin(v), v)


def _cos(v: float) -> float:
    return _exact(math.cos(v), v)


def _tan(_: Interpreter, args: list[object]) -> object:
    """TAN, `?` at an odd multiple of pi/2 (15.24)."""
    (v,) = _arity(args, 1, "TAN")
    if v is None:
        return None
    if not _is_num(v):
        raise EvalError("TAN needs a number")
    x = float(_num(v, "TAN"))
    if _cos(x) == 0.0:
        return None
    return _exact(math.tan(x), x)


def _abs(_: Interpreter, args: list[object]) -> object:
    (v,) = _arity(args, 1, "ABS")
    if v is None:
        return None
    if not _is_num(v):
        raise EvalError("ABS needs a number")
    return abs(_num(v, "ABS"))


def _atan(_: Interpreter, args: list[object]) -> object:
    a, b = _arity(args, 2, "ATAN")
    if a is None or b is None:
        return None
    if not (_is_num(a) and _is_num(b)):
        raise EvalError("ATAN needs numbers")
    fa, fb = float(_num(a, "ATAN")), float(_num(b, "ATAN"))
    if fb == 0.0:
        if fa == 0.0:
            raise EvalError("ATAN: V1 and V2 shall not both be zero (15.4)")
        return math.copysign(math.pi / 2, fa)
    return math.atan(fa / fb)


def _blength(_: Interpreter, args: list[object]) -> object:
    (v,) = _arity(args, 1, "BLENGTH")
    if v is None:
        return None
    if not isinstance(v, Bits):
        raise EvalError("BLENGTH needs a BINARY")
    return len(v.bits)


def _exists(_: Interpreter, args: list[object]) -> object:
    (v,) = _arity(args, 1, "EXISTS")
    return v is not None


def _agg_arg(v: object, name: str) -> Agg | None:
    if v is None:
        return None
    if not isinstance(v, Agg):
        raise EvalError(f"{name} needs an aggregate, got {_kind(v)}")
    return v


def _hibound(_: Interpreter, args: list[object]) -> object:
    (v,) = _arity(args, 1, "HIBOUND")
    agg = _agg_arg(v, "HIBOUND")
    if agg is None:
        return None
    if agg.kind == "ARRAY":
        return agg.low + len(agg.items) - 1
    return agg.bound_hi


def _lobound(_: Interpreter, args: list[object]) -> object:
    (v,) = _arity(args, 1, "LOBOUND")
    agg = _agg_arg(v, "LOBOUND")
    if agg is None:
        return None
    if agg.kind == "ARRAY":
        return agg.low
    if agg.bound_lo is None:
        raise EvalError("LOBOUND of an aggregate with unknown declared bounds")
    return agg.bound_lo


def _hiindex(_: Interpreter, args: list[object]) -> object:
    (v,) = _arity(args, 1, "HIINDEX")
    agg = _agg_arg(v, "HIINDEX")
    return None if agg is None else agg.low + len(agg.items) - 1


def _loindex(_: Interpreter, args: list[object]) -> object:
    (v,) = _arity(args, 1, "LOINDEX")
    agg = _agg_arg(v, "LOINDEX")
    return None if agg is None else agg.low


def _sizeof(_: Interpreter, args: list[object]) -> object:
    (v,) = _arity(args, 1, "SIZEOF")
    agg = _agg_arg(v, "SIZEOF")
    return None if agg is None else len(agg.items)


def _length(_: Interpreter, args: list[object]) -> object:
    (v,) = _arity(args, 1, "LENGTH")
    if v is None:
        return None
    if not isinstance(v, str):
        raise EvalError("LENGTH needs a STRING")
    return len(v)


def _nvl(_: Interpreter, args: list[object]) -> object:
    if len(args) != 2:
        raise EvalError("NVL takes 2 arguments")
    if _plain(args[0]) is not None:
        return args[0]
    if _plain(args[1]) is None:
        raise EvalError("the SUBSTITUTE of NVL shall not be indeterminate (15.18 b)")
    return args[1]


def _odd(_: Interpreter, args: list[object]) -> object:
    (v,) = _arity(args, 1, "ODD")
    if v is None:
        return None
    return _int_of(v, "ODD") % 2 == 1


def _rolesof(interp: Interpreter, args: list[object]) -> object:
    (v,) = _arity(args, 1, "ROLESOF")
    if v is None:
        return NameSet([], "SET", segments=2)
    if isinstance(v, NewEntity):
        # 15.20's example counts the roles a constructed value plays in
        # other local values: not tracked
        raise EvalError("ROLESOF of a constructed entity value is not evaluated")
    roles: list[object] = []
    if isinstance(v, ModelEntity):
        seen = set()
        for _, declaring, attr in interp.users().get(v.inst.id, []):
            role = f"{interp.prefix}.{declaring}.{attr}"
            if role not in seen:
                seen.add(role)
                roles.append(role)
    elif not isinstance(v, Entity):
        raise EvalError("ROLESOF needs an entity instance")
    return NameSet(roles, "SET", segments=2)


def _typeof(interp: Interpreter, args: list[object]) -> object:
    if len(args) != 1:
        raise EvalError("TYPEOF takes 1 argument")
    return interp.typeof(args[0])


def _usedin(interp: Interpreter, args: list[object]) -> object:
    if len(args) != 2:
        raise EvalError("USEDIN takes 2 arguments")
    target = _plain(args[0])
    role = _plain(args[1])
    if target is None or role is None:
        return Agg([], "BAG")  # 15.26
    if not isinstance(target, Entity):
        return Agg([], "BAG")
    if not isinstance(role, str):
        raise EvalError("USEDIN role must be a STRING")
    if role == "":
        return Agg(list(interp.usedin(target, None, None)), "BAG")
    parts = role.upper().split(".")
    if len(parts) < 2:
        return Agg([], "BAG")  # "the role R is not found" (15.26)
    entity, attribute = parts[-2], parts[-1]
    if entity not in interp.schema.entities:
        return Agg([], "BAG")
    return Agg(list(interp.usedin(target, entity, attribute)), "BAG")


def _value(_: Interpreter, args: list[object]) -> object:
    (v,) = _arity(args, 1, "VALUE")
    if v is None:
        return None
    if not isinstance(v, str):
        raise EvalError("VALUE needs a STRING")
    m = _LITERAL.fullmatch(v)
    if m is None:
        if _SIGNED.fullmatch(v):
            # a sign or blanks around a literal: 7.5 has no signed literals,
            # yet `'-5'` is plainly a number - not judged
            raise EvalError(f"VALUE({v!r}): not a literal as written (7.5)")
        return None
    return int(v) if m.group(1) is None else float(v)


def _value_in(interp: Interpreter, args: list[object]) -> object:
    if len(args) != 2:
        raise EvalError("VALUE_IN takes 2 arguments")
    agg = _agg_arg(_plain(args[0]), "VALUE_IN")
    if agg is None or _plain(args[1]) is None:
        return UNKNOWN
    result: Logical = False
    for x in agg.items:
        r = interp.value_eq(args[1], x)
        if r is True:
            return True
        if r is UNKNOWN:
            result = UNKNOWN
    return result


def _value_unique(interp: Interpreter, args: list[object]) -> object:
    (v,) = _arity(args, 1, "VALUE_UNIQUE")
    agg = _agg_arg(v, "VALUE_UNIQUE")
    if agg is None:
        return UNKNOWN
    result: Logical = True
    items = agg.items
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            interp.tick()
            r = interp.value_eq(items[i], items[j])
            if r is True:
                return False
            if r is UNKNOWN:
                result = UNKNOWN
    if any(_plain(x) is None for x in items):
        return UNKNOWN  # 15.29 c, also for a lone `?`
    return result


#: 7.5.2/7.5.3: integer_literal | digits '.' [digits] ['e' [sign] digits].
_LITERAL = re.compile(r"\d+(\.\d*(?:[eE][+-]?\d+)?)?")
_SIGNED = re.compile(r"\s*[+-]?\s*\d+(\.\d*(?:[eE][+-]?\d+)?)?\s*")

#: 15.9.1: [sign]width[.decimals]type (a leading zero keeps zeros).
_SYMBOLIC = re.compile(r"([+-]?)(0?)([1-9]\d*)(?:\.(\d+))?([IFE])")


def _format(interpreter: Interpreter, args: list[object]) -> object:
    """`FORMAT(n, f)` (15.9): symbolic, picture and standard representations.

    Symbolic `[sign]width[.decimals]type` follows 15.9.1's text: the first
    character is the sign (a minus; for a non-negative number a space, or a
    plus with `+` - a space for zero), preceded by blanks (or followed by
    zeros, for a zero-prefixed width) up to `width`; a longer result is
    returned whole. Table 20 drops that space when the width is full
    (`'1.23E+02'` for 8.2E): where the two disagree the call raises
    `EvalError`, as do formats breaking 15.9.1's rules, rounding ties
    (the rounding rule is not given) and pictures 15.9.2 leaves open.
    """
    if len(args) != 2:
        raise EvalError("FORMAT takes 2 arguments")
    n, f = (_plain(a) for a in args)
    if n is None or f is None:
        return None
    if isinstance(n, bool) or not isinstance(n, int | float) or not isinstance(f, str):
        raise EvalError("FORMAT needs a NUMBER and a STRING")
    if not math.isfinite(n):
        raise EvalError("FORMAT of a non-finite number")
    if f == "":  # 15.9.3
        f = "7I" if isinstance(n, int) else "10.1E"
    m = _SYMBOLIC.fullmatch(f)
    if m is None:
        return _picture(n, f)
    sign, zeros, width_text, decimals_text, kind = m.groups()
    width = int(width_text)
    decimals = None if decimals_text is None else int(decimals_text)
    interpreter.tick(width + (decimals or 0))  # the text it builds
    if kind == "I" and decimals is not None:
        raise EvalError(f"FORMAT {f!r}: type I takes no decimals (15.9.1)")
    if decimals == 0:
        raise EvalError(f"FORMAT {f!r}: decimals shall be positive (15.9.1)")
    least = {"I": 3, "F": 4, "E": 7}[kind]  # "greater than two" for I
    if width < least:
        raise EvalError(f"FORMAT {f!r}: the width shall be at least {least} (15.9.1)")
    if kind == "E" and decimals is None:
        raise EvalError(f"FORMAT {f!r}: type E needs its decimals (15.9.1)")
    number = _exact_decimal(n)
    if kind == "I":
        body = str(abs(_rounded(number, 0)))
    elif kind == "F":
        body = f"{abs(_rounded(number, 2 if decimals is None else decimals)):f}"
    else:
        body = _exponential(abs(number), decimals or 0, zero_mantissa=bool(zeros))
    if number < 0:
        mark = "-"
    elif sign == "+" and number > 0:
        mark = "+"
    else:
        mark = " "
    text = mark + body
    if len(text) > width:
        if mark == " ":
            raise EvalError(f"FORMAT {f!r} of {n!r}: 15.9.1 and Table 20 disagree")
        return text
    if zeros and kind != "E":
        return mark + body.rjust(width - 1, "0")
    return text.rjust(width)


def _exact_decimal(n: int | float) -> decimal.Decimal:
    """A number as the decimal it was written as (`repr` of a float)."""
    return decimal.Decimal(repr(n)) if isinstance(n, float) else decimal.Decimal(n)


def _rounded(number: decimal.Decimal, places: int) -> decimal.Decimal:
    """`number` rounded to `places` decimals; a tie raises (no rule given)."""
    quantum = decimal.Decimal(1).scaleb(-places)
    context = decimal.Context(prec=max(28, number.adjusted() + places + 2))
    up = number.quantize(quantum, decimal.ROUND_HALF_UP, context)
    down = number.quantize(quantum, decimal.ROUND_HALF_DOWN, context)
    if up != down:
        raise EvalError(f"FORMAT: {number} is halfway between two roundings")
    return up


def _exponential(number: decimal.Decimal, decimals: int, *, zero_mantissa: bool) -> str:
    """`d.ddE+xx` (or `0.ddE+xx`), the exponent signed with 2+ digits."""
    if number == 0:
        exponent = 0
        mantissa = _rounded(number, decimals)
    else:
        exponent = number.adjusted() + (1 if zero_mantissa else 0)
        mantissa = _rounded(number.scaleb(-exponent), decimals)
        if mantissa >= (1 if zero_mantissa else 10):  # 9.99 rounded up
            exponent += 1
            mantissa = _rounded(number.scaleb(-exponent), decimals)
    digits = f"{abs(exponent):02d}"
    return f"{mantissa:f}E{'-' if exponent < 0 else '+'}{digits}"


def _picture(n: int | float, f: str) -> str:
    """15.9.2: one character of the result per picture character."""
    if "#" not in f:
        raise EvalError(f"FORMAT {f!r}: neither a symbolic format nor a picture")
    separators = [c for c in f if c in ",."]
    if len(set(separators)) == 2:
        point = "." if separators.index(",") < separators.index(".") else ","
        if separators.count(point) > 1:
            raise EvalError(f"FORMAT {f!r}: two decimal characters (15.9.2)")
    elif len(separators) > 1:
        raise EvalError(f"FORMAT {f!r}: separators 15.9.2 does not interpret")
    else:
        point = separators[0] if separators else ""
    at = f.index(point) if point else len(f)
    negative = n < 0
    if negative and not any(c in f for c in "-+("):
        raise EvalError(f"FORMAT {f!r}: no place for the sign of {n!r}")
    places = f[at:].count("#")
    number = abs(_rounded(_exact_decimal(n), places))
    whole, _, fraction = f"{number:f}".partition(".")
    if len(whole) > f[:at].count("#"):
        raise EvalError(f"FORMAT {f!r}: {n!r} does not fit the picture")
    out: list[str] = []
    digits = list(whole)
    for c in reversed(f[:at]):
        if c == "#":
            out.append(digits.pop() if digits else " ")
        elif c in ",.":
            out.append(c if digits else " ")
        else:
            out.append(_picture_sign(c, n))
    out.reverse()
    tail = list(fraction)
    for c in f[at:]:
        if c == "#":
            out.append(tail.pop(0))
        elif c == point and c in ",.":
            out.append(c)
        else:
            out.append(_picture_sign(c, n))
    return "".join(out)


def _picture_sign(c: str, n: int | float) -> str:
    """A sign or parenthesis of a picture for `n`; other characters as is."""
    if c == "+":
        return "+" if n > 0 else "-" if n < 0 else " "
    if c == "-":
        return "-" if n < 0 else " "
    if c in "()":
        return c if n < 0 else " "
    return c


#: Built-in functions by name.
BUILTINS: dict[str, _Builtin] = {
    "ABS": _abs,
    "ACOS": _math(math.acos, "ACOS"),
    "ASIN": _math(math.asin, "ASIN"),
    "ATAN": _atan,
    "BLENGTH": _blength,
    "COS": _math(_cos, "COS"),
    "EXISTS": _exists,
    "EXP": _math(math.exp, "EXP"),
    "FORMAT": _format,
    "HIBOUND": _hibound,
    "HIINDEX": _hiindex,
    "LENGTH": _length,
    "LOBOUND": _lobound,
    "LOG": _math(math.log, "LOG"),
    "LOG2": _math(math.log2, "LOG2"),
    "LOG10": _math(math.log10, "LOG10"),
    "LOINDEX": _loindex,
    "NVL": _nvl,
    "ODD": _odd,
    "ROLESOF": _rolesof,
    "SIN": _math(_sin, "SIN"),
    "SIZEOF": _sizeof,
    "SQRT": _math(math.sqrt, "SQRT"),
    "TAN": _tan,
    "TYPEOF": _typeof,
    "USEDIN": _usedin,
    "VALUE": _value,
    "VALUE_IN": _value_in,
    "VALUE_UNIQUE": _value_unique,
}
