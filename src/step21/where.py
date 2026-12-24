"""Evaluate EXPRESS WHERE rules, type domain rules and global rules.

Three kinds of rule are checked with `step21.interpreter`:

- **entity WHERE rules** (`ENTITY ... WHERE wr1 : ...;`) for every instance
  of the entity (subtypes included);
- **type domain rules** (`TYPE positive_length_measure = length_measure;
  WHERE wr1 : SELF > 0;`) for every attribute value of that type, inside
  aggregates and `SELECT` typed values too, and through alias chains;
- **global rules** (`RULE r FOR (e1, e2); ... WHERE ...; END_RULE;`) once per
  model, with the populations of the named entities.

A rule is reported violated only when it evaluates to a definite `FALSE`.
`UNKNOWN` and indeterminate results are not violations (Part 11), and an
evaluation the interpreter cannot complete — an unsupported construct, an
entity the schema does not know, the step budget running out — is counted in
`WhereStats.errors` with its reason, never reported as a violation.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field

from . import express as ex
from .interpreter import UNKNOWN, EvalError, Interpreter, Logical, _Env, _logical
from .model import (
    Derived,
    EntityInstance,
    EntityRef,
    Omitted,
    Parameter,
    StepModel,
    TypedParameter,
)
from .schema import Schema

__all__ = ["WhereIssue", "WhereStats", "build_inverse_index", "check_where_rules"]

#: A violation as (instance_id, owner, rule_label, message). `instance_id` is
#: None for global rules; `owner` is the entity, type or global rule name.
type WhereIssue = tuple[int | None, str, str, str]


# --- inverse reference index ---------------------------------------------


def _ref_ids(value: object) -> Iterator[int]:
    """Yield every entity id referenced directly inside `value`."""
    if isinstance(value, EntityRef):
        yield value.id
    elif isinstance(value, list):
        for v in value:
            yield from _ref_ids(v)
    elif isinstance(value, TypedParameter):
        for v in value.parameters:
            yield from _ref_ids(v)


def build_inverse_index(model: StepModel, schema: Schema) -> dict[int, Counter[str]]:
    """Index which attributes reference each instance.

    Args:
        model: The model to index.
        schema: Supplies attribute names, so references can be attributed to
            a role.

    Returns:
        `target_id -> Counter(role)`, where role is `"ENTITY.ATTR"` of the
        attribute holding the reference (the attribute's *declaring* entity),
        upper-cased.
    """
    index: dict[int, Counter[str]] = {}
    for inst in model:
        complex_ = inst.is_complex
        for rec in inst.records:
            attrs = (
                schema.own_attributes(rec.keyword)
                if complex_
                else schema.flat_attributes(rec.keyword)
            )
            if not attrs:
                continue
            for i, value in enumerate(rec.parameters):
                if i >= len(attrs):
                    break
                attr = attrs[i]
                role = f"{attr.declaring}.{attr.name}".upper()
                for tid in _ref_ids(value):
                    index.setdefault(tid, Counter())[role] += 1
    return index


# --- statistics -------------------------------------------------------------


@dataclass
class WhereStats:
    """Coverage and outcome counters for one rule-checking run.

    Attributes:
        rules_total: Distinct rules that applied (entity WHERE rules, type
            domain rules and global rules).
        rules_supported: Of those, rules evaluated to completion at least once.
        rules_skipped: Of those, rules never evaluated to completion.
        evaluations: Completed evaluations.
        violations: Completed evaluations that came out `FALSE`.
        unknown: Completed evaluations that came out `UNKNOWN`/indeterminate.
        errors: Evaluations that could not be completed (not violations).
        failures: Why evaluations could not be completed, with counts.
    """

    rules_total: int = 0
    rules_supported: int = 0
    rules_skipped: int = 0
    evaluations: int = 0
    violations: int = 0
    unknown: int = 0
    errors: int = 0
    failures: Counter[str] = field(default_factory=Counter)

    @property
    def coverage(self) -> float:
        """Fraction of distinct rules evaluated at least once (0.0 if none)."""
        return self.rules_supported / self.rules_total if self.rules_total else 0.0

    def __str__(self) -> str:
        return (
            f"{self.rules_supported}/{self.rules_total} distinct rules "
            f"evaluated ({self.coverage:.0%}), {self.evaluations} checks, "
            f"{self.violations} violations, {self.errors} not evaluated"
        )


# --- the checker ------------------------------------------------------------

#: Steps allowed for one entity/type rule evaluation, and for a global rule.
RULE_BUDGET = 400_000
GLOBAL_RULE_BUDGET = 20_000_000


class _Checker:
    def __init__(self, model: StepModel, schema: Schema, budget: int) -> None:
        self.model = model
        self.schema = schema
        self.budget = budget
        self.interp = Interpreter(model, schema, budget)
        self.stats = WhereStats()
        self.issues: list[WhereIssue] = []
        self._seen: set[tuple[str, str, str]] = set()
        self._done: set[tuple[str, str, str]] = set()
        self._domain_cache: dict[tuple[str, str, object], Logical | str] = {}
        self._last_reason = ""

    # -- bookkeeping ----------------------------------------------------------
    def _rule(self, rule: tuple[str, str, str]) -> None:
        if rule not in self._seen:
            self._seen.add(rule)
            self.stats.rules_total += 1

    def _evaluate(
        self, rule: tuple[str, str, str], expr: ex.Expr | None, env: _Env
    ) -> Logical | None:
        """Evaluate one rule; None when it could not be completed."""
        self._rule(rule)
        if expr is None:
            return self._failed("rule text could not be parsed")
        try:
            result = self.interp.run(
                lambda: _logical(self.interp.eval(expr, env), "WHERE")
            )
        except EvalError as exc:
            return self._failed(_reason(exc))
        except RecursionError:
            return self._failed("recursion too deep")
        except Exception as exc:  # pragma: no cover  # deliberate catch-all, see below
            # Deliberate: an interpreter bug on unusual data must degrade to
            # "not evaluated", never to a crash or a false violation.
            return self._failed(f"internal error: {type(exc).__name__}")
        self._done.add(rule)
        self.stats.evaluations += 1
        if result is UNKNOWN:
            self.stats.unknown += 1
        elif result is False:
            self.stats.violations += 1
        return result

    def _failed(self, reason: str) -> Logical | None:
        self._last_reason = reason
        self.stats.errors += 1
        self.stats.failures[reason] += 1
        return None  # typed like _evaluate: 'not evaluated'

    # -- entity WHERE rules -------------------------------------------------
    def entity_rules(self, inst: EntityInstance) -> None:
        ent = self.interp.entity(inst.id)
        keywords = {r.keyword.upper() for r in inst.records}
        rules: dict[tuple[str, str], str] = {}
        for kw in sorted(keywords):
            for owner, label, text in self.schema.where_rules_for(kw):
                rules.setdefault((owner, label), text)
        for (owner, label), text in rules.items():
            rule = ("entity", owner, label)
            if ent is None:
                self._rule(rule)
                self._failed("instance type not resolvable in the schema")
                continue
            env = _Env(
                vars={"SELF": ent}, parent=self.interp.globals, entity=ent, owner=owner
            )
            if self._evaluate(rule, ex.parse_expression(text), env) is False:
                self.issues.append(
                    (
                        inst.id,
                        owner,
                        label,
                        f"WHERE rule {owner}.{label} is not satisfied",
                    )
                )

    # -- type domain rules --------------------------------------------------
    def domain_rules(self, inst: EntityInstance) -> None:
        if self.interp.closure(inst.id) is None:
            return
        for rec in inst.records:
            attrs = (
                self.schema.own_attributes(rec.keyword)
                if inst.is_complex
                else self.schema.flat_attributes(rec.keyword)
            )
            if attrs is None or len(attrs) != len(rec.parameters):
                continue
            for attr, value in zip(attrs, rec.parameters, strict=True):
                node = attr.type.node
                if node is not None:
                    self._domain(value, node, inst.id, attr.name, 0)

    def _domain(
        self, value: Parameter, node: ex.TypeNode, inst_id: int, attr: str, depth: int
    ) -> None:
        if depth > 16 or value is None or isinstance(value, Omitted | Derived):
            return
        if isinstance(node, ex.AggregationType):
            if isinstance(value, list):
                for item in value:
                    self._domain(item, node.element, inst_id, attr, depth + 1)
            return
        if not isinstance(node, ex.NamedType):
            return
        key = node.name.upper()
        td = self.schema.types.get(key)
        if td is None:
            return
        if td.kind == "select":
            if isinstance(value, TypedParameter) and len(value.parameters) == 1:
                inner = ex.NamedType(value.keyword.upper())
                self._domain(value.parameters[0], inner, inst_id, attr, depth + 1)
            return
        for label, text in td.where_rules:
            result = self._domain_rule(key, label, text, value)
            if result is False:
                self.issues.append(
                    (
                        inst_id,
                        key,
                        label,
                        f"domain rule {key}.{label} is not satisfied by "
                        f"attribute {attr!r}",
                    )
                )
        if td.kind == "alias" and td.alias is not None and td.alias.node is not None:
            self._domain(value, td.alias.node, inst_id, attr, depth + 1)

    def _domain_rule(
        self, type_name: str, label: str, text: str, value: Parameter
    ) -> Logical | None:
        rule = ("type", type_name, label)
        cache_key = (type_name, label, _freeze(value))
        cached = self._domain_cache.get(cache_key)
        if cached is not None:
            self._rule(rule)
            if isinstance(cached, str):
                return self._failed(cached)
            self.stats.evaluations += 1
            self._done.add(rule)
            if cached is UNKNOWN:
                self.stats.unknown += 1
            elif cached is False:
                self.stats.violations += 1
            return cached
        try:
            self_value = self.interp.convert(value, ex.NamedType(type_name))
        except EvalError as exc:
            self._rule(rule)
            reason = _reason(exc)
            self._domain_cache[cache_key] = reason
            return self._failed(reason)
        env = _Env(vars={"SELF": self_value}, parent=self.interp.globals)
        result = self._evaluate(rule, ex.parse_expression(text), env)
        if result is None:
            self._domain_cache[cache_key] = self._last_reason
            return None
        self._domain_cache[cache_key] = result
        return result

    # -- global rules -----------------------------------------------------------
    def global_rules(self) -> None:
        for decl in self.schema.rules.values():
            # 11.4.3: a rule of an interfaced schema applies only when every
            # entity it is FOR is interfaced (in the governing schema's pool)
            if all(self.schema.in_pool(e) for e in decl.entities):
                self.global_rule(decl)

    def global_rule(self, decl: ex.RuleDecl) -> None:
        interp = self.interp
        env = _Env(parent=interp.globals)
        try:
            interp.budget = GLOBAL_RULE_BUDGET
            interp.run(lambda: self._prepare_rule(decl, env))
        except (EvalError, RecursionError) as exc:
            for rule in decl.where:
                self._rule(("global", decl.name.upper(), rule.label))
                self._failed(
                    _reason(exc) if isinstance(exc, EvalError) else "recursion too deep"
                )
            return
        finally:
            interp.budget = self.budget
        for rule in decl.where:
            key = ("global", decl.name.upper(), rule.label)
            interp.budget = GLOBAL_RULE_BUDGET
            try:
                result = self._evaluate(key, rule.expr, env)
            finally:
                interp.budget = self.budget
            if result is False:
                self.issues.append(
                    (
                        None,
                        decl.name.upper(),
                        rule.label,
                        f"global rule {decl.name}.{rule.label} is not satisfied",
                    )
                )

    def _prepare_rule(self, decl: ex.RuleDecl, env: _Env) -> None:
        """Bind the rule's constants and locals and run its statements."""
        interp = self.interp
        # declarations first: initialisers may call the rule's own functions
        interp.declare(decl.declarations, env)
        interp.initialise(decl, env)
        interp.exec_block(decl.body, env)

    def finish(self) -> tuple[list[WhereIssue], WhereStats]:
        self.stats.rules_supported = len(self._done)
        self.stats.rules_skipped = self.stats.rules_total - self.stats.rules_supported
        return self.issues, self.stats


def _reason(exc: EvalError) -> str:
    """A failure reason with instance ids and quoted names generalised."""
    text = re.sub(r"#\d+", "#n", str(exc))
    return re.sub(r"'[^']*'", "'…'", text)[:120]


def _freeze(value: object) -> object:
    if isinstance(value, list):
        return ("()", tuple(_freeze(v) for v in value))
    if isinstance(value, TypedParameter):
        return ("T", value.keyword.upper(), tuple(_freeze(v) for v in value.parameters))
    if isinstance(value, EntityRef):
        return ("#", value.id)
    try:
        hash(value)
    except TypeError:  # pragma: no cover - parameters are hashable
        return ("?", id(value))
    return (type(value).__name__, value)


def check_where_rules(
    model: StepModel, schema: Schema, *, budget: int = RULE_BUDGET
) -> tuple[list[WhereIssue], WhereStats]:
    """Evaluate the schema's WHERE, domain and global rules over `model`.

    Args:
        model: The model to check.
        schema: The schema whose rules are evaluated.
        budget: Interpreter steps allowed per entity/type rule evaluation
            (global rules get `GLOBAL_RULE_BUDGET`).

    Returns:
        `(issues, stats)`. Each issue is a `WhereIssue` tuple, which
        `step21.validate` wraps as an `Issue`.
    """
    checker = _Checker(model, schema, budget)
    for inst in model:
        checker.entity_rules(inst)
        checker.domain_rules(inst)
    checker.global_rules()
    return checker.finish()
