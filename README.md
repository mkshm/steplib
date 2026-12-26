# step21

A dependency-free Python reader for **ISO 10303-21:2016 (edition 3)** STEP
files — the `ISO-10303-21; … END-ISO-10303-21;` clear-text encoding used by
AP242, AP203, AP214 and the other STEP application protocols.

It implements the complete edition-3 grammar (Tables 1–6 of the standard),
including the features earlier editions and most ad-hoc parsers get wrong:

- **Complex / combined entity instances** — `#5=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))`
- **Typed parameters** for SELECT / defined types — `LENGTH_MEASURE(0.005)`
- **String control directives** — `\X\`, `\X2\…\X0\`, `\X4\…\X0\`, `\S\`, `\P…\`,
  the `\N\`/`\F\` print directives, and `''` / `\\` escaping — decoded to real
  Unicode (`\X2\00B0\X0\` → `°`)
- **Edition-3 sections** — the optional **ANCHOR** and **REFERENCE** sections,
  multiple and parameterised **DATA** sections, and **SIGNATURE** sections after
  the end marker
- **Value instances and constants** — `@7`, `#CONST`, `@VALCONST`
- `$` (omitted) and `*` (derived) parameters, binary values, enumerations

It is **schema-agnostic**: a Part 21 file stores positional parameters only, so
you do not need the AP242 EXPRESS schema to read one. Every instance is exposed
by id and by keyword, and `#` references resolve on demand.

Verified against the full
[NIST PMI AP242 test corpus](https://www.nist.gov/) (editions 1, 2 and 3).

## Reference documents

The standards this library implements are kept in `docs/`:

- **ISO 10303-21:2016** (third edition, the Part 21 clear-text encoding) is in
  [`docs/C063141e-html/`](docs/C063141e-html/): open `index.htm` (or
  `Cover.html`) in a browser. Clauses are `clause1.htm` … `clause14.htm` and
  annexes `annexA.htm` … `annexM.htm`; the grammar tables cited by this README
  and the tests (Tables 1–6, clause and example numbers) refer to this text.
- **ISO 10303-11:2004** (EXPRESS) is `docs/ISO+10303-11-2004.md` (with the
  PDF beside it).
- **ISO 10303-242:2025** (fourth edition, AP242 *Managed model-based 3D
  engineering*) is complete in [`docs/C084300e-html/`](docs/C084300e-html/):
  open `cover.htm` in a browser, or go straight to
  `data/application_protocols/managed_model_based_3d_engineering/home.htm`.
  It includes the modules (`data/modules/`), the integrated resources
  (`data/resources/`, `data/resource_docs/`) and the business object, domain
  and core models. Its MIM long form,
  `data/modules/ap242_managed_model_based_3d_engineering/mim_lf.exp`, is the
  same file as `docs/mim_lf.exp`.
- Schemas: `docs/mim_lf.exp` (the AP242 MIM long form), `docs/ISO 10303-21/`
  (a crawl of STEP Tools' merged-AP schema pages and the EXPRESS long form
  recovered from them, despite the folder's name) and `docs/smrl/` (ISO's
  STEP Module and Resource Library v12, unmodified).

## Install

Pure standard library, Python 3.12+, fully typed (`mypy --strict`). The package
lives in `src/step21/` and is distributed as `steplib`:

```
pip install .           # or: uv build -> sdist + wheel in dist/
```

Installing also provides a `step21` console command (same as `python -m step21`).

## Development

```
uv sync                       # venv + dev tools (pytest, hypothesis, mypy, ruff, bandit)
uv run pytest --cov           # tests; fails below 90% coverage
uv run mypy                   # strict type check of src/ and tests/
uv run ruff check src tests   # lint (incl. Google-style docstrings)
uv run ruff format src tests  # format
uv run bandit -c pyproject.toml -r src
```

## Quick start

```python
import step21

model = step21.load("part.stp")

model.schemas                      # ['AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF ...']
len(model)                         # number of entity instances

# look up by id
pt = model[16]                     # #16=CARTESIAN_POINT('',(209.55,133.78,50.8))
name, coords = pt[0], pt[1]        # '', [209.55, 133.78, 50.8]

# iterate by type (matches complex instances too)
for p in model.by_type("CARTESIAN_POINT"):
    x, y, z = p[-1]

# resolve references to the actual instances
vertex = model.one("VERTEX_POINT")
point  = vertex.deref(vertex[1])   # follow the #ref -> EntityInstance
items  = vertex.deref([...])       # lists resolve element-wise
```

### Complex instances

```python
inst = model[5]
inst.is_complex                    # True
inst.keywords                      # ['GEOMETRIC_REPRESENTATION_CONTEXT', ...]
inst.record_of("GLOBAL_UNIT_ASSIGNED_CONTEXT").parameters
```

`.keyword` / `.parameters` are shortcuts for *simple* instances and raise on a
complex one, which keeps mistakes loud; use `.records` / `.keywords` for those.

### Values

Parameters map to native Python where possible, with small marker types for the
rest:

| STEP            | Python                                   |
|-----------------|------------------------------------------|
| `12`, `2.5`     | `int`, `float`                           |
| `'text'`        | `str` (control directives decoded)       |
| `.MILLI.`       | `step21.Enumeration('MILLI')`            |
| `#12`           | `step21.EntityRef(12)`                   |
| `@7`            | `step21.ValueRef(7)`                     |
| `#CONST`        | `step21.ConstantRef('CONST')`            |
| `$` / `*`       | `step21.OMITTED` / `step21.DERIVED`      |
| `"0A2F"`        | `step21.Binary`                          |
| `LENGTH_MEASURE(5.0)` | `step21.TypedParameter`            |
| `(1,(2,3))`     | nested `list`                            |

### Edition-3 sections

```python
ex = step21.load("linked.stp", raw=True)   # the unmerged ExchangeStructure
ex.anchors       # [Anchor(name='part1', item=EntityRef(10), tags={'role': 'master'})]
ex.references    # [Reference(name='#20', resource='file://shared.stp#300')]
ex.signatures    # [Signature(content='...')]
```

### Repeated entity ids

ISO 10303-21 clause 11 requires every entity instance name to be unique, so
a file that defines `#5` twice is refused (`StepSyntaxError` within a DATA
section, `StepReferenceError` across sections). Some exporters write the
same record twice; such files can be read with `duplicates="merge"`, which
keeps the first definition when every repeat is *identical* to it (parsed
values compared with their types: `1.` and `1.0` are the same REAL, `1` and
`1.` are not), so no reference can be ambiguous. A repeat that differs
still raises: which definition a `#5` elsewhere means cannot be told.

```python
m = step21.load("part.stp", duplicates="merge")
m.duplicates     # [5, 5]: ids whose repeats were dropped, once per copy
step21.same_instance(a, b)   # the comparison used
```

## Writing (serializer)

```python
text = step21.dumps(model)               # -> conforming Part 21 string
step21.dump(model, "out.stp")            # or write to a path / file object
```

Parsing then re-serialising reproduces an **equivalent** exchange structure (a
semantic round trip, verified on the NIST corpus); exact whitespace, comments
and real-number spelling are not preserved. Reals are always written with a
`.`, strings are re-encoded through the control-directive codec, and `<uri>`
resources, `$`/`*`, complex instances and the edition-3 sections all round-trip.

## Validation

Two layers. The integrity layer needs no schema and catches the corruption that
breaks downstream tools:

```python
result = step21.validate(model)          # integrity only
result.is_valid                          # False if any error-level issue
for issue in result.errors:
    print(issue)                         # [error] #12: references #99, which is not defined (dangling-ref)
```

It checks that every `#n` and `@n` - in the data and in the ANCHOR section -
names an instance of a data section or a name the REFERENCE section defines
(`dangling-ref`), that binaries, enumerations and reals are well formed
(`bad-binary`, `bad-enum`, `bad-real`), and what ISO 10303-21 requires of
names and sections:

- no instance name of only zeros (`#0`, `@000`), and no integer naming both
  an entity and a value instance (6.4.4.3/6.4.4.4, `instance-name`);
- a REFERENCE name associated once, and defined in no data section (10.1,
  `reference`);
- anchor names unique (9.1, `anchor`);
- a typed parameter wraps exactly one parameter (Table 3, `typed-parameter`);
- with more than one DATA section each has a name `STRING` (unique) and a
  `LIST` of one schema name from `FILE_SCHEMA`; a single section without
  them needs a single schema (11.1, `data-section`).

The header section's contents (clause 8) are checked by the renderer's
Validity page (`step21_render.validity`), not here.

The optional schema layer checks instances against an EXPRESS schema — build one
in code, or read the official AP242 (or any) EXPRESS long-form schema:

```python
schema = step21.load_express("ap242.exp")   # or step21.Schema.from_express(text)
result = step21.validate(model, schema)
```

It verifies:

- entity names are known;
- each instance has the **right number of attributes** (flattened through the
  supertype chain for simple instances — with multiple-inheritance diamonds
  de-duplicated and `SELF\super.attr` redeclarations handled — and per partial
  record for complex ones); a redeclaration's narrower type, bounds, `UNIQUE`
  and dropped `OPTIONAL` apply to both forms (9.2.3.4);
- `$` appears only for `OPTIONAL` attributes, and `*` exactly where an
  inherited attribute is **redeclared as `DERIVE`** (e.g. `NAMED_UNIT(*)` in an
  `SI_UNIT` complex instance) — code `derived`;
- **declared types** (code `type`) — a reference must point at an instance of
  the declared entity or a subtype, or of a `SELECT` member (nested selects and
  2004 `BASED_ON` extensions resolved); a non-reference `SELECT` value must be
  typed (`LENGTH_MEASURE(5.)`) with an admitted type; enumeration items must
  exist; INTEGER, REAL, STRING, BINARY, BOOLEAN and LOGICAL values must match,
  including `STRING(n)`/`BINARY(n) FIXED` widths; aggregate elements conform;
- **aggregate cardinality** — `LIST`/`SET`/`ARRAY`/`BAG [lo:hi]` bounds, nested
  aggregates included (e.g. a `LIST [2:?]` leader line with one point, or an
  over-long `ARRAY`);
- **uniqueness** — `SET` elements and `UNIQUE` aggregates have no duplicates;
- **`INVERSE` cardinality** (code `inverse`) — e.g. a `composite_shape_aspect`
  needs `SET [2:?]` of relationships referencing it;
- **`UNIQUE` clauses** (code `unique`) — joint attribute values are unique
  across the entity's population (subtypes included; rules naming a derived
  attribute, and rows with `$`, are not compared);
- **instance structure** (ISO 10303-11 Annex B) — every supertype expression
  (`SUPERTYPE OF` and 2004 `SUBTYPE_CONSTRAINT`s, any nesting of `ONEOF`,
  `AND`, `ANDOR`) is evaluated against the subtypes an instance has: no two
  `ONEOF` alternatives together (`oneof`), no `AND` operand missing
  (`supertype`: `SUPERTYPE OF (ONEOF(a, b) AND c)` rejects an instance that
  is only `a`); no `ABSTRACT` entity without one of its subtypes (`abstract`),
  2004 `TOTAL_OVER` constraints (`total-over`), every supertype present as a
  partial record of a complex instance (`complex`), and complex records in
  alphabetical order (`complex-order`, a warning). The legal combinations are
  decided directly (`step21.annex_b`), never enumerated — AP242's `ANDOR`
  hierarchies have astronomically many. As in Annex B, `ONEOF` and `AND` are
  constraints wherever they occur: in `(a AND b) ANDOR c` every `a` is a `b`,
  and an `AND` partner that a `ONEOF` excludes makes both impossible.
- **`REFERENCE FROM` and implicitly interfaced entities** (codes
  `reference-only`, `interfaced-only`; ISO 10303-11 11.2, 11.4 and Annex C) —
  when the schema is a short form whose governing (root) schema has one root,
  an instance with no entity that schema declares or `USE`s
  (`Schema.independent`) must be the value of another instance's attribute:
  `reference-only` when its entities are all `REFERENCE`d
  (`Schema.reference_only`), `interfaced-only` when some are only implicitly
  interfaced (a supertype of an interfaced entity, say). An instance with an
  entity that is not interfaced at all, not even implicitly - outside the
  root's entity pool, such as a subtype of a `USE`d entity (11.4.3 NOTE) -
  is `not-interfaced`, wherever it is used. As Annex C prunes a
  `TOTAL_OVER` to the root's entity pool (`Schema.in_pool`), subtypes the
  root cannot have are not required, and a `TOTAL_OVER` of none of them is
  no constraint.

Only definite violations are reported: an instance whose type (or a referenced
instance's type) the schema does not know is not judged. Validate a file
against **its own** AP schema: e.g. Part 41 edition 1 derives
`conversion_based_unit.dimensions` (so older AP203 files write `*`), while the
later schemas in the merged AP242 long form make it a WHERE rule.

On the NIST corpus against the merged AP242 schema this finds genuine problems,
such as `INTEGER_REPRESENTATION_ITEM`s holding reals, duplicate
`draughting_model_item_association`s (`item_identified_representation_usage`
UNIQUE rules), a `CHARACTERIZED_OBJECT('','')` record where `*` is required,
and placeholders with too many associations.

### WHERE, domain and global rules (opt-in)

`validate(model, schema, check_where=True)` additionally runs the schema's rules
through an **EXPRESS interpreter** (`step21.Interpreter`):

- every entity **WHERE rule** on every instance (code `where`);
- every type **domain rule** on every attribute value of that type — inside
  aggregates, `SELECT` typed values and alias chains (e.g.
  `POSITIVE_LENGTH_MEASURE(-1.)`; code `where`, owner = the type);
- every **global `RULE`** once per model, over the populations it names
  (code `rule`, no instance id) - for a short form, only the rules whose
  entities are all interfaced into the governing schema (11.4.3).

The interpreter implements the expression and statement language of ISO
10303-11 — three-valued logic with indeterminate `?`, arithmetic, strings,
binaries, `LIKE`, intervals, `QUERY`, aggregate operators and subset tests,
entity constructors and `||`, group qualifiers, `DERIVE` and `INVERSE`
attribute evaluation, schema functions and procedures (with `VAR`
parameters) and all built-ins (`USEDIN`, `ROLESOF`, `TYPEOF`, `VALUE_UNIQUE`,
`FORMAT`, ...). Names produced by `TYPEOF`/`ROLESOF` compare without
their schema prefix, so `'AP242_..._LF.X'` constants work with a merged
schema.

Clauses 15-16 in detail: a `?` argument gives `?`, except where a function
says otherwise (`TYPEOF(?)`, `ROLESOF(?)` are empty sets, `USEDIN` with a `?`
an empty bag, `VALUE_IN`/`VALUE_UNIQUE` UNKNOWN, `EXISTS`, `NVL`), and
`INSERT`/`REMOVE` are not performed. A broken "Conditions" (`ACOS(2.0)`,
`LOG(0)`, `ATAN(0, 0)`, a position outside the list, an indeterminate `NVL`
substitute) is an `EvalError`. `TYPEOF` names the defined type a value
belongs to by declaration (a variable, a function result, an attribute -
not a formal parameter, NOTE 2) and both names of an `AS` alias. `LOBOUND`
of a BAG, LIST or SET declared without bounds is 0. `SIN`/`COS`/`TAN` give
exact zeros at multiples of pi (clause 15 assumes exact results) and `TAN`
is `?` at odd multiples of pi/2. `VALUE` reads 7.5's literals only (`'1e3'`
is `?`; a sign or blanks around a literal are not judged). `FORMAT` follows
15.9's text: symbolic `[+|-][0]width[.decimals](I|F|E)`, pictures (`#`,
separators, signs and parentheses in place) and the standard
representations; where Table 20 contradicts the text (the sign's space at
a full width), on rounding ties and on pictures 15.9.2 leaves open it
raises `EvalError`.

Clause 12 semantics in detail: `LIKE` follows Table 11 (`!` negates the next
character, `\` escapes one, `&` is the rest of the string, `$` a word with
its following space); `DIV`/`MOD` truncate `REAL` operands and leave the
remainder the divisor's sign, and a negative divisor with a remainder is an
`EvalError` (12.1's identity for it looks wrong: `-7 DIV -2 = 4`); `REAL(p)`
values are rounded by 12.1's algorithm; bags compare and nest (`<=`, `>=`)
by occurrences; entity values compare deeply with the cycle-safe algorithm of
12.2.1.7 (`a\e = b\e` compares `e`'s own attributes); an attribute the
instance lacks is `?` (12.7.3); `QUERY` over an `ARRAY` keeps positions;
`[x:?]` and `[?:n]` drop the element; `||` copies its operands and refuses a
partial entity twice (12.10); in an algorithm, `SELF` among a constructor's
arguments is the instance being constructed.

Clause 13 (statements): an entity is assigned by reference, other values are
copied (13.3.1); qualified targets follow 13.3.2 - an element of an `ARRAY`
or `LIST` (not a `BAG`/`SET`), an element or range of a `STRING`/`BINARY`
(whose length may change), an attribute of a constructed entity, a group's
partial value - and a target that is indeterminate or out of range is an
`EvalError`; so is assigning (or passing, or returning) a value that breaks a
domain rule of the variable's type (13.3.2 b) or a partial complex value
that is no valid instance (Annex B). Model instances are never changed (a
statement assigning to one stops the evaluation: clause 13). `CASE` takes
the first label value-equal to the selector (`?` equals nothing, a `?`
selector goes to `OTHERWISE`); `IF`, `WHILE` treat `UNKNOWN`/`?` as not
TRUE; the loop variable is a NUMBER (REAL bounds work), bounds are evaluated
once, and `BY 0` or a `?` bound means the loop is not executed (13.9.1).

It **reports a violation only on a definite `FALSE`**: `UNKNOWN` and
indeterminate results are not violations, and an evaluation it cannot finish
(an entity the schema does not know, an attribute name that stays ambiguous
even by static type, the step budget) is counted in `result.where_stats`
(`errors`, with reasons in `failures`), never reported. On the NIST AP242
corpus every applicable rule is evaluated (from 22% before the interpreter),
against both the merged schema and `docs/mim_lf.exp`; only 6 checks in two
files hit the step budget. On the 697,734 entity-rule evaluations the old
pattern evaluator could also do, both agree everywhere. It takes seconds per file (CTC-02,
22k instances: ~40 s, mostly one rule that walks every item's usage graph).

Findings include tessellated items used outside tessellated representations,
representation items no representation uses, and `product_definitional`
flags contradicting dimensions. **Use the file's own AP schema for rules:**
the merged long form mixes rules of several APs (e.g. AP203's
`part_requires_project_order`) and versions (a `dependently_instantiated`
function that always returns FALSE), which fail on any AP242 file; against
the AP242 MIM long form (`docs/mim_lf.exp`) only 0–4 global rules fail per
file, each a real problem (e.g. CTC-04 names its schema
`'ap242_managed_model_based_3d_engineering'` without `_mim_lf`).

```python
interp = step21.Interpreter(model, schema)
interp.evaluate("SIZEOF(USEDIN(SELF, 'S.REPRESENTATION.ITEMS'))", self_id=42)
```

### Reading EXPRESS (ISO 10303-11:2004)

`load_express` / `Schema.from_express` use a full EXPRESS parser
(`step21.express`): the whole Annex A grammar, including `USE`/`REFERENCE FROM`
interfaces with renames, constants, entity `SUPERTYPE OF` expressions
(`ONEOF`/`AND`/`ANDOR`), `DERIVE`/`INVERSE`/`UNIQUE`/`WHERE` clauses,
redeclarations and `RENAMED`, 2004 `EXTENSIBLE`/`GENERIC_ENTITY` selects,
`BASED_ON ... WITH` and extensible enumerations, `SUBTYPE_CONSTRAINT`s,
functions, procedures, global rules, and every statement and expression form.
A syntax error is reported, not fatal: a broken attribute, `DERIVE`/`INVERSE`/
`UNIQUE` entry, WHERE rule, constant or local variable is skipped alone (up to
its `;`), anything else skips its declaration. The parser is lenient where
older schemas and tools are (a string literal running past the end of its
line is still a syntax error, 7.5.4: the newline ends it): a construct that Annex A does not allow but that
reads unambiguously is accepted with a `grammar` warning citing the rule, e.g.
a real literal without a `.` (`1e5`, rule 142), a character outside `\a` in a
simple string (144) or outside the EXPRESS character set in a remark
(145/149), a malformed encoded string (140), `f()` for a function
(167; `check_references` decides this one, since an entity constructor may be
empty), qualifiers after a literal or a parenthesised expression (269), a
unary operator applied to another one or to an aggregate, interval or query
(306), a generalized type or an unbounded `ARRAY` where an instantiable type
is needed (175/194/240/332), a width on `INTEGER`/`NUMBER`/`BOOLEAN`/`LOGICAL`,
empty clauses and bodies (`WHERE`, `LOCAL`, `BEGIN ... END`, a function
without statements, ...), a `RULE` without `WHERE` (291), `OTHERWISE` not
last (191), `VAR` on a function parameter (221), `RENAMED` in `UNIQUE` (334),
and schema items out of order (295). None of ISO's SMRL schemas or the AP242
long forms triggers one. `ENTITY e ABSTRACT;` (an abstract entity data type,
9.2.4) and `ABSTRACT SUPERTYPE` (9.2.5.1) are told apart
(`EntityDecl.abstract_entity`) and written back as they were. Remarks are kept
(`ExpressFile.remarks`), and a tagged remark (`(*"entity.attr" ... *)`, Part 11
7.1.6.3) resolves to the item it is about in its scope
(`tree.remark_target(r)`, `tree.remarks_on("schema", "entity", "attr")`).

```python
schema = step21.load_express("ap242.exp")
schema.entities["SI_UNIT"].derived      # [DerivedAttribute('dimensions', ..., redeclares=('NAMED_UNIT', 'dimensions'))]
schema.functions["DIMENSIONS_FOR_SI_UNIT"]   # syntax trees for functions, rules, constants
schema.check()                          # syntax, references, legality, types
tree = step21.parse_express(text)       # the syntax tree itself
step21.check_references(tree)           # Part 11 reference checking
step21.check_legality(tree)             # rules needing no types  ("illegal")
step21.check_types(tree)                # Part 11 type checking   ("type")
step21.check_values(tree)               # Part 11 value checking  ("value")
```

`Schema.check()` runs four levels of checking (`step21 schema FILE.exp` prints
them):

- **Reference checking** (`unresolved`): supertypes, attribute and parameter
  types, SELECT items, redeclarations, `INVERSE` targets, `UNIQUE` attributes,
  rule entities, interfaced items (clause 11: `USE` interfaces only entity and
  defined data types, `REFERENCE` no rules or subtype constraints, and
  `REFERENCE` does not chain - a schema passes on what it declares or `USE`s,
  not what it only `REFERENCE`s; implicitly interfaced items are never
  nameable), and every name, function and procedure used
  in expressions and statements must resolve, each in its own scope (clause
  10: a local, parameter, QUERY/REPEAT/ALIAS variable or nested declaration is
  visible only inside its algorithm, statement or expression). One name per
  scope (`duplicate`, 10.1 b): schema declarations of any two kinds, two
  schemas of one file, an interfaced name also declared in the schema
  (10.3.13), and one name interfaced for two different declarations (two
  routes to the same declaration, or `USE` plus `REFERENCE` of it, count
  once; only named items are judged, not whole-schema interfaces).
- **Legality** (`illegal`, `step21.express_check`): `ESCAPE`/`SKIP` outside
  `REPEAT`; `RETURN` with/without a value in the wrong place, or in a `RULE`
  (13.10); `SELF` outside an entity, a type or an entity constructor's
  arguments (14.5: in a function, a `RULE`, a schema constant); `VAR` parameters of functions; assigning to anything but a
  parameter or variable (constants, loop variables, `SELF`, functions,
  procedures, types, entities, enumeration items: 13.3.1; a RULE's
  populations are variables, 9.6) or to an element of a `BAG`/`SET`
  (13.3.2); `ALIAS` of anything but a parameter or variable (13.2); a value
  built from constructors and `||` that is no valid complex instance (Annex
  B: an `ABSTRACT` entity alone, a missing supertype partial, a broken
  `ONEOF`) assigned, passed or returned (13.3.2); a non-variable (or the
  loop variable, 13.9.1 f) passed for a `VAR` parameter; argument counts (schema and built-in functions
  and procedures); names declared twice in one scope (parameters, type
  labels, constants, locals and nested declarations of an algorithm; a rule's
  `FOR` entities, rule labels and locals, 10.3.11;
  attributes — including a subtype re-declaring an inherited name without
  `SELF\`, enumeration and SELECT items, rule labels); a call of a function
  or procedure that a nearer variable, parameter or attribute hides (10.2 d:
  an entity or type name is not hidden, so `pt := pt(1.0)` is fine);
  redeclarations that
  widen the type (`INTEGER` → `REAL`, subtype → supertype, `BOOLEAN` →
  `LOGICAL`, `SET` → `BAG`, wider bounds or widths, dropping `UNIQUE` or
  `FIXED`: the 9.2.7 table), make a mandatory attribute `OPTIONAL`, turn a
  derived attribute explicit, name an entity that neither declares nor
  redeclares the attribute, or are `RENAMED` to a supertype's attribute name;
  rule labels that are also attribute names; `INVERSE ... FOR` attributes
  that are not explicit, can never refer to the entity, are derived by the
  named subtype or are ambiguous; ambiguous inherited names left unqualified
  (9.2.3.3 b); WHERE rules naming neither `SELF` nor an attribute, domain
  rules without `SELF`; entity constructor argument counts (9.2.6 a);
  functions that can end without `RETURN` (9.5.1 a); generalized results and
  locals without a parameter's type label, generalized locals in a RULE
  (9.5.3); populations outside a RULE's `FOR` list (9.6); cyclic constants and
  locals (9.4, 9.5.4); `SUPERTYPE OF`/`TOTAL_OVER` naming indirect subtypes
  (9.2.3.2, 9.7.2 a) and `SUPERTYPE OF`/`TOTAL_OVER`/`SUBTYPE_CONSTRAINT`s
  naming non-subtypes; cyclic `SUBTYPE OF`, type and
  `BASED_ON` definitions; `BASED_ON` a non-`EXTENSIBLE` type or one of the
  other kind; a non-`EXTENSIBLE` SELECT/enumeration with no items, or
  extending without adding any (8.4.1 f/g, 8.4.2 e/f); a WHERE rule on an
  enumeration (8.4.1 j); non-entity items in a `GENERIC_ENTITY` SELECT, and an
  `EXTENSIBLE` extension of one that does not say `GENERIC_ENTITY` (8.4.2); an
  entity as the underlying type of a defined type (8.6.3); a constant of an
  `ABSTRACT` entity type (8.6.1 a); generalized
  attribute types (`GENERIC`, `GENERIC_ENTITY`, `AGGREGATE`) left
  unredeclared outside an `ABSTRACT` entity (8.6.1, 9.2.4: `ABSTRACT
  SUPERTYPE` is not one). Entities that
  can **never be instantiated** (Annex B) are warnings (`uninstantiable`): a
  subtype of two alternatives of a `ONEOF`, an entity whose `AND` partner a
  `ONEOF` excludes, or an `ABSTRACT` entity all of whose subtypes are
  impossible.
- **Type checking** (`type`, `step21.express_types`): every expression is
  typed — attributes (redeclared types, `RENAMED`, inherited and subtype
  attributes), functions with generic results bound from their arguments
  (`GENERIC:g`), built-ins (`USEDIN(x, 'S.E.A')` is a `BAG OF e`), `QUERY`
  variables, entity populations — and checked: operator operands, LOGICAL
  conditions (`IF`, `WHILE`, `UNTIL`, `QUERY`, `WHERE`), `x.attr` where no type
  `x` can have declares `attr`, group qualifiers `x\e` where no instance of
  `x`'s type can be an `e`, indexing, arguments vs parameters (arguments
  sharing a type label must agree, 9.5.3.4 b; entity constructor arguments
  against their attributes, 9.2.6 c), assignments (aggregate kinds too:
  `ARRAY`, `LIST` and `BAG`/`SET` are not interchangeable, 13.3.2/9.2.7),
  `CASE` labels against the selector (13.4), `INSERT`/`REMOVE` on a `LIST`
  of the right elements (16.1, 16.2), `UNKNOWN` (or a constant that is
  `UNKNOWN`) where a `BOOLEAN` is declared (14.7), a fraction such as `PI`
  where an `INTEGER` is (8.1.3), built-in arguments against their
  prototypes (`USEDIN` of a non-entity) and shared type labels (`NVL(n,
  'x')`, `VALUE_IN(l, 'x')`, 9.5.3.4 b, 15.28 b),
  `RETURN` values, initialisers and `DERIVE` expressions. Enumeration items
  (8.4.1 h): `t.item` must name an item of enumeration `t`'s family, and an
  unqualified item that unrelated enumerations both declare must be
  qualified (items of one `BASED_ON` family are one value, 8.4.1 i).
  Expressions (clause 12): comparison operands must be compatible (12.11:
  `ARRAY`/`LIST`/`BAG`-or-`SET` kinds, element types, Annex B-related
  entities, one enumeration family) and `<`/`>` do not order an extensible
  enumeration (12.2.1.5); an interval is two ordered relations (12.2.4); the
  element of `IN` fits the aggregate; `* <= >=` take `BAG`/`SET` and `+ -`
  follow Tables 17-18 (element or aggregate on the right); an aggregate takes
  one index, not a range (12.6.1); after `x\e` the attribute must be `e`'s
  (12.7.3); a bare group reference only beside `=`, `||` (12.7.4; `TYPEOF`
  tolerated, ISO's modules use it); a partial entity twice under one `||` is
  `illegal` (12.10).
- **Value checking** (`value`): everything computable without data is
  evaluated — constants, literals, operators, aggregate initialisers, indexing,
  `SIZEOF`/`LENGTH`/... of constant values. Checked: aggregate bounds (lower
  above upper, a negative lower bound, a bound that is not an integer, `?`
  as a lower bound or as either `ARRAY` bound), `STRING`/`BINARY` widths and
  `REAL` precisions (positive integers, not `?`), division by a constant zero, constant indexes outside known
  bounds (`a[4]` on an `ARRAY [1:3]`), a constant `BINARY`/`STRING`
  index that is not a positive integer (12.3.1 a/c, 12.5.1 a/c) or aggregate
  index that is not an integer (12.6.1 b), negative repetition counts, `REPEAT ...
  BY 0`, constants that do not fit their type (bounds, widths, and the type's
  domain rules: `CONSTANT c : positive_length_measure := 0;`), constant
  arguments breaking a built-in's Conditions (`SQRT(-1)`, `LOG(0)`,
  `ACOS(2.0)`, `ATAN(0, 0)`, `NVL(x, ?)`, `REMOVE(l, 0)`, `INSERT(l, e, -1)`,
  clauses 15-16), and WHERE rules that are always FALSE.

These levels report **only definite errors**: generic values, open SELECTs
and anything unresolved are not judged. Whether one instance can be of two
entity types follows Annex B: types sharing a subtype can; types sharing a
supertype can unless a `ONEOF` (in `SUPERTYPE OF` or a `SUBTYPE_CONSTRAINT`)
separates them; types with no common supertype only if some entity inherits
from both trees.

The official AP242 MIM long form (`docs/mim_lf.exp`: 2407 entities, 334
functions, 58 rules) and the merged long form (`docs/ISO 10303-21/`: 2580
entities, 402 functions, 371 rules) both parse and resolve with zero issues.
The value check finds nothing in either (the 12 constants that can be folded
all fit their types). The other levels find genuine errors, each verified by
hand: `line_and_point_on_plane` can never be instantiated (it is a `curve` and
a `point`, which a ONEOF of `geometric_representation_item` excludes); nor can
the three subtypes of `zone_structural_makeup`, whose
`ONEOF((thickness_laminate_table AND smeared_material_definition), ...,
thickness_laminate_table, ...)` makes each table identical to
`smeared_material_definition` (`AND`) and disjoint from it (`ONEOF`); in
both, 14
`manifold_surface_shape_representation`/`non_manifold_...` WHERE rules write
`fb\path` for a `face_bound` (meaning `fb.bound\path`; a ONEOF makes a
face_bound that is a path impossible), and `valid_csg_2d_primitives` passes
its `boolean_operand_2d` operands where a `csg_solid_2d` is declared; the
merged schema adds the version mixes of its AP214 parts (284 uses of attributes
the merged entities no longer have, e.g. `multi_language_attribute_assignment
.language`, a `SUPERTYPE OF` naming a non-subtype, and an uninstantiable
`make_from_usage_option_with_reference_designator`).

**Modular schemas at scale.** ISO's STEP Module and Resource Library (SMRL
v12, `docs/smrl/`: 1450 files, 5145 schemas) parses completely, and every
long form and *concatenated* short-form set (up to 419 schemas linked by
`USE`/`REFERENCE FROM`) checks in under 2 s. Names interfaced into a schema
can be interfaced on, and implicitly interfaced declarations (the supertypes
and attribute types of an interfaced entity) count for structure — inherited
attributes, subtype relationships — but not as names. The AP242 short forms
give the long form's findings; across the library the remaining findings are
genuine schema bugs (e.g. AP210's `bag_to_set(USEDIN(...))` DERIVEs of the
wrong entity type, an ARM `odd_function` passing itself as a numeric
expression) or artifacts of long-form generation, each class verified by hand.

### Writing EXPRESS, and short forms to long forms

`step21.write_express(tree)` prints a parsed file (or one schema) back as
EXPRESS: canonical layout, parentheses exactly where precedence needs them,
declarations in source order. `parse_express(write_express(t))` gives back
`t`'s tree (remarks aside) — checked on every SMRL file and on random
expression trees (Hypothesis). `step21.express_writer` also prints single
expressions, types, statements and supertype expressions.

`step21.long_form(tree)` turns a short-form schema set (an SMRL
`*_concatenated.exp`, or any file with one root schema) into one schema:

- what the root reaches (Part 11 11.4): its declarations, everything
  interfaced into it, and their dependencies (supertypes, attribute and
  parameter types, select items, called functions, constants); rules whose
  entities are all included; subtypes that are not reached leave the
  supertype expressions, reduced as Annex C says (`A AND <missing>` becomes
  `ONEOF(A, A)`: `A` cannot be instantiated without it) (`everything=True`
  keeps all declarations);
- items interfaced `AS` an alias keep their own name and references are
  renamed back; `'schema.item'` strings name the long form;
- extensible selects and their `BASED_ON` extensions are closed over the
  whole family; an enumeration family becomes one enumeration (its base,
  listing every item) and the other members alias it with `SELF <> base.item`
  rules for the items outside their own domain, as ISO's long forms do (the
  same item in two unrelated enumerations would be two values, 8.4.1 h); `SUBTYPE_CONSTRAINT`s fold into `ABSTRACT` and
  `SUPERTYPE OF` (`ANDOR`), except `TOTAL_OVER`, which has no 1994 form.

```python
lf = step21.long_form(step21.parse_express(text))   # a SchemaDecl
open("mim_lf.exp", "w").write(step21.write_express(lf))
```

For the 11 SMRL application protocols with a published long form, ours checks
with exactly ISO's findings (AP203 aside, whose published long form predates a
function its v12 modules have), and the NIST corpus validates against our AP242
MIM long form with the same issues as against ISO's.

The same static types make rule evaluation complete: when a complex instance
has several attributes of one name (`r.name` on a `representation` that is
also a `characterized_object`), the interpreter picks the one the static type
of `r` declares instead of giving up. On the NIST corpus every rule is now
evaluated against `mim_lf.exp`.

### Modular schemas and the 2004 additions

The merged long form uses none of the 2004 constructs, but the modular
(short-form) AP schemas do, and a file with several schemas can be loaded
directly: by default the schemas no other schema interfaces are the roots, and
their `USE`/`REFERENCE FROM` sources come along (`from_express(text,
schema="ext_arm")` picks one root). The 2004 additions take effect in validation
and in the interpreter:

- **`EXTENSIBLE` selects and enumerations, `BASED_ON ... WITH`** — an attribute
  typed by an extensible type admits the items of all its extensions (in any
  loaded schema), and an extension admits its base's items;
  `Schema.related_types(name)` lists a type with its bases and extensions, and
  `TYPEOF` includes every extended select an instance belongs to.
- **Open types are not judged.** When a module is loaded without the modules
  that extend it, an extensible type's domain is incomplete — typically an
  `EXTENSIBLE GENERIC_ENTITY SELECT;` with no items of its own. `Schema.is_open`
  reports this (empty domain, or extended by a schema of the file that was not
  loaded: `Schema.unloaded_extensions`), and such values are not checked rather
  than reported.
- **`RENAMED`** — `SELF\measure_item.amount RENAMED span : REAL;` makes `span`
  usable in WHERE rules, `x.span`, `UNIQUE` clauses and `INVERSE ... FOR span`
  (`EntityDef.renames`, `Schema.original_attribute`); the Part 21 position is
  the original attribute's.
- **Qualified enumeration references** `type.item` (needed once two
  enumerations share an item name) resolve through `BASED_ON` chains, and an
  item that is not in the type is an error, not a guess. Items of an
  extensible enumeration have no order, so `<`/`>` on them is not evaluated.
- **`SUBTYPE_CONSTRAINT`s** add `ABSTRACT SUPERTYPE`, `TOTAL_OVER` and
  `ONEOF`/`ANDOR` constraints to an entity's own (codes `abstract`,
  `total-over`, `oneof`); `GENERIC_ENTITY`/`GENERIC` formal parameters and
  schema version identifiers (`SCHEMA s '{ iso standard 10303 ... }';`) are read.

## Command line

```
step21 info  part.stp              # schema, counts, sections
step21 types part.stp              # instance count per keyword
step21 show  part.stp 42 -r        # one instance, with its references
step21 grep  part.stp CARTESIAN_POINT
step21 validate part.stp           # integrity check
step21 validate part.stp -s ap242.exp -w   # + schema, show warnings
step21 fmt   part.stp -o out.stp   # re-serialise (round-trip writer)
step21 schema ap242.exp            # parse an EXPRESS schema, check references
step21 express short.exp           # print EXPRESS canonically
step21 express mim_concatenated.exp --long-form -o mim_lf.exp
```

Exit status: 0 on success, 1 when `validate` or `schema` finds errors, 2 when
the file cannot be read or parsed (or `express --long-form` finds no single
root schema; `-r NAME` chooses one).

## API summary

- `step21.load(path_or_file, *, encoding='utf-8', print_directives=True, raw=False, duplicates='error')`
- `step21.loads(text, *, print_directives=True, raw=False, duplicates='error')` —
  overloaded, so type checkers see a `StepModel` by default and an
  `ExchangeStructure` for `raw=True`; `duplicates='merge'` (type
  `step21.Duplicates`) drops repeated definitions identical to the first
  (see *Repeated entity ids*), recorded in `.duplicates`
- `step21.same_instance(a, b)` — two instances' records are the same values
- `StepModel`: `get(id)` / `model[id]`, `by_type(keyword)`, `one(keyword)`,
  `resolve(value)`, `refs_from(inst)`, `schemas`, `header`, `duplicates`
- `EntityInstance`: `id`, `records`, `is_complex`, `keyword(s)`, `parameters`,
  `record_of(kw)`, `has_type(kw)`, `deref(value)`, indexing/`len`
- `ExchangeStructure`: `header`, `anchors`, `references`, `data_sections`,
  `signatures`, `duplicates`
- `step21.dumps(obj)` / `step21.dump(obj, dest)` — serialise a model/structure
- `step21.validate(model, schema=None, *, integrity=True)` -> `ValidationResult`
  (`.is_valid`, `.errors`, `.warnings`; each `Issue` has `severity`, `code`,
  `message`, `instance_id`)
- `step21.Schema` / `step21.load_express(path)` — the EXPRESS schema:
  `entities` (`EntityDef` with `attributes`, `derived`, `inverses`, `uniques`,
  `supertype_expr`, `where_rules`, `renames`), `types` (`TypeDef`), `constants`,
  `functions`, `procedures`, `rules`, `subtype_constraints`, `issues`,
  `unloaded_extensions`, `reference_only`, `independent`, `in_pool(name)`, `check()`, `select_domain(name)`,
  `enum_items(name)`,
  `related_types(name)`, `is_open(name)`, `original_attribute(entity, name)`
- `step21.validate(..., check_where=True)` -> rule issues (`where`, `rule`) and
  `result.where_stats` (`WhereStats`: `rules_total`, `rules_supported`,
  `evaluations`, `violations`, `unknown`, `errors`, `failures`)
- `step21.Interpreter(model, schema).evaluate(text, *, self_id=None,
  owner=None, variables=None)` -> runtime value; `EvalError` when it cannot
- `step21.parse_expression(text)` -> expression tree or None
- `step21.parse_express(text, *, strict=False)` -> `ExpressFile` (syntax tree in
  `step21.express`), `step21.check_references(tree)` /
  `check_legality(tree)` / `check_types(tree)` / `check_values(tree)` /
  `check_semantics(tree)` (the last three levels in one pass) ->
  `[ExpressIssue]`; `ExpressSyntaxError` with `strict=True`;
  `step21.express_types` (`Declarations`, `Inference`, `Folder`) for static
  types and constant values of expressions; `step21.annex_b` (`legal`,
  `extendable`, `conflict`) for supertype expressions, and its Annex B
  algebra: `EvaluatedSet` (`+`, `&`, `/` filter, `-`), `evaluate(expr)` (the
  B.2 reductions) and `complex_entity_types(schema)` (the B.3 algorithm, for
  small schemas); Annex C: `prune(expr, keep)` (the hole reductions) and
  `interfaced_entity_types(tree, schema=None)` (the evaluated set of an
  interfacing schema)
- `ExpressFile.remarks` (`Remark`: `text`, `tag`, `pos`, `embedded`),
  `remark_target(remark)`, `remarks_on(*path)`
- `step21.write_express(tree_or_schema)` -> EXPRESS text;
  `step21.long_form(tree, schema=None, *, name=None, everything=False)` ->
  one `SchemaDecl`
- `step21.decode_string` / `step21.encode_string` for raw literal bodies
- `step21.Parameter` / `step21.AnchorItem` — the precise value types stored in
  the model. Item accessors (`inst[i]`, `inst.get`, `deref`, `resolve`) return
  `Any`, like `json.loads`: you know a value's shape from the application
  protocol, so `x, y, z = pt[1]` type-checks without `isinstance` narrowing.

## Notes & limits

- Reading follows ISO 10303-21's text where a writer may break it, and is
  lenient where it can be without guessing: control characters (line
  feeds, tabs, form feeds, ...) are ignored wherever they appear, within a
  token or a string too (5.2, 5.6 NOTE), and a byte order mark before the
  file is skipped. Small letters in keywords, enumerations, hexadecimal
  digits and exponents are read although Table 2 has capitals only; a
  reverse solidus that starts no directive, and a malformed `\X2\` run,
  are kept as written. `\N\` and `\F\` in a string are decoded to a
  newline and a form feed by default; clause 13 says they add nothing to a
  string's contents, which `print_directives=False` gives.
- 2.12.1: scanning strings is linear: a string such as `'` followed by
  `\S\` repeated 44 times and no closing quote took over a minute
  (backtracking was exponential; a few hundred bytes could hang any reader
  of untrusted files), and a comment can no longer stretch past a bad
  character to a later `*/`. Four of the string token's alternatives
  (`\X4\`, `\X\HH`, `\N\`/`\F\`, `\\`) were hidden by a comment in the
  pattern; with them, `\\` before `S\` is an escaped backslash, as clause
  6.4.3 reads it, so `'\\S\'` ends at its quote instead of running on.
  Loading is about 13% faster (one match per token). The interpreter's
  `+`, `-`, `*`, `IN` and SET coercion match entity instances by identity
  instead of comparing every pair: the same results, linear instead of
  quadratic on sets of instances (4,000 instances: a union 0.67 s -> under
  0.01 s), though the NIST files' rules gain only a few per cent.
- 2.12.2: hostile input fails cleanly. Lists and typed parameters nested
  more than 100 deep (`step21.parser.MAX_NESTING`), and integers or
  instance names longer than Python converts (4300 digits), are a
  `StepSyntaxError` instead of a `RecursionError` or `ValueError` (Python's
  recursion limit was reached at 330 levels; real files nest a few).
  Signatures after the end are found in linear time: text repeating
  `SIGNATURE` with no `ENDSEC` was quadratic (400 KB took 70 s).
- 2.12.0: ISO 10303-21 conformance. Control characters are ignored within
  tokens and strings (a string broken over two lines no longer holds the
  line break, and a number broken over two lines is one number); form feeds,
  vertical tabs and other control characters no longer stop the parser; a
  user-defined keyword may follow the first record of a complex instance.
  Integrity validation: names the REFERENCE section defines are defined
  (they were reported `dangling-ref`), `@n` references and anchored names
  are checked, and new codes `instance-name`, `reference`, `anchor`,
  `typed-parameter` and `data-section` (none in the NIST corpus or the
  real-world files). Interpreter and constant folding: `INTEGER ** INTEGER`
  with a negative exponent (`2 ** -1`) has no INTEGER value and a negative
  base to a fractional power no real one, so both raise `EvalError` (or are
  not folded) instead of giving a REAL or a complex number (12.1).

- This reads, writes and validates the exchange structure; it does not build
  CAD geometry. It gives you the faithful, fully-decoded data graph to build
  that on — the separate [`renderer/`](renderer/README.md) package
  (`step21-render`) does exactly that: it tessellates the B-rep and draws it
  with OpenGL.
- Rule checking (`check_where=True`) evaluates expressions; the structural
  layer does not need to.
- `FORMAT` (ISO 10303-11 15.9) raises `EvalError` (the rule is "not
  evaluated") on rounding ties, where Table 20 contradicts 15.9.1's text,
  and on pictures 15.9.2 leaves open (see the interpreter section).
- 2.10.0: Clause 8 (data types) enforced on every layer. Schema checks: the
  rules listed under "Legality", "Type checking" and "Value checking" marked
  8.x (one new genuine finding in ISO's SMRL: AP203's
  `certification_item_203e2`, an extension adding nothing, 8.4.2 f; Annex L's
  own example omits `GENERIC_ENTITY` on an extension, pinned in the tests).
  Interpreter: a value assigned, passed or returned must lie in its declared
  type (`UNKNOWN` in a `BOOLEAN`, a fraction in an `INTEGER`, a too long or
  not-`FIXED`-width `STRING`/`BINARY`, too many elements, too few in a
  complete value, a duplicate in a `UNIQUE` `LIST`/`ARRAY`) or `EvalError`
  is raised (the rule is "not evaluated", never violated); declared bounds
  are kept for `LOBOUND`/`HIBOUND`; items of unrelated enumerations are not
  equal; constructed entities compare by value. `Schema.is_open` no longer
  holds for every member of an extensible family: a type that is not
  `EXTENSIBLE` has a fixed domain. `long_form` keeps enumeration families
  one type (see above). Validation messages say "an ARRAY".
- 2.9.0: Annex C (instance limits imposed by the interface specification).
  `long_form` reduces a supertype expression's missing `AND` partner as the
  annex says (`ONEOF(A, A)`: `A` is not instantiable there) instead of
  dropping it, which allowed `A` alone. Validation: an instance made only of
  `REFERENCE`d and implicitly interfaced entities must be used by another
  instance (new code `interfaced-only`; before, only all-`REFERENCE`d ones
  were judged), and `TOTAL_OVER` lists are pruned to the governing schema's
  entity pool. `complex_entity_types` no longer admits an abstract supertype
  that has no subtypes. EXPRESS lexing (clause 7): a string literal that
  spans lines is a syntax error (it ends at the newline, 7.1.5.2); a remark
  holding a character outside the EXPRESS character set gets a `grammar`
  warning (rules 145/149). New: `annex_b.prune`,
  `annex_b.interfaced_entity_types`, `Schema.independent`, `Schema.in_pool`.
- 2.8.0: Annex B semantics for supertype expressions: `ONEOF` and `AND` are
  global constraints (steps j and k), so names shared between operands are
  judged as the standard does — `zone_structural_makeup`'s subtypes are now
  `uninstantiable` in AP242 (and AP203/209/210), and a `oneof` error can name
  a single subtype (`... but this instance is a T`). New in `step21.annex_b`:
  `EvaluatedSet`, `evaluate`, `complex_entity_types` (checked against the
  annex's three examples). `ABSTRACT;` in a `SUBTYPE_CONSTRAINT` (as Annex B
  example 3 writes it) is read as `ABSTRACT SUPERTYPE;` with a `grammar`
  warning (rule 165). `long_form` keeps a `SUBTYPE_CONSTRAINT` for an
  `ABSTRACT` entity (9.2.4) as a declaration instead of folding it into
  `ABSTRACT SUPERTYPE OF` (the syntax Annex K deprecates), which turned an
  abstract entity into an abstract supertype and made its generalized
  attributes illegal; `check_legality` now reports such attributes (code
  `illegal`; none in SMRL or the AP242 long forms).
- 2.7.0: Annex A conformance warnings (code `grammar`, citing the syntax
  rule) for constructs the parser accepts beyond the grammar;
  `EntityDecl.abstract_entity` tells `ABSTRACT` from `ABSTRACT SUPERTYPE`,
  which `write_express` no longer conflates; `write_express` spells reals
  with a `.` before the exponent (`1.0e+18`) and parenthesises unary
  operands that are not primaries (`NOT ({...})`), as Annex A requires.
- 2.6.0: `REFERENCE FROM` instantiation rule (code `reference-only`);
  item-level syntax error recovery (a declaration keeps its other items, so
  `Schema.check()` may now report findings inside it); remarks and tagged
  remarks; `FORMAT` (symbolic forms); `write_express`; `long_form`;
  `step21 express`.
- 2.5.0: Annex B instance checking evaluates whole supertype expressions, so
  `AND` is enforced (new code `supertype`); ONEOF messages name the
  alternatives involved. `Schema.check()` adds `uninstantiable` warnings and
  `value` errors (`check_values`).
- 2.4.0: `Schema.check()` (and `step21 schema`) also report `illegal` and
  `type` issues, so the merged long form now has findings (see "Reading
  EXPRESS"); ambiguous attribute names in rules are resolved by static type,
  so rules that were "not evaluated" may now pass or fail.
- 2.3.0: EXTENSIBLE selects/enumerations whose domain is incomplete (`is_open`)
  are no longer checked — loading a base module alone used to flag every
  reference through an `EXTENSIBLE GENERIC_ENTITY SELECT`. `RENAMED`
  attributes resolve by their new name.
- 2.2.0: `WhereStats.rules_supported` now counts rules evaluated to
  completion at least once (it used to count rules matching the old pattern
  subset); `WhereIssue`'s instance id is None for global rules.
- 2.1.0: definite declared-type mismatches (code `type`) are now **errors**;
  2.0 reported a coarser subset of them as warnings.
- `REFERENCE`-section URIs and anchors are parsed and exposed, but external
  files they point at are not fetched.
