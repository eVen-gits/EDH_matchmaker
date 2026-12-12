"""Parameter specifications for algorithms, rulesets, and tournament config.

Each algorithm declares its tunable parameters in a sidecar YAML file named
``<ClassName>.params.yaml`` next to the module that defines the class. The file
is the single source of truth for a parameter's name, default, type, range, and
human description. Code never hard-codes these values.

Example ``src/logic/commander/ScoringHareruya.params.yaml``::

    wager_percent:
      default: 0.07
      type: float
      min: 0
      max: 1
      step: 0.01
      label: Wager %
      description: Fraction of a player's stack wagered into the pot each pod.

The loader is called once per class at definition time (see
``IScoringLogic.__init_subclass__`` / ``IPairingLogic.__init_subclass__``), so
there is no per-call file I/O.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml

# Allowed `type:` names in a sidecar, mapped to the Python type a default and
# the min/max bounds must match.
_TYPES: dict[str, type] = {
    "float": float,
    "int": int,
    "bool": bool,
    "str": str,
    # Containers, for tournament configuration fields. A list's elements are
    # typed by `item_type` (one of the scalar names above, or "dict"); a
    # dict is opaque (its keys belong to another spec, e.g. playoff_rounds).
    "list": list,
    "dict": dict,
}
_ITEM_TYPES = {"float": float, "int": int, "str": str, "dict": dict}

# Allowed `widget:` hints. If omitted, one is inferred from the type (see
# _infer_widget). The GUI (run_ui.ParamForm) maps each to a Qt widget.
_WIDGETS = frozenset(
    {
        "spinbox",
        "doublespinbox",
        "checkbox",
        "lineedit",
        "combobox",
        "slider",
        # List fields: pick any subset of `choices` (order = pick order), or
        # edit a free list of `item_type` values.
        "multiselect",
        "listedit",
        # Structured value the front end builds from other specs (e.g.
        # pairing_rounds from each pairing logic's spec); no generic widget.
        "custom",
    }
)


def _infer_widget(type_name: str, has_choices: bool) -> str:
    if type_name == "list":
        return "multiselect" if has_choices else "listedit"
    if has_choices:
        return "combobox"
    return {
        "dict": "custom",
        "bool": "checkbox",
        "int": "spinbox",
        "float": "doublespinbox",
        "str": "lineedit",
    }[type_name]


@dataclass(frozen=True)
class ParamSpec:
    """One tunable parameter of an algorithm, loaded from a sidecar YAML file."""

    name: str
    type: str
    default: Any
    description: str
    label: str
    widget: str
    min: float | None = None
    max: float | None = None
    step: float | None = None
    # Combobox choices, as a tuple so the spec stays hashable/frozen.
    choices: tuple[Any, ...] | None = None
    # Display transform: the widget shows value * scale with `suffix`, and the
    # entered value is divided by scale on read (wager: scale 100, suffix "%").
    scale: float | None = None
    suffix: str | None = None
    # (param_name, value): show this field only while that param equals value.
    visible_when: tuple[str, Any] | None = None
    # Element type of a "list" param (a scalar type name or "dict").
    item_type: str | None = None
    # Where the default comes from when it is not a constant, e.g.
    # "ruleset.DEFAULT_POD_SIZES": the selected ruleset's attribute. `default`
    # is then None in the spec.
    default_from: str | None = None
    # Where the allowed values come from when they depend on runtime state,
    # e.g. "ruleset.PLAYOFFS" or "rulesets"; narrows any static `choices`.
    choices_from: str | None = None
    # "organizer" for a setting an organizer should choose; None for internal
    # and simulation-only values, which a front end should not offer.
    audience: str | None = None
    # A per-round ruleset param that playoff stages ignore.
    swiss_only: bool = False


def _sidecar_path(cls: type, suffix: str = ".params.yaml") -> Path | None:
    """Returns the ``<ClassName><suffix>`` file beside the class's module.

    Walks the MRO so a subclass with no file of its own inherits the first
    ancestor that does (for example ScoringModifiedHareruya reuses
    ScoringHareruya's spec). Returns None if no file exists in the MRO.
    """
    for ancestor in cls.__mro__:
        module = sys.modules.get(ancestor.__module__)
        module_file = getattr(module, "__file__", None)
        if module_file is None:
            continue
        candidate = Path(module_file).parent / f"{ancestor.__name__}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def load_param_spec(cls: type, inherit: bool = True) -> dict[str, ParamSpec]:
    """Loads and validates the parameter spec for an algorithm class.

    Args:
        cls: The scoring or pairing logic class.
        inherit: If False, only the class's own sidecar counts, not an
            ancestor's (a game's config class must not re-own the base
            TournamentConfiguration fields).

    Returns:
        An ordered mapping of parameter name to ParamSpec. Empty if the class
        (and its ancestors) ship no sidecar file.

    Raises:
        ValueError: If a sidecar file exists but is malformed. The message names
            the file and the offending parameter.
    """
    path = _sidecar_path(cls)
    if path is not None and not inherit and path.name != f"{cls.__name__}.params.yaml":
        path = None
    if path is None:
        return {}

    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be a mapping of parameter names.")

    specs: dict[str, ParamSpec] = {}
    for name, descriptor in raw.items():
        specs[name] = _build_spec(path, name, descriptor)

    # Post-pass: a visible_when can only reference a param defined in this file.
    for spec in specs.values():
        if spec.visible_when is not None and spec.visible_when[0] not in specs:
            raise ValueError(
                f"{path}: parameter '{spec.name}': visible_when references "
                f"unknown parameter '{spec.visible_when[0]}'."
            )
    return specs


def validate_values(
    specs: Mapping[str, ParamSpec], values: Mapping[str, Any], where: str
) -> None:
    """Validates a {param_name: value} mapping against a loaded param spec.

    Used to check a tournament-config override (e.g. a round's
    ``ruleset_params``) against the owning algorithm's ``PARAM_SPEC``, since
    such overrides bypass the sidecar-loading validation in `_build_spec`.

    Args:
        specs: The algorithm's parameter spec (its ``PARAM_SPEC``).
        values: The values to validate, keyed by parameter name.
        where: Human-readable location, used in the raised message.

    Raises:
        ValueError: On an unknown parameter name, a value of the wrong
            type, a value outside its declared min/max, or a value not in
            its declared choices.
    """
    for name, value in values.items():
        if name not in specs:
            raise ValueError(f"{where}: unknown parameter '{name}'.")
        spec = specs[name]
        if not _is_type(value, spec.type):
            raise ValueError(f"{where}: '{name}' must be a {spec.type}, got {value!r}.")
        items = value if spec.type == "list" else [value]
        for item in items:
            if spec.item_type is not None and not _is_type(item, spec.item_type):
                raise ValueError(
                    f"{where}: '{name}' items must be {spec.item_type}, got {item!r}."
                )
            if spec.min is not None and item < spec.min:
                raise ValueError(f"{where}: '{name}'={item!r} is below min {spec.min}.")
            if spec.max is not None and item > spec.max:
                raise ValueError(f"{where}: '{name}'={item!r} is above max {spec.max}.")
            if spec.choices is not None and item not in spec.choices:
                raise ValueError(
                    f"{where}: '{name}'={item!r} is not one of {spec.choices}."
                )


def _is_type(value: Any, type_name: str) -> bool:
    """Whether value matches a sidecar type name (an int passes as float)."""
    if type_name == "float":
        return not isinstance(value, bool) and isinstance(value, (int, float))
    # bool is a subclass of int, so compare exact types.
    return type(value) is {**_TYPES, **_ITEM_TYPES}[type_name]


def _build_spec(path: Path, name: str, descriptor: Any) -> ParamSpec:
    """Validates one descriptor mapping and returns a ParamSpec, or raises."""

    def fail(msg: str) -> ValueError:
        return ValueError(f"{path}: parameter '{name}': {msg}")

    if not isinstance(descriptor, dict):
        raise fail("descriptor must be a mapping.")
    default_from = descriptor.get("default_from")
    if default_from is not None:
        if not isinstance(default_from, str):
            raise fail("'default_from' must be a string.")
        if descriptor.get("default") is not None:
            raise fail("set either 'default' or 'default_from', not both.")
    elif "default" not in descriptor:
        raise fail("missing required 'default'.")
    if "description" not in descriptor:
        raise fail("missing required 'description'.")
    choices_from = descriptor.get("choices_from")
    if choices_from is not None and not isinstance(choices_from, str):
        raise fail("'choices_from' must be a string.")

    audience = descriptor.get("audience")
    if audience not in (None, "organizer"):
        raise fail(f"unknown audience '{audience}'; use 'organizer' or omit it.")

    default = descriptor.get("default")

    type_name = descriptor.get("type")
    if type_name is None and default_from is not None:
        raise fail("'type' is required with 'default_from'.")
    if type_name is None:
        # Infer from the default so `type:` is optional for obvious cases.
        for candidate, py in _TYPES.items():
            # bool is a subclass of int - check it before int wins.
            if type(default) is py:
                type_name = candidate
                break
        else:
            raise fail(f"cannot infer 'type' from default {default!r}; set it.")
    if type_name not in _TYPES:
        raise fail(f"unknown type '{type_name}'; use one of {sorted(_TYPES)}.")

    item_type = descriptor.get("item_type")
    if type_name == "list":
        if item_type not in _ITEM_TYPES:
            raise fail(f"list needs 'item_type', one of {sorted(_ITEM_TYPES)}.")
    elif item_type is not None:
        raise fail("'item_type' only applies to type 'list'.")

    # Checked element-wise for a list: each item against min/max/choices.
    values: list[Any] = []
    if default_from is None:
        # bool is a subclass of int, so guard both directions explicitly.
        if type(default) is not _TYPES[type_name]:
            raise fail(f"default {default!r} is not of type '{type_name}'.")
        values = cast(list[Any], default) if type_name == "list" else [default]
        if item_type is not None and not all(_is_type(v, item_type) for v in values):
            raise fail(f"default {default!r} items must be '{item_type}'.")

    low = descriptor.get("min")
    high = descriptor.get("max")
    for bound_name, bound in (("min", low), ("max", high)):
        if bound is not None and not isinstance(bound, (int, float)):
            raise fail(f"'{bound_name}' must be numeric.")
    if low is not None and high is not None and low > high:
        raise fail(f"min ({low}) is greater than max ({high}).")
    for value in values:
        if low is not None and value < low:
            raise fail(f"default {default!r} is below min {low}.")
        if high is not None and value > high:
            raise fail(f"default {default!r} is above max {high}.")

    step = descriptor.get("step")
    if step is not None and not isinstance(step, (int, float)):
        raise fail("'step' must be numeric.")

    choices = descriptor.get("choices")
    if choices is not None:
        if not isinstance(choices, list) or not choices:
            raise fail("'choices' must be a non-empty list.")
        if any(v not in choices for v in values):
            raise fail(f"default {default!r} is not one of choices {choices}.")
        choices = tuple(choices)

    widget = descriptor.get("widget")
    if widget is None:
        widget = _infer_widget(type_name, choices is not None)
    elif widget not in _WIDGETS:
        raise fail(f"unknown widget '{widget}'; use one of {sorted(_WIDGETS)}.")

    scale = descriptor.get("scale")
    if scale is not None and not isinstance(scale, (int, float)):
        raise fail("'scale' must be numeric.")
    suffix = descriptor.get("suffix")

    visible_when = descriptor.get("visible_when")
    if visible_when is not None:
        if not isinstance(visible_when, dict) or len(visible_when) != 1:
            raise fail("'visible_when' must be a single {param: value} mapping.")
        visible_when = next(iter(visible_when.items()))  # (param_name, value)

    return ParamSpec(
        name=name,
        type=type_name,
        default=default,
        description=str(descriptor["description"]).strip(),
        label=str(descriptor.get("label", name)),
        widget=widget,
        min=low,
        max=high,
        step=step,
        choices=choices,
        scale=scale,
        suffix=str(suffix) if suffix is not None else None,
        visible_when=visible_when,
        item_type=item_type,
        default_from=default_from,
        choices_from=choices_from,
        audience=audience,
        swiss_only=bool(descriptor.get("swiss_only", False)),
    )
