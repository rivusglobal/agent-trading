"""Submission-time validation for user-authored alpha metrics."""

from __future__ import annotations

import ast


def validate_alpha_metric_code(source_code: str, class_name: str) -> str | None:
    """Return ``None`` when ``class_name`` implements the alpha metric interface."""

    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        return f"source is not valid Python: {exc.msg}"

    target: ast.ClassDef | None = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            target = node
            break
    if target is None:
        return f"class {class_name!r} was not found"

    methods = {node.name: node for node in target.body if isinstance(node, ast.FunctionDef)}
    compute = methods.get("compute")
    if compute is None:
        return f"{class_name}.compute(session) is required"
    positional = [arg.arg for arg in compute.args.posonlyargs + compute.args.args]
    if positional[:2] != ["self", "session"]:
        return f"{class_name}.compute() must accept positional params: self, session"
    defaults = [None] * (len(positional) - len(compute.args.defaults)) + list(compute.args.defaults)
    required_after_session = [
        name for name, default in zip(positional[2:], defaults[2:], strict=False) if default is None
    ]
    required_after_session.extend(
        arg.arg
        for arg, default in zip(compute.args.kwonlyargs, compute.args.kw_defaults, strict=False)
        if default is None
    )
    if required_after_session:
        return (
            f"{class_name}.compute() must not require arguments beyond session: "
            f"{required_after_session}"
        )

    metric_name = next(
        (
            node
            for node in target.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "metric_name"
            and any(
                isinstance(dec, ast.Name) and dec.id == "property" for dec in node.decorator_list
            )
        ),
        None,
    )
    if metric_name is None:
        return f"{class_name}.metric_name @property is required"
    metric_name_args = metric_name.args.posonlyargs + metric_name.args.args
    if [arg.arg for arg in metric_name_args] != ["self"] or metric_name.args.kwonlyargs:
        return f"{class_name}.metric_name property must accept only self"
    return None
