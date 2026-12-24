"""Short, pasteable pathway recaps from resolved calculation records."""


def _state(state):
    if isinstance(state, tuple):
        return f'|{state[0]}><{state[1]}|'
    suffix = f';{state.boundary}' if state.boundary is not None else ''
    return f'|{state.surface}{suffix}>'


def _use(use):
    if use.observation is not None:
        event = use.observation
        return event.name + ('+' if event.sign == 1 else '-' if event.sign == -1 else '')
    if use.fields:
        return '*'.join(field.name + ('+' if field.sign == 1 else '-') for field in use.fields)
    return 'mu'


def pathway_lines(calculation):
    """The actual selected canonical histories, in execution order."""
    lines = []
    for index, (_name, path) in enumerate(calculation.pathways):
        states = (calculation.symbolic_pathways[index].state_pair_history
                  if path.closure == 'response' else
                  (path.steps[0].before,) + tuple(step.after for step in path.steps))
        text = _state(states[0])
        for step, after in zip(path.steps, states[1:]):
            text += f' -- {_use(step.use)} --> {_state(after)}'
        if path.readout is not None:
            text += ' => ' + _use(path.readout)
        lines.append(text)
    return tuple(lines)


def pathways_markdown(calculation):
    from .inspection import inspect_calculation,select,render
    return render(select(inspect_calculation(calculation,stage='compiled'),'pathways'),'md', companion=True)


def _revision():
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    if not (root / '.git').exists():
        revision = root / 'aries' / 'REVISION'
        return revision.read_text().strip() if revision.is_file() else None
    try:
        commit = subprocess.check_output(
            ['git', 'rev-parse', '--short=12', 'HEAD'], cwd=root, text=True).strip()
        modified = subprocess.check_output(
            ['git', 'status', '--porcelain', '--', 'aries'], cwd=root, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit + (' (modified)' if modified else '')


def execution_markdown(calculation, result, elapsed):
    from .. import __version__

    records = result.provenance
    lines = ['## Execution', '', f'- ARIES version: {__version__}']
    for name, info in calculation.surface_diagnostics.items():
        if 'harmonic_model' in info:
            lines.append(f"- Surface {name}: {info['harmonic_model']}")
    revision = _revision()
    if revision:
        lines.append(f'- Git commit: {revision}')
    lines.append(f'- Worker limit: {calculation.numerics.get("workers", 1)}')
    orders = records.get('quadrature_order_sets', ())
    if len(orders) == 1:
        points = [str(n) for n in orders[0] if n and n > 1]
        if points:
            lines.append('- Quadrature points per interval: ' + ' × '.join(points))
    evaluations = records.get('molecular_evaluations')
    if evaluations is not None:
        lines.append(f'- Molecular evaluations: {evaluations:,}')
    lines.append(f'- Wall time: {elapsed:.3f} s')
    return '\n'.join(lines) + '\n'


def write_pathways(calculation, *, inspection=False, output=None, result=None, elapsed=None):
    stem = (calculation.source if inspection and not calculation.provenance['output_declared']
            else calculation.output)
    stem = output or stem
    path = stem.with_suffix('.md')
    if path == calculation.output:
        raise ValueError('the numerical output path cannot also be the .md pathway companion')
    path.parent.mkdir(parents=True, exist_ok=True)
    text = pathways_markdown(calculation)
    if result is not None:
        text = text.rstrip() + '\n\n' + execution_markdown(calculation, result, elapsed)
    path.write_text(text, encoding='utf-8')
    return path
