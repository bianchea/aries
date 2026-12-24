"""Compact summaries of frozen affine temporal rules, without hot-loop arrays."""


def format_temporal_plan(plan):
    """Render mathematical roles, carriers and numerical decisions for debugging."""
    lines = ['Temporal plan', '-------------']
    for j, (coordinate, rule) in enumerate(zip(plan.problem.coordinates, plan.rules)):
        lines += [f'q{j} ({coordinate.label}):', f'  role: {coordinate.role}']
        if coordinate.values:
            lines.append(f'  values: {coordinate.values}')
        if coordinate.bounds:
            lines.append(f'  bounds: {coordinate.bounds}')
        lines.append(f'  dependencies: {plan.problem.dependencies[j]}')
        if coordinate.role == 'transformed':
            lines += [f'  output: {coordinate.output_label}',
                      f'  sign: {coordinate.transform_sign:+d}',
                      f'  frequency range: {coordinate.frequency_range}']
        if rule.order is not None:
            lines += [f'  carrier: {rule.carrier}',
                      f'  residual phase: {rule.residual_interval}',
                      f'  kappa: {rule.kappa_max}',
                      f'  GL candidate: {rule.phase_order}',
                      f'  selected: {rule.order}']
            if rule.amplitude_representation:
                lines += [f'  amplitude: {rule.amplitude_representation}',
                          f'  conditional contexts: {rule.conditional_context_count}']
            if rule.carriers:
                lines.append(f'  compiled carriers: {tuple(sorted(set(rule.carriers)))}')
            if rule.segment_orders:
                lines.append(f'  local orders: {min(rule.segment_orders)}..{max(rule.segment_orders)} '
                             f'({len(rule.segment_orders)} segments)')
            if rule.defects:
                lines.append('  conditional defect:')
                lines.extend(f'    GL{order}: {defect:.6g}'
                             for order, defect in rule.defects)
    return '\n'.join(lines)
