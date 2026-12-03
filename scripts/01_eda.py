"""Regenerate a numeric EDA report; figures are supplementary only."""
from importlib import import_module
import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from eventflow.data import (CLASSES, READINGS, ROOT, evaluate_on_test,
                            load_events, next_event_examples)
from eventflow.split import load_or_create_splits
baseline_tools = import_module("02_baselines")
append_run = baseline_tools.append_run


def table(frame):
    """Avoid an extra markdown dependency in the offline environment."""
    if isinstance(frame, pd.Series):
        frame = frame.to_frame()
    frame = frame.reset_index()
    lines = ['| ' + ' | '.join(map(str, frame.columns)) + ' |',
             '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |']
    for row in frame.itertuples(index=False, name=None):
        lines.append('| ' + ' | '.join(f'{x:.5g}' if isinstance(x, float) else str(x)
                                       for x in row) + ' |')
    return '\n'.join(lines)


def entropy(prob):
    positive = np.asarray(prob)
    positive = positive[positive > 0]
    return float(-(positive * np.log(positive)).sum())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation-only', action='store_true',
                        help='Describe training data and saved cuts without reading either test CSV')
    args = parser.parse_args(argv)
    start = time.perf_counter()
    train = load_events()
    if args.validation_only:
        for name in ('train_ids.csv', 'val_ids.csv', 'testlike_cuts.csv'):
            if not (ROOT / 'splits' / name).exists():
                parser.error('Restore the saved validation split and prefix cuts')
    test = None if args.validation_only else load_events('test')
    train_ids, val_ids, cuts = load_or_create_splits(train, test)
    examples = next_event_examples(train)
    report = ['# EventFlow exploratory summary',
              'Descriptive training-data analysis. Test covariates are used only for prefix lengths and structural checks. '
              'Test-label frequencies are a final descriptive check through evaluate_on_test, never a model-selection input. '
              'Training aggregates below describe the full training CSV; baseline preprocessing is fitted only on its training split. '
              'Entropies use natural logarithms (nats); correlations use pairwise complete observations.']

    if args.validation_only:
        report[1] = ('Descriptive analysis of the training CSV and saved validation cuts. '
                     'Entropies use natural logarithms and correlations use pairwise complete observations.')

    def section(title, text):
        report.extend(['## ' + title, text])

    test_shape = (f'Test: {test.shape[0]:,} rows × {test.shape[1]} columns; '
                  f'{test.sequence_id.nunique():,} sequences. ') if test is not None else ''
    section('Shapes and validation',
            f'Train: {train.shape[0]:,} rows × {train.shape[1]} columns; '
            f'{train.sequence_id.nunique():,} sequences. ' + test_shape +
            f'Next-event training examples: {len(examples):,}. Split: {len(train_ids)} train / '
            f'{len(val_ids)} validation sequences; {len(cuts)} test-like cuts (3–5 distinct cuts per sequence). '
            'Each cut stores a prefix row count; its target is the next row. Sampling uses the empirical test-length '
            'distribution conditioned on a following training event existing; duplicate sampled lengths are redrawn.')
    train_lengths = train.groupby('sequence_id').size()
    prefix_lengths = test.groupby('sequence_id').size() if test is not None else cuts.prefix_length
    prefix_label = 'test_prefix' if test is not None else 'saved_validation_prefix'
    section('Sequence lengths', table(pd.DataFrame({
        'train_complete': train_lengths.describe(percentiles=[.05, .25, .5, .75, .95]),
        prefix_label: prefix_lengths.describe(percentiles=[.05, .25, .5, .75, .95])})))
    fig, ax = plt.subplots()
    ax.hist(train_lengths, bins=30, alpha=.6, label='train complete')
    ax.hist(prefix_lengths, bins=30, alpha=.6, label=prefix_label.replace('_', ' '))
    ax.set(xlabel='Observed events per sequence', ylabel='Sequence count')
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / 'reports/figures/sequence_lengths.png')
    plt.close(fig)
    frequency = train.event_type.value_counts().reindex(CLASSES, fill_value=0)
    section('Training class frequencies', table(pd.DataFrame({
        'count': frequency, 'fraction': frequency / len(train),
        'next_event_fraction': examples.target.value_counts(normalize=True).reindex(CLASSES)})))
    counts = pd.crosstab(examples.event_type, examples.target).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    probabilities = counts.div(counts.sum(axis=1), axis=0)
    section('Next-event transition matrix', 'Rows are previous events; columns are next events. Values are row probabilities.\n\n' + table(probabilities))
    top = counts.stack().rename('count').to_frame()
    top['p_next_given_previous'] = probabilities.stack()
    top = top.sort_values('count', ascending=False).head(20)
    section('Top transitions by count', table(top))
    marginal = counts.sum(axis=0) / counts.to_numpy().sum()
    conditional = sum(counts.loc[c].sum() / counts.to_numpy().sum() * entropy(probabilities.loc[c]) for c in CLASSES)
    section('Predictability from previous event',
            f'Marginal next-event entropy: {entropy(marginal):.6f} nats. '
            f'Conditional entropy H(next | previous): {conditional:.6f} nats. '
            f'Entropy reduction: {entropy(marginal) - conditional:.6f} nats. '
            'These are descriptive in-sample estimates, not validation log losses.')
    fig, ax = plt.subplots(figsize=(11, 10))
    picture = ax.imshow(probabilities, vmin=0, vmax=probabilities.to_numpy().max())
    ax.set_xticks(range(14), CLASSES, rotation=90, fontsize=7)
    ax.set_yticks(range(14), CLASSES, fontsize=7)
    ax.set(xlabel='Next event', ylabel='Previous event')
    fig.colorbar(picture, ax=ax)
    fig.tight_layout()
    fig.savefig(ROOT / 'reports/figures/transitions.png')
    plt.close(fig)
    missing = train.isna()
    by_sequence = missing.groupby(train.sequence_id).mean()
    # Adjacent-missing probability distinguishes blocks from isolated missing values.
    previous_missing = missing.groupby(train.sequence_id).shift(1, fill_value=False)
    pairs = (missing & previous_missing).sum()
    denominator = previous_missing.sum().replace(0, np.nan)
    missing_summary = pd.DataFrame({
        'overall_fraction': missing.mean(),
        'sequences_with_missing_fraction': (by_sequence > 0).mean(),
        'sequence_rate_p50': by_sequence.quantile(.5),
        'sequence_rate_p95': by_sequence.quantile(.95),
        'sequence_rate_max': by_sequence.max(),
        'p_missing_given_previous_missing': pairs / denominator})
    section('Missing values and clustering', table(missing_summary) +
            '\n\nCompare the adjacent-missing probability with the overall fraction: higher values suggest '
            'temporal blocks. The sequence-rate spread shows whether missingness concentrates in particular machines. '
            'NaN in the conditional column means there is no previous missing observation. '
            'Here adjacent missingness is close to overall missingness, with no strong evidence of temporal blocks. '
            'Affected sensors have missing values in most machines rather than only a small subset.')
    unique = train.groupby('sequence_id').nunique(dropna=False)
    section('Columns constant within a sequence', table(pd.DataFrame({
        'constant_sequence_fraction': (unique <= 1).mean(),
        'max_unique_per_sequence': unique.max()})))
    categories = ['event_type', 'subsystem', 'severity', 'shift_code', 'operator_group',
                  'device_family', 'firmware_channel']
    cardinalities = {'train_unique': train[categories].nunique(dropna=False)}
    if test is not None:
        cardinalities['test_unique'] = test[categories].nunique(dropna=False)
    section('Categorical cardinalities', table(pd.DataFrame(cardinalities)))
    mapping = train.groupby('event_type').subsystem.agg(['nunique', 'first'])
    section('Event type and subsystem', table(mapping) +
            f'\n\nSubsystem is determined by event_type in training: {bool((mapping["nunique"] == 1).all())}.')
    correlations = train[READINGS].corr()
    section('Sensor correlations and redundancy',
            f'Temperature pair Pearson r = {correlations.loc["temperature_reading", "temp_probe_b"]:.6f}; '
            f'vibration pair r = {correlations.loc["vibration_reading", "vibration_probe_b"]:.6f}. '
            'The complete matrix includes telemetry-to-reading and telemetry-to-telemetry correlations. '
            'High absolute correlations indicate possible redundant inputs.\n\n' + table(correlations))
    upper = correlations.where(np.triu(np.ones(correlations.shape), k=1).astype(bool)).stack()
    strongest = upper.loc[upper.abs().sort_values(ascending=False).head(12).index]
    section('Strongest sensor correlations', table(strongest.rename('Pearson_r')))
    gaps = train.groupby('sequence_id').timestamp.diff()
    section('Time gaps overall', table(gaps.describe(percentiles=[.01, .05, .5, .95, .99]).rename('gap')))
    gap_frame = pd.DataFrame({'event_type': train.event_type, 'gap_before': gaps})
    gap_stats = gap_frame.groupby('event_type').gap_before.agg(['count', 'mean', 'std', 'median', 'min', 'max'])
    means = gap_stats['mean']
    grand = gaps.mean()
    total_ss = ((gaps - grand) ** 2).sum()
    between_ss = (gap_stats['count'] * (means - grand) ** 2).sum()
    section('Time gap before an event by its type', table(gap_stats) +
            f'\n\nMean gap ranges from {means.min():.5f} to {means.max():.5f}; '
            f'type explains {between_ss / total_ss:.5%} of gap variance (descriptive eta-squared). '
            'This measures association, not causation. The gap leading into the unknown next event is unavailable '
            'at prediction time and must never be used as an input.')
    checks = []
    datasets = [('train', train)] if test is None else [('train', train), ('test', test)]
    for name, frame in datasets:
        # Check source file order too: sorting in load_events must not hide disorder.
        from eventflow.data import data_dir
        raw = pd.read_csv(data_dir() / f'eventflow_{name}.csv',
                          usecols=['sequence_id', 'event_index', 'timestamp'])
        for order, view in [('source order', raw), ('sorted event_index', frame)]:
            differences = view.groupby('sequence_id')[['event_index', 'timestamp']].diff()
            checks.append({'dataset': name, 'order': order,
                           'index_decreases': int((differences.event_index < 0).sum()),
                           'index_ties': int((differences.event_index == 0).sum()),
                           'timestamp_decreases': int((differences.timestamp < 0).sum()),
                           'timestamp_ties': int((differences.timestamp == 0).sum()),
                           'missing_index_or_time': int(view[['event_index', 'timestamp']].isna().any(axis=1).sum())})
    section('Monotonicity within sequences', table(pd.DataFrame(checks)))
    sensor_means = examples.groupby('target')[READINGS].mean().reindex(CLASSES)
    section('Current sensor means grouped by NEXT event',
            'Only readings on the current row are grouped against its following event; no target-row sensors are used.\n\n' + table(sensor_means))
    # Standardized range makes differences comparable across sensors with different units.
    ranges = (sensor_means.max() - sensor_means.min()) / examples[READINGS].std()
    section('Between-next-class sensor mean ranges', table(ranges.sort_values(ascending=False).rename('range_over_overall_std')))
    telemetry = [c for c in READINGS if c.startswith('telemetry_')]
    telemetry_correlations = correlations.loc[telemetry].copy()
    for c in telemetry:
        telemetry_correlations.loc[c, c] = np.nan
    section('Telemetry observation',
            f'Maximum absolute telemetry correlation with any other reading/channel: '
            f'{telemetry_correlations.abs().max().max():.5f}. '
            'Telemetry channels show little linear redundancy or linear association with other readings; '
            'this does not rule out nonlinear or history-dependent information.')
    # The sole label reader also serves the required final descriptive label summary.
    if not args.validation_only:
        _, test_frequency = evaluate_on_test()
        section('Final descriptive test-label frequencies', table(pd.DataFrame({
            'count': test_frequency, 'fraction': test_frequency / test_frequency.sum()})))
    section('Observations worth checking in future modelling',
            f'The strongest sensor association is {strongest.index[0]} (r={strongest.iloc[0]:.4f}). '
            f'The largest next-class mean separation is {ranges.idxmax()} ({ranges.max():.4f} overall standard deviations). '
            f'The highest missing rate is {missing.mean().idxmax()} ({missing.mean().max():.2%}). '
            'These associations are exploratory; future feature choices must be evaluated on validation, not on final test scores.')
    section('Implications for modelling', '\n'.join([
        '- Keep entire machines in one split to avoid sharing machine-specific context.',
        '- Use the saved test-like cuts to assess the same prefix setting as the final task.',
        '- Previous-event transitions provide an interpretable baseline for the entropy reduction.',
        '- Impute and scale from the training split only; examine missingness blocks before adding missingness features.',
        '- Paired probes and correlated readings may carry redundant information; validate any simplification.',
        '- Machine-constant categories may provide context, but identifiers must not become baseline features.',
        '- Current sensor differences by next class motivate later history models; never use the unobserved next-event gap.',
        '- Keep final test results as a sanity check and use validation for every modelling decision.']))
    elapsed = time.perf_counter() - start
    report.append(f'Runtime: {elapsed:.2f} seconds.')
    (ROOT / 'reports/eda_summary.md').write_text('\n\n'.join(report) + '\n')
    scope = 'saved validation cuts' if args.validation_only else 'final test-label frequency summary only'
    append_run('eda', 'training descriptive statistics', 'seed=2210; no model', ('', ''),
               notes=f'EDA regenerated; {scope}; runtime={elapsed:.2f}s')
    print(f'Report: reports/eda_summary.md; runtime {elapsed:.2f} seconds')


if __name__ == '__main__':
    main()
