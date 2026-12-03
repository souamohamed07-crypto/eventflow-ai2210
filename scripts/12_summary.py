"""Regenerate the milestone table and chart from the verified progression snapshot."""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLORS = {'Course reference': '#e18c34', 'Model': '#305d8a', 'Ensemble': '#137a70'}


def write_report(rows):
    lines = [
        '# Model progression on validation data', '',
        'Each row pairs the two losses from one milestone. Accuracy is top-1 on VAL-ALL. '
        'The course baseline accuracies were recalculated from the original validation fits. '
        'Ensemble accuracies use the saved validation probabilities and inner-validation weights.', '',
        '| Milestone | VAL-ALL loss | VAL-TESTLIKE loss | VAL-ALL accuracy | Source commit |',
        '| --- | ---: | ---: | ---: | --- |',
    ]
    for row in rows:
        lines.append(f'| {row["milestone"]} | {float(row["val_all"]):.6f} | '
                     f'{float(row["val_testlike"]):.6f} | {float(row["accuracy"]):.3%} | '
                     f'`{row["source_commit"]}` |')
    lines.extend(['', '![Model progression on VAL-ALL](figures/model_progress.png)', ''])
    (ROOT / 'reports' / 'summary.md').write_text('\n'.join(lines))


def write_figure(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    labels = [row['milestone'] for row in rows]
    losses = [float(row['val_all']) for row in rows]
    fig, ax = plt.subplots(figsize=(10, 7.5))
    bars = ax.barh(labels, losses, color=[COLORS[row['group']] for row in rows], height=0.64)
    ax.invert_yaxis()
    ax.set(xlim=(0, max(losses) * 1.12), xlabel='Multiclass log loss (lower is better)',
           title='EventFlow model progression on VAL-ALL')
    ax.bar_label(bars, labels=[f'{value:.4f}' for value in losses], padding=5, fontsize=9)
    ax.grid(axis='x', alpha=0.2)
    ax.set_axisbelow(True)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.legend(handles=[Patch(color=color, label=label) for label, color in COLORS.items()], loc='lower right')
    fig.tight_layout()
    fig.savefig(ROOT / 'reports' / 'figures' / 'model_progress.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--milestones', type=Path, default=ROOT / 'results' / 'model_progress.csv')
    args = parser.parse_args()
    with args.milestones.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    write_report(rows)
    write_figure(rows)


if __name__ == '__main__':
    main()
