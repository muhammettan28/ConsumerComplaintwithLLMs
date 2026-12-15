"""Audit source-label ambiguity without changing data or running models.

Example:
    python utils/audit_source_label_ambiguity.py --output-dir /tmp/source-label-audit

HF sensitivity rows require locally retained per-example prediction files.
Missing prediction sets are reported explicitly rather than reconstructed
from rounded metric summaries.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

if __package__:
    from .audit_experiments import ROOT, matrix, metrics, normalize, text_hash
else:
    from audit_experiments import ROOT, matrix, metrics, normalize, text_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    source_path = ROOT / 'dataset/complaints.csv'
    source = pd.read_csv(source_path).dropna(subset=['product', 'narrative'])
    changed = int(source.narrative.ne(source.narrative.map(normalize)).sum())
    short = source[source.narrative.str.strip().str.len().between(1, 500)].copy()
    short['text_hash'] = short.narrative.map(text_hash)
    labels = short.groupby('text_hash')['product'].agg(lambda s: sorted(set(s)))
    ambiguous = set(labels[labels.map(len).gt(1)].index)
    affected, tests = [], {}
    for path in sorted((ROOT / 'dataset').glob('*subset*500.csv')):
        frame = pd.read_csv(path, keep_default_na=False)
        frame['text_hash'] = frame.narrative.map(text_hash)
        tests[path.stem] = frame
        for idx, row in frame[frame.text_hash.isin(ambiguous)].iterrows():
            affected.append({'dataset': path.stem, 'index': int(idx),
                             'text_hash': row.text_hash, 'saved_label': row.true_label,
                             'source_labels': '|'.join(labels[row.text_hash])})

    sensitivity, missing = [], []
    gguf = ['gemma4_12b', 'qwen3_14b', 'gpt-oss_20b']
    for condition in ['balanced', 'imbalanced']:
        specs = [('GGUF', model, 'fixed', ROOT / 'preds', f'preds_{model}_') for model in gguf]
        specs += [('HF adapter', model, seed,
                   ROOT / f'results/experiments/qlora/{model}_n500_s{seed}', 'preds_')
                  for model in ['gemma4', 'qwen3', 'phi4'] for seed in [1, 2, 3]]
        specs += [('SVM', f'n{n}', 'fixed', ROOT / 'results/experiments/classical',
                   f'preds_tfidf_svc_n{n}_') for n in [500, 2000, 10000, 20000]]
        for arm, model, seed, directory, prefix in specs:
            paths = [directory / f'{prefix}{s}_subset_{condition}_500.csv' for s in [1, 2, 3]]
            if not all(p.exists() for p in paths):
                missing.append({'arm': arm, 'model': model, 'fit_id': seed,
                                'condition': condition})
                continue
            parts = []
            for subset, path in enumerate(paths, 1):
                frame = pd.read_csv(path, keep_default_na=False).sort_values('index')
                test = tests[f'{subset}_subset_{condition}_500']
                assert frame['index'].tolist() == list(range(1000)), path
                assert frame.true_label.tolist() == test.true_label.tolist(), path
                if 'source_hash' in frame:
                    assert frame.source_hash.tolist() == [
                        hashlib.sha256(t.encode()).hexdigest() for t in test.narrative], path
                frame['source_label_ambiguity'] = test.text_hash.isin(ambiguous).to_numpy()
                parts.append(frame)
            full = pd.concat(parts, ignore_index=True)
            retained = full[~full.source_label_ambiguity]
            before = metrics(matrix(full.true_label, full.predicted_label))['f1_weighted']
            after = metrics(matrix(retained.true_label, retained.predicted_label))['f1_weighted']
            sensitivity.append({'arm': arm, 'model': model, 'fit_id': seed,
                                'condition': condition, 'n': len(full),
                                'excluded': int(full.source_label_ambiguity.sum()),
                                'f1_before': before, 'f1_after': after,
                                'change_pp': 100 * (after - before)})

    affected = pd.DataFrame(affected)
    rows = pd.DataFrame(sensitivity)
    summary = rows.groupby(['arm', 'model', 'condition'], as_index=False).agg(
        evaluations=('fit_id', 'nunique'), excluded=('excluded', 'first'),
        f1_before=('f1_before', 'mean'), f1_after=('f1_after', 'mean'),
        change_pp=('change_pp', 'mean'))
    preserved = all(
        g.sort_values('f1_before', ascending=False).model.tolist()
        == g.sort_values('f1_after', ascending=False).model.tolist()
        for _, g in summary.groupby(['arm', 'condition']))
    report = {'scope': 'Saved-data audit; primary data, predictions and scores unchanged',
              'source_sha256': hashlib.sha256(source_path.read_bytes()).hexdigest(),
              'nonmissing_source_texts': len(source), 'normalisation_changed_texts': changed,
              'source_conflicting_label_groups': len(ambiguous),
              'affected_unique_test_texts': int(affected.text_hash.nunique()),
              'affected_test_rows': len(affected),
              'affected_rows_by_dataset': affected.groupby('dataset').size().to_dict(),
              'within_arm_rankings_preserved': preserved,
              'missing_prediction_sets': missing,
              'aggregation': 'Pool three test subsets per fit; average HF fit scores separately'}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    affected.to_csv(args.output_dir / 'source_label_ambiguity_inputs.csv', index=False)
    rows.to_csv(args.output_dir / 'source_label_ambiguity_per_fit.csv', index=False)
    summary.to_csv(args.output_dir / 'source_label_ambiguity_sensitivity.csv', index=False)
    (args.output_dir / 'source_label_ambiguity.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
