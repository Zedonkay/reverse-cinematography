"""Write a compact case-level lighting table from the expanded FaceOLAT ledger."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/faceolat/training-full/paired-lighting-gains.json'
OUTPUT = ROOT / 'report/generated/degradation.tex'
CASES = (
    ('direct', 'primary', 'Measured single lamp, Cam06 (primary)'),
    ('direct', 'camera_Cam08', r'Measured single lamp, Cam08 ($\geq 30\degmark{}$ shift)'),
    ('direct', 'camera_Cam38', 'Measured single lamp, Cam38'),
    ('direct', 'camera_Cam39', 'Measured single lamp, Cam39'),
    ('mixed', 'camera_Cam08', 'Mixed lighting, Cam08'),
    ('mixed', 'primary_eye_support_0', 'Mixed, primary, lamp in neither eye'),
    ('mixed', 'primary_eye_support_1', 'Mixed, primary, lamp in one eye'),
    ('mixed', 'primary_eye_support_2', 'Mixed, primary, lamp in both eyes'),
)


def render_table(ledger):
    lines = [r'\begin{table}[H]', r'\centering',
             r'\caption{Where direction degrades. Changes in degrees relative to the portrait-only arm on the '
             r'same exposures. Each cell averages within-person median paired error changes. Positive values '
             r'mean higher error. Primary-camera support counts eyes with an observed ray within 12\degmark{} of '
             r'the target lamp. The case splits are descriptive.}', r'\label{tab:degradation}', r'\small',
             r'\begin{tabular}{lrrrrrr}', r'\toprule',
             r'& & & \multicolumn{2}{c}{Frozen DINOv3} & \multicolumn{2}{c}{Standalone DeiT} \\',
             r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
             r'Case & People & Exposures & Eyes & Fusion & Eyes & Fusion \\', r'\midrule']
    for task, subset, label in CASES:
        results = [ledger[f'{task}/{regime}'][arm][subset]
                   for regime in ('frozen', 'scratch') for arm in ('eyes', 'combined')]
        counts = {(row['people'], row['examples']) for row in results}
        if len(counts) != 1:
            raise ValueError(f'Inconsistent paired support for {task} {subset}')
        people, examples = counts.pop()
        changes = [f"${-row['mean_person_median_gain_deg']:+.2f}$" for row in results]
        lines.append(' & '.join((label, str(people), f'{examples:,}', *changes)) + r' \\')
    lines.extend((r'\bottomrule', r'\end{tabular}', r'\end{table}'))
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    OUTPUT.write_text(render_table(json.loads(SOURCE.read_text())))
