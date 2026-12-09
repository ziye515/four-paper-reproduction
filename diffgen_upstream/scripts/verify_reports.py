#!/usr/bin/env python3
"""Check report coverage and figure traceability without rerunning experiments."""
import csv
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from diffgen.common import save_json, sha256


def rows(name):
    with (ROOT / name).open(newline='') as source:
        return list(csv.DictReader(source))


def main():
    fidelity = rows('results/fidelity.csv')
    length = rows('results/length-sensitivity.csv')
    comparisons = rows('results/observed-pairwise-comparisons.csv')
    claim = json.loads((ROOT / 'results/claim-assessment.json').read_text())
    if len(fidelity) != 51 or len(length) != 105 or len(comparisons) != 168:
        raise ValueError('Observed report coverage changed; review the report contract.')
    if len({(r['method'], r['length'], r['field']) for r in length}) != 105:
        raise ValueError('Length report contains duplicate or missing method/length/field keys.')
    if (sum(r['diffgen_better'] == 'True' for r in comparisons) != claim['diffgen_better']
            or sum(r['tie'] == 'True' for r in comparisons) != claim['ties']):
        raise ValueError('Pairwise observations disagree with the claim assessment.')
    manifest_path = ROOT / 'results/figures/manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest['figure_count'] != 8 or len(manifest['figures']) != 8:
        raise ValueError('Eight figure groups are required.')
    verified = []
    for figure in manifest['figures']:
        if sha256(ROOT / figure['source_data']) != figure['source_sha256']:
            raise ValueError(f'Figure source hash changed: {figure["name"]}')
        if len(rows(figure['source_data'])) != figure['source_rows']:
            raise ValueError(f'Figure source row count changed: {figure["name"]}')
        for source in figure['inputs']:
            if sha256(ROOT / source['file']) != source['sha256']:
                raise ValueError(f'Original table differs: {source["file"]}')
        extensions = set()
        for output in figure['outputs']:
            path = ROOT / output['file']
            extensions.add(path.suffix)
            if sha256(path) != output['sha256']:
                raise ValueError(f'Export hash differs: {path.name}')
            if path.suffix == '.png':
                with Image.open(path) as image:
                    if min(image.size) < 600:
                        raise ValueError(f'Preview resolution is too low: {path.name}')
                    image.verify()
            elif path.suffix == '.svg':
                texts = ET.parse(path).findall('.//{http://www.w3.org/2000/svg}text')
                if not texts:
                    raise ValueError(f'Editable SVG text is absent: {path.name}')
            elif path.suffix == '.pdf':
                with path.open('rb') as source:
                    if source.read(5) != b'%PDF-':
                        raise ValueError(f'Invalid PDF export: {path.name}')
        if extensions != {'.png', '.svg', '.pdf'}:
            raise ValueError(f'Export set is incomplete: {figure["name"]}')
        verified.append(figure['name'])
    save_json(ROOT / 'results/delivery-audit.json', {
        'passed': True, 'target_complete': False, 'main_table_fields': len(fidelity),
        'length_table_fields': len(length), 'pairwise_comparisons': len(comparisons),
        'figure_groups': verified, 'figure_manifest_sha256': sha256(manifest_path),
        'visual_review_record': 'docs/figure-qa.md',
        'scope': 'Existing table coverage, source/export hashes, preview integrity, SVG text and PDF signatures. '
                 'No new training, request replay or claim of paper protocol equivalence.',
    })
    print('Report audit passed: 51 main fields, 105 length fields, 168 comparisons, 8 figure groups.', flush=True)


if __name__ == '__main__':
    main()
