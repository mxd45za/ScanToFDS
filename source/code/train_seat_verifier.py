"""Fit a candidate model from room-split annotations and confirmed Workbench labels."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import seat_verifier
from review_learning import _publish


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('samples', type=Path, help='JSONL with train, validation and test room splits')
    parser.add_argument('--out', required=True, type=Path, help='New model file to evaluate before activation')
    parser.add_argument('--feedback', type=Path, help='Optional seat_labels.json from the Workbench')
    args = parser.parse_args()
    contents = args.samples.read_text(encoding='utf-8-sig')
    source_rows = (json.loads(contents) if contents.lstrip().startswith('[') else
                   [json.loads(line) for line in contents.splitlines() if line.strip()])
    train = [row for row in source_rows if row['split'] == 'train' and row['label'] in seat_verifier.LABELS]
    validation = [row for row in source_rows
                  if row['split'] == 'validation' and row['label'] in seat_verifier.LABELS]
    reserved = {row['source_sha256'] for row in source_rows if row['split'] != 'train'}
    if any(row['source_sha256'] in reserved for row in train):
        parser.error('同一个点云不能同时作为训练样本和验证/测试样本。')
    if args.feedback:
        samples = json.loads(args.feedback.read_bytes())['samples']
        train.extend(row for row in samples if row['source_sha256'] not in reserved)
    if args.out.exists():
        parser.error('保存到新的模型路径，供比较验证。')
    model = seat_verifier.fit(train, validation)
    model['annotation_sha256'] = hashlib.sha256(args.samples.read_bytes()).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    _publish(args.out, model)
    print(json.dumps({'training': model['training'], 'validation': model['validation'],
                      'threshold': model['threshold']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
