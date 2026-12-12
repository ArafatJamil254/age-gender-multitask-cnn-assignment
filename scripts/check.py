"""Quick checks for step 1: model shapes and filename parsing.

Run from the project root:  python scripts/check.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from model.dataset import UTKFaceDataset, parse_filename, val_transform
from model.model import MultiTaskCNN


def main():
    # 1. Filename parsing
    assert parse_filename('25_0_2_20170116174525125.jpg.chip.jpg') == (25, 0)
    assert parse_filename('9_1_2_20161219204347420.jpg.chip.jpg') == (9, 1)
    assert parse_filename('116_1_0_20170101000000000.jpg.chip.jpg') == (116, 1)
    assert parse_filename('not_a_utkface_name.jpg') is None
    assert parse_filename('25_5_2_20170116174525125.jpg') is None   # gender must be 0/1
    assert parse_filename('200_0_2_20170116174525125.jpg') is None  # age out of range
    assert parse_filename('random.jpg') is None
    print('Filename parsing: OK')

    # 2. Model forward pass shapes
    model = MultiTaskCNN()
    model.eval()
    dummy = torch.randn(4, 3, 64, 64)
    with torch.no_grad():
        age, gender = model(dummy)
    assert age.shape == (4, 1), age.shape
    assert gender.shape == (4, 2), gender.shape
    print('Model output shapes: age', tuple(age.shape), 'gender', tuple(gender.shape), 'OK')
    print('Trainable parameters:', sum(p.numel() for p in model.parameters()))

    # 3. Real dataset sample (only if the data is downloaded)
    folder = 'data/UTKFace'
    if os.path.isdir(folder):
        files = sorted(os.listdir(folder))
        dataset = UTKFaceDataset(folder, files, transform=val_transform)
        print('Dataset size:', len(dataset))
        image, age, gender = dataset[0]
        print('First file:', files[0])
        print('Image shape:', tuple(image.shape),
              '| age label:', age.item(), '(=', age.item() * 100, 'years )',
              '| gender label:', gender.item())
        expected_age, expected_gender = parse_filename(files[0])
        assert abs(age.item() * 100 - expected_age) < 0.01
        assert gender.item() == expected_gender
        print('Dataset sample labels match filename: OK')
    else:
        print('data/UTKFace not found, skipping dataset check')

    print('All checks passed.')


if __name__ == '__main__':
    main()
