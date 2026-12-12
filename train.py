"""Train the multitask CNN on UTKFace.

This follows the same style as my CVPR assignment notebook: a
train_epoch function, a validate_epoch function, and a simple epoch
loop that prints the numbers. The only real change is that every
batch now has two labels, so the loss is the sum of two losses:

    loss = CrossEntropy(gender) + MSE(age)

Age is divided by 100 in the dataset, so the MSE starts small and
does not completely dominate the gender loss. I kept the weighting
simple (just add them) for now. If one task learns much faster than
the other, I can try weighting them in a later step.
"""

import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from model.dataset import UTKFaceDataset, train_transform, val_transform
from model.model import MultiTaskCNN

device = 'cuda' if torch.cuda.is_available() else 'cpu'

torch.manual_seed(0)
np.random.seed(0)
random.seed(0)


def train_epoch(model, loader, optimizer, gender_criterion, age_criterion, device):
    model.train()
    total_loss = 0
    correct = 0
    total_age_error = 0
    total = 0

    for images, ages, genders in loader:
        images = images.to(device)
        ages = ages.to(device)
        genders = genders.to(device)

        optimizer.zero_grad()
        age_pred, gender_pred = model(images)
        loss = gender_criterion(gender_pred, genders) + age_criterion(age_pred, ages)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, preds = torch.max(gender_pred, 1)
        correct += (preds == genders).sum().item()
        # Age error in years: predictions are age / 100, so multiply back.
        total_age_error += torch.abs(age_pred - ages).sum().item() * 100
        total += genders.size(0)

    train_loss = total_loss / total
    train_gender_acc = correct / total
    train_age_mae = total_age_error / total
    return train_loss, train_gender_acc, train_age_mae


def validate_epoch(model, loader, gender_criterion, age_criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total_age_error = 0
    total = 0

    with torch.no_grad():
        for images, ages, genders in loader:
            images = images.to(device)
            ages = ages.to(device)
            genders = genders.to(device)

            age_pred, gender_pred = model(images)
            loss = gender_criterion(gender_pred, genders) + age_criterion(age_pred, ages)

            total_loss += loss.item() * images.size(0)
            _, preds = torch.max(gender_pred, 1)
            correct += (preds == genders).sum().item()
            total_age_error += torch.abs(age_pred - ages).sum().item() * 100
            total += genders.size(0)

    val_loss = total_loss / total
    val_gender_acc = correct / total
    val_age_mae = total_age_error / total
    return val_loss, val_gender_acc, val_age_mae


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--subset', type=int, default=0,
                        help='only use this many images (0 = all). '
                             'Useful for a quick smoke test.')
    args = parser.parse_args()

    print('Device:', device)

    data_folder = 'data/UTKFace'
    all_files = sorted(os.listdir(data_folder))
    print('Total images:', len(all_files))

    # Shuffle once with a fixed seed, then split 85% train / 15% validation.
    # The dataset is roughly balanced (about 52% male, 48% female), so a
    # plain shuffled split keeps both parts similar.
    random.shuffle(all_files)
    if args.subset > 0:
        all_files = all_files[:args.subset]
        print('Using subset of', len(all_files), 'images (smoke test)')
    split = int(0.85 * len(all_files))
    train_files = all_files[:split]
    val_files = all_files[split:]
    print('Train images:', len(train_files))
    print('Validation images:', len(val_files))

    train_data = UTKFaceDataset(data_folder, train_files, transform=train_transform)
    val_data = UTKFaceDataset(data_folder, val_files, transform=val_transform)

    # Important hyperparameters (same as the assignment)
    batch_size = 32
    learning_rate = 0.001
    epochs = args.epochs

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)

    model = MultiTaskCNN().to(device)
    optimizer = Adam(model.parameters(), lr=learning_rate)
    gender_criterion = nn.CrossEntropyLoss()
    age_criterion = nn.MSELoss()

    print(model)
    print('Trainable parameters:', sum(p.numel() for p in model.parameters()))

    for epoch in range(epochs):
        train_loss, train_gender_acc, train_age_mae = train_epoch(
            model, train_loader, optimizer, gender_criterion, age_criterion, device)
        val_loss, val_gender_acc, val_age_mae = validate_epoch(
            model, val_loader, gender_criterion, age_criterion, device)

        print(f'Epoch {epoch + 1}/{epochs}')
        print(f'Train Loss: {train_loss:.4f} | Gender Acc: {train_gender_acc:.4f} '
              f'| Age MAE: {train_age_mae:.2f} years')
        print(f'Val Loss: {val_loss:.4f} | Gender Acc: {val_gender_acc:.4f} '
              f'| Age MAE: {val_age_mae:.2f} years')


if __name__ == '__main__':
    main()
