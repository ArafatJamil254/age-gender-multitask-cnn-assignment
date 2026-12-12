import torch.nn as nn


class MultiTaskCNN(nn.Module):
    """Same CNN as my CVPR assignment, but with two output heads.

    In the assignment the model had one job: classify mango leaf images
    into 5 classes. Here the convolutional layers and the shared fully
    connected layer are exactly the same, only the last layer is split
    into two heads:

    - age_head predicts one number (the age, divided by 100)
    - gender_head gives 2 scores (male / female)

    So one face image goes in, and the model answers two questions
    about it at the same time. This is called multitask learning.
    """

    def __init__(self):
        super(MultiTaskCNN, self).__init__()

        # Convolutional layers (same as the assignment)
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3),  # 3x64x64 -> 16x62x62
            nn.MaxPool2d(2),                 # 16x31x31
            nn.ReLU(),

            nn.Conv2d(16, 32, kernel_size=3), # 32x29x29
            nn.MaxPool2d(2),                  # 32x14x14
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=3), # 64x12x12
            nn.MaxPool2d(2),                  # 64x6x6
            nn.ReLU()
        )

        # Shared fully connected layers (same as the assignment,
        # except the final classification layer is removed)
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, 128),
            nn.ReLU(),
            nn.Dropout(0.5)
        )

        # The two new heads. Both read the same 128 features.
        self.age_head = nn.Linear(128, 1)      # one number: age / 100
        self.gender_head = nn.Linear(128, 2)   # two scores: male, female

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        age = self.age_head(x)
        gender = self.gender_head(x)
        return age, gender
