import torch
import torch.nn as nn

class CNN(nn.Module):

    def __init__(self, channels, dropout=0.3):
        super().__init__()

        c1, c2, c3 = channels

        self.features = nn.Sequential(
            # First convolutional block
            nn.Conv2d(1, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Second convolutional block
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Third convolutional block
            nn.Conv2d(c2, c3, kernel_size=3, padding=1),
            nn.BatchNorm2d(c3),
            nn.ReLU()
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c3 * 7 * 7, c3),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(c3, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

def create_models():
    teacher = CNN(channels=(32, 64, 128))

    student_small = CNN(channels=(16, 32, 64))
    student_tiny = CNN(channels=(8, 16, 32))
    student_micro = CNN(channels=(4, 8, 16))

    return {
        "teacher": teacher,
        "student_small": student_small,
        "student_tiny": student_tiny,
        "student_micro": student_micro
    }