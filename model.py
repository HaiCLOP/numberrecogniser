import torch.nn as nn

class DigitCNN(nn.Module):
    """
    A Convolutional Neural Network (CNN) optimized for Digit Recognition.
    """
    def __init__(self):
        super(DigitCNN, self).__init__()
        
        # Feature Extraction Block (The "Eyes")
        self.features = nn.Sequential(
            # Layer 1
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), 
            
            # Layer 2
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2) 
        )
        
        # Classification Block (The "Decision Maker")
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128), 
            nn.ReLU(),
            nn.Dropout(0.3), 
            nn.Linear(128, 10) 
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x