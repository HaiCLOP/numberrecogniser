import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset

class MNISTDataset(Dataset):
    """
    Custom Dataset Class to handle MNIST CSV data.
    """
    def __init__(self, csv_file):
        # Load the data using Pandas
        print(f"Loading {csv_file}...")
        self.data = pd.read_csv(csv_file)
        
        # In MNIST CSV, the first column is the label (0-9)
        # The rest of the 784 columns are pixel values
        self.labels = self.data.iloc[:, 0].values
        self.pixels = self.data.iloc[:, 1:].values
        
        # Normalize pixels to be between 0 and 1
        self.pixels = self.pixels / 255.0
        
        # Reshape to (Batch Size, 1 Channel, 28 Height, 28 Width)
        self.pixels = self.pixels.reshape(-1, 1, 28, 28).astype(np.float32)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # Convert numpy arrays to PyTorch Tensors
        image = torch.tensor(self.pixels[idx])
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return image, label