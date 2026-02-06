import torch
import torch.nn as nn
import torch.nn.functional as F
import config

class FlyingObjectCNN(nn.Module):
    def __init__(self, embedding_dim=config.EMBEDDING_DIM, dropout_rate=0.5, num_filters_list=[32, 64, 128, 256], fc1_size=512):
        super(FlyingObjectCNN, self).__init__()
        
        # Convolutional layers
        self.conv_layers = nn.ModuleList()
        self.bn_layers = nn.ModuleList()
        
        in_channels = 3
        for out_channels in num_filters_list:
            self.conv_layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))
            self.bn_layers.append(nn.BatchNorm2d(out_channels))
            in_channels = out_channels
        
        self.num_layers = len(num_filters_list)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(dropout_rate)
        
        # Calculate the size of the flattened features
        # Input size is 128x128. Each pool divides spatial dim by 2.
        # Final dim = 128 / (2 ^ num_layers)
        final_spatial_dim = 128 // (2 ** self.num_layers)
        self.flatten_size = num_filters_list[-1] * final_spatial_dim * final_spatial_dim
        
        # Fully connected layers for embedding
        self.fc1 = nn.Linear(self.flatten_size, fc1_size)
        self.fc2 = nn.Linear(fc1_size, embedding_dim)

    def forward(self, x):
        for i in range(self.num_layers):
            x = self.pool(F.relu(self.bn_layers[i](self.conv_layers[i](x))))
        
        # Flatten
        x = x.view(-1, self.flatten_size)
        
        # Dense layers
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        
        # L2 Normalization (crucial for triplet loss)
        x = F.normalize(x, p=2, dim=1)
        
        return x

def get_model(dropout_rate=0.5, num_filters_list=[32, 64, 128, 256], fc1_size=512):
    return FlyingObjectCNN(
        dropout_rate=dropout_rate, 
        num_filters_list=num_filters_list, 
        fc1_size=fc1_size
    )
