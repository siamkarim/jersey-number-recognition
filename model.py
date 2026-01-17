"""
Lightweight Temporal Model for Jersey Number Recognition
Uses a CNN backbone + GRU for temporal modeling + dual digit classification heads
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LightweightCNN(nn.Module):
    """
    Lightweight CNN backbone for feature extraction from individual frames.
    Designed to be parameter-efficient while maintaining good feature extraction.
    """
    def __init__(self, feature_dim=128):
        super(LightweightCNN, self).__init__()
        
        # Convolutional layers with batch normalization
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        
        # Adaptive pooling to handle variable input sizes
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
        
        # Feature projection
        self.fc = nn.Linear(256 * 4 * 4, feature_dim)
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (B, C, H, W)
        Returns:
            features: Tensor of shape (B, feature_dim)
        """
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        
        x = self.adaptive_pool(x)
        x = x.view(x.size(0), -1)
        
        x = self.dropout(F.relu(self.fc(x)))
        
        return x


class TemporalJerseyNumberModel(nn.Module):
    """
    Complete model for temporal jersey number recognition.
    
    Architecture:
        1. CNN backbone extracts features from each frame
        2. GRU processes the temporal sequence
        3. Two classification heads predict tens and units digits
    """
    def __init__(self, feature_dim=128, hidden_dim=128, num_layers=2, num_digits=10):
        super(TemporalJerseyNumberModel, self).__init__()
        
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        
        # CNN backbone for feature extraction
        self.cnn = LightweightCNN(feature_dim=feature_dim)
        
        # GRU for temporal modeling
        self.gru = nn.GRU(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0
        )
        
        # Classification heads for tens and units digits
        self.tens_classifier = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_digits)
        )
        
        self.units_classifier = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_digits)
        )
    
    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (B, T, C, H, W)
               B = batch size, T = sequence length, C = channels, H = height, W = width
        
        Returns:
            tens_logits: Tensor of shape (B, 10) for tens digit classification
            units_logits: Tensor of shape (B, 10) for units digit classification
        """
        batch_size, seq_len, c, h, w = x.size()
        
        # Extract features from each frame
        # Reshape to (B*T, C, H, W) for CNN processing
        x = x.view(batch_size * seq_len, c, h, w)
        features = self.cnn(x)  # (B*T, feature_dim)
        
        # Reshape back to (B, T, feature_dim) for GRU
        features = features.view(batch_size, seq_len, self.feature_dim)
        
        # Process temporal sequence with GRU
        gru_out, _ = self.gru(features)  # (B, T, hidden_dim)
        
        # Use the last time step's output for classification
        final_features = gru_out[:, -1, :]  # (B, hidden_dim)
        
        # Classify tens and units digits
        tens_logits = self.tens_classifier(final_features)
        units_logits = self.units_classifier(final_features)
        
        return tens_logits, units_logits
    
    def predict(self, x):
        """
        Make predictions and return jersey numbers
        
        Args:
            x: Input tensor of shape (B, T, C, H, W)
        
        Returns:
            jersey_numbers: List of predicted jersey numbers (0-99)
            tens_preds: Predicted tens digits
            units_preds: Predicted units digits
        """
        self.eval()
        with torch.no_grad():
            tens_logits, units_logits = self.forward(x)
            
            tens_preds = torch.argmax(tens_logits, dim=1)
            units_preds = torch.argmax(units_logits, dim=1)
            
            jersey_numbers = tens_preds * 10 + units_preds
            
        return jersey_numbers.cpu().numpy(), tens_preds.cpu().numpy(), units_preds.cpu().numpy()


class SingleFrameModel(nn.Module):
    """
    Baseline model that uses only a single frame (no temporal modeling).
    Used for comparison to demonstrate the benefit of temporal modeling.
    """
    def __init__(self, feature_dim=128, num_digits=10):
        super(SingleFrameModel, self).__init__()
        
        self.cnn = LightweightCNN(feature_dim=feature_dim)
        
        self.tens_classifier = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_digits)
        )
        
        self.units_classifier = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_digits)
        )
    
    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (B, C, H, W) - single frame
        
        Returns:
            tens_logits, units_logits
        """
        features = self.cnn(x)
        tens_logits = self.tens_classifier(features)
        units_logits = self.units_classifier(features)
        
        return tens_logits, units_logits


if __name__ == '__main__':
    # Test the model
    from utils import count_parameters
    
    # Test temporal model
    model = TemporalJerseyNumberModel(feature_dim=128, hidden_dim=128, num_layers=2)
    print(f"Temporal Model Parameters: {count_parameters(model):,}")
    
    # Test forward pass
    batch_size = 4
    seq_len = 8
    dummy_input = torch.randn(batch_size, seq_len, 3, 112, 112)
    
    tens_logits, units_logits = model(dummy_input)
    print(f"Tens logits shape: {tens_logits.shape}")
    print(f"Units logits shape: {units_logits.shape}")
    
    # Test prediction
    jersey_numbers, tens, units = model.predict(dummy_input)
    print(f"Predicted jersey numbers: {jersey_numbers}")
    
    # Test single frame model
    single_model = SingleFrameModel(feature_dim=128)
    print(f"\nSingle Frame Model Parameters: {count_parameters(single_model):,}")
