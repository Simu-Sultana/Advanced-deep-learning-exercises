import torch
import torch.nn as nn


class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class ShallowCNN(nn.Module): # This is the energy function / classifier
    def __init__(self, hidden_features=32, num_classes=42, **kwargs):
        super().__init__()
        c_hid1 = hidden_features
        c_hid2 = hidden_features * 2
        c_hid3 = hidden_features * 4

        self.cnn_layers = nn.Sequential(
            nn.Conv2d(1, c_hid1, kernel_size=5, stride=2, padding=4),
            Swish(),
            nn.Conv2d(c_hid1, c_hid2, kernel_size=3, stride=2, padding=1),
            Swish(),
            nn.Conv2d(c_hid2, c_hid3, kernel_size=3, stride=2, padding=1),
            Swish(),
            nn.Conv2d(c_hid3, c_hid3, kernel_size=3, stride=2, padding=1),
            Swish(),
            nn.Conv2d(c_hid3, c_hid3, kernel_size=3, stride=2, padding=1),
            Swish(),
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c_hid3, num_classes)
        )

    def get_logits(self, x): # produces logits for classification
        # TODO (3.2): Implement classification procedure that outputs the logits across the classes
        #  Consider using F.adaptive_avg_pool2d to convert between the 2D features and a linear representation.
        features = self.cnn_layers(x) # (B, C, H, W), extract features using CNN layers
        pooled = torch.nn.functional.adaptive_avg_pool2d(features, (1, 1)) # (B, C, 1, 1), average over H and W for each channel
        logits = self.fc_layers(pooled) # (B, num_classes), returns logits per class, here 42 values are returned
        return logits
    
    def forward(self, x, y=None) -> torch.Tensor: # converts the logits to energy scores
        # TODO (3.2): Implement forward function for (1) Unconditional JEM (EBM), (2) Conditional JEM.
        #  (You can also reuse your implementation of 'self.get_logits(x)' if this helps you.)
        logits = self.get_logits(x)
        if y is None: # here the energy of the image does not depend on the class label
            # Unconditional JEM (EBM), one scaler energy score per image, exp -> sum -> log
            energy = torch.logsumexp(logits, dim=1) # (B,), log-sum-exp over classes to get energy score
        else:
            # Conditional JEM, class-conditional energy score, in JEM: class logits are energies 
            energy = torch.gather(logits, 1, y.unsqueeze(1)).squeeze(1) # (B,), select logits corresponding to true class labels
            # energy = torch.gather(logits, 1, y.unsqueeze(1))
            # gather(input, dim, index) -> For each element in index, pick a value from input along dimension dim - “For each sample i, pick the logit at column y[i].”
        return energy
        