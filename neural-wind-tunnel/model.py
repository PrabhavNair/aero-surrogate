"""Small MLP that predicts CL and CD from airfoil shape and angle of attack."""

import torch
import torch.nn as nn

# Reynolds number is left out because the dataset holds it fixed.
INPUT_FEATURES = ["m", "p", "t", "alpha"]

# cm is in the dataset but left out to keep the first version focused.
OUTPUT_TARGETS = ["cl", "cd"]


class SurrogateModel(nn.Module):
    def __init__(self, hidden_size: int = 64):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(len(INPUT_FEATURES), hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, len(OUTPUT_TARGETS)),
        )

    def forward(self, x):
        return self.layers(x)


if __name__ == "__main__":
    # Shape check only: the model is untrained, so the values are meaningless.
    model = SurrogateModel()
    print(model)

    fake_batch = torch.rand(5, len(INPUT_FEATURES))
    prediction = model(fake_batch)
    print("\nInput shape:", fake_batch.shape)
    print("Output shape:", prediction.shape)
    print("Output (untrained, meaningless numbers):\n", prediction)
