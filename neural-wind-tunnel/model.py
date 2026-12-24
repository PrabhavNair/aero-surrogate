"""The surrogate model: a small neural network that predicts an airfoil's
lift and drag coefficients directly from its shape parameters and angle
of attack - no XFoil solve required at prediction time.

Architecture: a plain "MLP" (multi-layer perceptron) - just a stack of
Linear (weighted-sum) layers with ReLU activations in between, exactly
the "neuron" building block described conceptually before this file was
written. Nothing fancier is needed here: our input is only 4 plain
numbers, not an image or a sentence, so a small stack of these layers is
already more than expressive enough.
"""

import torch
import torch.nn as nn

# Inputs: m (camber), p (camber location), t (thickness), alpha (angle of
# attack). Reynolds number isn't included yet since our current dataset
# holds it fixed at one value - see the note in build_dataset.py.
INPUT_FEATURES = ["m", "p", "t", "alpha"]

# Outputs: lift coefficient and drag coefficient. (cm - pitching moment -
# is in the dataset too but left out of the model for now to keep the
# first version focused; adding a 3rd output later is a one-line change.)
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
    # Sanity check: does data actually flow through this shape correctly?
    # We haven't trained anything yet - the weights are still random, so
    # the numbers coming out are meaningless. This just proves the plumbing
    # works: 4 numbers in, 2 numbers out, no shape errors.
    model = SurrogateModel()
    print(model)

    fake_batch = torch.rand(5, len(INPUT_FEATURES))  # 5 fake examples
    prediction = model(fake_batch)
    print("\nInput shape:", fake_batch.shape)
    print("Output shape:", prediction.shape)
    print("Output (untrained, meaningless numbers):\n", prediction)
