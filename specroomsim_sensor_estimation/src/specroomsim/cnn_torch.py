
import torch, torch.nn as nn

class SpecRoomCNN(nn.Module):
    """Fisheye HDR -> log melanopic EDI.

    Design notes that matter physically:
      * inputs are log1p-compressed, because eye-level radiance spans five
        decades and a linear-domain network spends all its capacity on the
        solar disc;
      * a fixed cosine-weight channel is concatenated to the input so the
        network does not have to learn the projection geometry;
      * the head predicts log melanopic EDI *and* log photopic illuminance;
        the auxiliary photopic task is easy and regularises the hard one;
      * a final scalar branch accepts the same design parameters used by the
        ScalarSurrogate, so the CNN can be run with or without them.
    """

    def __init__(self, in_channels=3, n_scalar=0, width=32):
        super().__init__()
        c = in_channels + 1  # + cosine weight map
        def block(i, o, s=2):
            return nn.Sequential(nn.Conv2d(i, o, 3, stride=s, padding=1),
                                 nn.GroupNorm(8, o), nn.SiLU())
        self.stem = nn.Sequential(block(c, width, 1), block(width, width))
        self.body = nn.Sequential(block(width, 2 * width),
                                  block(2 * width, 4 * width),
                                  block(4 * width, 4 * width))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.scalar = (nn.Sequential(nn.Linear(n_scalar, 64), nn.SiLU())
                       if n_scalar else None)
        head_in = 4 * width + (64 if n_scalar else 0)
        self.head = nn.Sequential(nn.Linear(head_in, 128), nn.SiLU(),
                                  nn.Linear(128, 2))

    def forward(self, img, cos_map, scalars=None):
        x = torch.log1p(img.clamp(min=0))
        x = torch.cat([x, cos_map.expand(x.shape[0], 1, -1, -1)], 1)
        x = self.pool(self.body(self.stem(x))).flatten(1)
        if self.scalar is not None and scalars is not None:
            x = torch.cat([x, self.scalar(scalars)], 1)
        return self.head(x)  # [:, 0] log mEDI, [:, 1] log Ev
