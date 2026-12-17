"""Forward model: measured pixel at r samples the shared specimen at r + u(r)."""
import math
import torch
from torch import nn
from .shared_row import SharedRowINR


class JointSpecimen(nn.Module):
    def __init__(self, frames, rows, width=128, depth=3):
        super().__init__()
        self.frames = frames
        self.motion = SharedRowINR(2*frames, rows)
        self.first = nn.Linear(2, width)
        self.hidden = nn.ModuleList(nn.Linear(width,width) for _ in range(depth-1))
        self.output = nn.Linear(width, 1)
        with torch.no_grad():
            self.first.weight.normal_(0, 180)
            self.first.bias.uniform_(-math.pi,math.pi)

    def specimen(self, xy):
        z = torch.sin(self.first(xy/500))
        for layer in self.hidden:
            z = torch.sin(2*layer(z))
        return self.output(z).squeeze(-1)

    def components(self):
        result = []
        for value in self.motion():
            v = value.reshape(2,self.frames,-1)
            result.append(v-v.mean(1,keepdim=True))
        return result

    def forward(self, frame, y, x):
        field = sum(self.components())
        xy = torch.stack((x,y),1) + field[:,frame,y].T
        return self.specimen(xy), field
