"""FBRT-YOLO modules (Xiao et al., AAAI 2025, arXiv 2504.20670), ported verbatim from the official code
github.com/galaxy-oss/FCM (ultralytics/nn/modules/conv.py) for retraining under this paper's protocol.
Only the imports changed; class bodies and channel arithmetic are unchanged. Pzconv is the paper's MKP unit."""
import torch
import torch.nn as nn

from .conv import Conv

__all__ = ("FCM", "FCM_1", "FCM_2", "FCM_3", "Pzconv", "Down")


class Channel(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = self.dconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)
        self.Apt = nn.AdaptiveAvgPool2d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.Apt(self.dwconv(x)))


class Spatial(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, 1, 1, 1)
        self.bn = nn.BatchNorm2d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.bn(self.conv1(x)))


class _FCMBase(nn.Module):
    """FCM_3 / FCM_2 split 3/4 to the conv path and 1/4 to the 1x1 path; FCM_1 / FCM split the other way; FCM adds conv3."""

    big_first, tail = True, False

    def __init__(self, dim, dim_out):
        super().__init__()
        a = dim - dim // 4 if self.big_first else dim // 4  # channels of the 3x3 path
        self.one, self.two = a, dim - a
        self.conv1 = Conv(a, a, 3, 1, 1)
        self.conv12 = Conv(a, a, 3, 1, 1)
        self.conv123 = Conv(a, dim, 1, 1)
        self.conv2 = Conv(dim - a, dim, 1, 1)
        if self.tail:
            self.conv3 = Conv(dim, dim, 1, 1)
        self.spatial = Spatial(dim)
        self.channel = Channel(dim)

    def forward(self, x):
        x1, x2 = torch.split(x, [self.one, self.two], dim=1)
        x3 = self.conv123(self.conv12(self.conv1(x1)))
        x4 = self.conv2(x2)
        x5 = self.spatial(x4) * x3 + self.channel(x3) * x4
        return self.conv3(x5) if self.tail else x5


class FCM_3(_FCMBase):
    big_first, tail = True, False


class FCM_2(_FCMBase):
    big_first, tail = True, False


class FCM_1(_FCMBase):
    big_first, tail = False, False


class FCM(_FCMBase):
    big_first, tail = False, True


class Pzconv(nn.Module):
    """MKP: depthwise 3x3 -> 1x1 -> depthwise 5x5 -> 1x1 -> depthwise 7x7, plus the input."""

    def __init__(self, dim, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)
        self.conv2 = Conv(dim, dim, k=1, s=1)
        self.conv3 = nn.Conv2d(dim, dim, 5, 1, 2, groups=dim)
        self.conv4 = Conv(dim, dim, 1, 1)
        self.conv5 = nn.Conv2d(dim, dim, 7, 1, 3, groups=dim)

    def forward(self, x):
        return self.conv5(self.conv4(self.conv3(self.conv2(self.conv1(x))))) + x


class Down(nn.Module):
    def __init__(self, dim, dim_out):
        super().__init__()
        self.conv2 = Conv(dim, dim, 3, 2, 1, g=dim // 2, act=False)
        self.conv4 = Conv(dim, dim_out, 1, 1)

    def forward(self, x):
        return self.conv4(self.conv2(x))
