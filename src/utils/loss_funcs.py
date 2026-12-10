import torch
import torch.nn.functional as torch_functional
import torch.nn as nn

import segmentation_models_pytorch as smp

def dice_loss_from_logits_multiclass(logits, targets):
    dice = smp.losses.DiceLoss(mode='multiclass', from_logits=True,ignore_index=255)(logits,targets)
    return dice


def dice_loss_from_logits_binary(logits, targets):
    dice = smp.losses.DiceLoss(mode='binary', from_logits=True,ignore_index=255)(logits,targets)
    return dice

def combined_multiclass_loss(logits, targets, dice_weight=0.5, ce_weight=0.5):
    dice = dice_loss_from_logits_multiclass(logits, targets)
    if targets.ndim == 4 and targets.shape[1] == 1:
        targets = targets.squeeze(1)
    
    targets = targets.long()
    ce = torch_functional.cross_entropy(logits, targets,ignore_index=255)
    
    return dice_weight * dice + ce_weight * ce

def combined_binary_loss(logits, targets, dice_weight=0.5, ce_weight=0.5):
    dice = dice_loss_from_logits_binary(logits, targets)
    ce = smp.losses.SoftBCEWithLogitsLoss(ignore_index=255)(logits,targets)
    return dice_weight * dice + ce_weight * ce

class DiceBCELossModule(nn.Module):
    def __init__(self, dice_weight: float = 0.5, ce_weight: float = 0.5, smooth: float = 1e-6):
        super().__init__()

        self.dice_weight = dice_weight
        self.bce_weight = ce_weight
        self.smooth = smooth
        self.ce = nn.CrossEntropyLoss(ignore_index=255)

    def forward(self, logits, targets):
        targets = targets.squeeze(1).long()
        ce_loss = self.ce(logits, targets)

        dice_loss = dice_loss_from_logits_multiclass(logits,targets,self.smooth)

        total_loss = self.dice_weight * dice_loss + self.bce_weight * ce_loss

        return total_loss

class DiceCELossModule(nn.Module):
    def __init__(self, dice_weight: float = 0.5, ce_weight: float = 0.5, smooth: float = 1e-6):
        super().__init__()

        self.dice_weight = dice_weight
        self.bce_weight = ce_weight
        self.smooth = smooth
        self.ce = nn.CrossEntropyLoss(ignore_index=255)

    def forward(self, logits, targets):
        targets = targets.squeeze(1).long()
        ce_loss = self.ce(logits, targets)

        dice_loss = dice_loss_from_logits_multiclass(logits,targets,self.smooth)

        total_loss = self.dice_weight * dice_loss + self.bce_weight * ce_loss

        return total_loss