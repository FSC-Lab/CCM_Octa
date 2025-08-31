import torch

checkpoint = torch.load('log_OCTA_state_reversed/model_best.pth.tar', map_location='cpu')
print("Epoch saved in checkpoint:", checkpoint['epoch'])
print("Best accuracy in checkpoint:", checkpoint['precs'])