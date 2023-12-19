import torch.nn as nn
from torch.nn import L1Loss
from QTIp_tensor_math import *

class dw_signal_l1_loss(nn.Module):
    def __init__(self):
        super(dw_signal_l1_loss, self).__init__()

    def forward(self, X, btens, pred):

        l1loss = L1Loss()
        S_0 = pred[:, 0]
        btens_2 = convert_1x6_to_1x21_3D(btens)
        L = pred_1x6_to_3x3(pred)
        gamma = convert_1x21_to_6x6(pred)
        d = convert_3x3_to_1x6(rev_cholesky_factorization(L))
        c = convert_6x6_to_1x21(rev_cholesky_factorization(gamma))

        logS = (-voigt_inner_product(btens, d[:, None, :])+ 0.5 * voigt_inner_product(btens_2, c[:, None, :]))
        pred_Signal = S_0[:, None]*torch.exp(logS)

        return l1loss(pred_Signal, X)
        # return torch.mean(torch.abs(torch.sub(pred_Signal, X))) # no difference detected