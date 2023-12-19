#-------------------------------------------------------------------------------------
# tensor math and signal prediction calculation for QTIp_MLP
#-------------------------------------------------------------------------------------
# imports
import numpy as np
import torch

torch.set_default_dtype(torch.float64)
#-------------------------------------------------------------------------------------
# calculate diffusion weighted signal (2nd order cumulant expansion):
#  idea: calc signal twice, each time detach either d, or c
# calc signal as weighted sum of both contr., emphazising c, into loss_fn
def dw_signal(qti_params, btens, detach_d = False, detach_c = False, log_S=False):

    S_0 = qti_params[:, 0]
    btens_2 = convert_1x6_to_1x21_3D(btens)
    # btens_2.requires_grad = False
    L = pred_1x6_to_3x3(qti_params)
    gamma = convert_1x21_to_6x6(qti_params)

    if detach_d:
        d = convert_3x3_to_1x6(rev_cholesky_factorization(L)).detach()
        c = convert_6x6_to_1x21(rev_cholesky_factorization(gamma))
    elif detach_c:
        d = convert_3x3_to_1x6(rev_cholesky_factorization(L))
        c = convert_6x6_to_1x21(rev_cholesky_factorization(gamma)).detach()
    else:
        d = convert_3x3_to_1x6(rev_cholesky_factorization(L))
        c = convert_6x6_to_1x21(rev_cholesky_factorization(gamma))


    logS = (-1 * voigt_inner_product(btens, d[:, None, :]) + 0.5 * voigt_inner_product(btens_2, c[:, None, :]))
   
    if log_S:
        return torch.log(S_0[:, None]) + logS
    else:
        pred_Signal = torch.exp(logS)
        return S_0[:, None]*pred_Signal
    
'''    
def dw_signal(qti_params, btens, log_S=False):

    S_0 = qti_params[:, 0]
    btens_2 = convert_1x6_to_1x21_3D(btens)
    # btens_2.requires_grad = False
    L = pred_1x6_to_3x3(qti_params)
    gamma = pred_1x21_to_6x6(qti_params)
    d = convert_3x3_to_1x6(rev_cholesky_factorization(L)) # .detach()
    c = convert_6x6_to_1x21(rev_cholesky_factorization(gamma))


    logS = (-voigt_inner_product(btens, d[:, None, :])+ 0.5 * voigt_inner_product(btens_2, c[:, None, :]))
   
    if log_S:
        return torch.log(S_0[:, None]) + logS
    else:
        pred_Signal = torch.exp(logS)
        return S_0[:, None]*pred_Signal
'''

#-------------------------------------------------------------------------------------
# calculate qti model parameter vector from QTIp_MLP output
def params_from_pred(pred):

    S_0 = pred[:, 0]
    L = pred_1x6_to_3x3(pred)
    gamma = convert_1x21_to_6x6(pred)
    d = convert_3x3_to_1x6(rev_cholesky_factorization(L))
    c = convert_6x6_to_1x21(rev_cholesky_factorization(gamma))

    return torch.cat((S_0[:, None], d, c), dim=-1)

#-------------------------------------------------------------------------------------
# 'reverse cholesky factorization'
def rev_cholesky_factorization(P):
    # we build lower traingular matrix here, so transposed goes 2nd
    return torch.matmul(P, P.permute((0,2,1)))

#-------------------------------------------------------------------------------------
# helper function: convert 1x6_to_3x3 (3D) (arbitrary order! not Voigt):
def pred_1x6_to_3x3(pred):
    f = 1/np.sqrt(2)
    L = torch.zeros(pred.size()[0], 3, 3)
    for i in range(3):
        L[:,i,i] = pred[:, 1+i]
    # L[:,0,0] = pred[:, 1]; L[:,1,1] = pred[:, 2]; L[:,2,2] = pred[:, 3]
    L[:,1,0] = f * pred[:, 4]; L[:,2,0] = f * pred[:, 5]; L[:,2,1] = f * pred[:, 6]
    return L

#-------------------------------------------------------------------------------------
# helper function: convert prediction 1x21_to_6x6 (3D) (arbitrary order! not Voigt):
# order should not matter, as long as correct assignment after reverse cholesky
def pred_1x21_to_6x6(pred):
    gamma = torch.zeros(pred.size()[0], 6, 6)
    # fill diagonal
    for i in range(6):
        gamma[:,i,i] = pred[:, 7+i]
    # fill off-diagonal
    for i in range(5):
        gamma[:,i+1,0] = pred[:, 13 + i]
    for i in range(4):
        gamma[:,i+2,1] = pred[:, 18 + i]
    for i in range(3):
        gamma[:,i+3,2] = pred[:, 22 + i]
    for i in range(2):
        gamma[:,i+4,3] = pred[:, 25 + i]
    gamma[:,5,4] = pred[:, 27]
    return gamma

def convert_1x21_to_6x6(in_tensor):
    """
    Converts a tensor from a 1x21 to a 6x6 representation.

    Parameters:
    in_tensor (torch.Tensor): A tensor with 21 entries.

    Returns:
    torch.Tensor: A 6x6 matrix filled with elements from in_tensor.
    """
    pred = in_tensor[:, 7:]
    if pred.size(-1) != 21:
        raise Exception("Input tensor must have 21 entries.")

    f = 1 / np.sqrt(2)

    out = torch.zeros(pred.size(0), 6, 6)
    out[:,0,0] = pred[:,0]
    out[:,1,:2] = torch.stack((f*pred[:,3], pred[:,1]), axis=-1)
    out[:,2,:3] = torch.stack((f*pred[:,4], f*pred[:,5], pred[:,2]), axis=-1)
    out[:,3,:4] = torch.stack((f*pred[:,9], f*pred[:,11], f*pred[:,8], pred[:,15]), axis=-1)
    out[:,4,:5] = torch.stack((f*pred[:,10], f*pred[:,7], f*pred[:,13], f*pred[:,18], pred[:,16]), axis=-1)
    out[:,5,:6] = torch.stack((f*pred[:,6], f*pred[:,12], f*pred[:,14], f*pred[:,19], f*pred[:,20], pred[:,17]), axis=-1)
    '''
        out = torch.zeros(pred.size(0), 6, 6)
        out[:,0,:] = torch.tensor([pred[:,0], f*pred[:,3], f*pred[:,4], f*pred[:,9], f*pred[:,10], f*pred[:,6]])
        out[:,1,:] = torch.tensor([f*pred[:,3], pred[:,1], f*pred[:,5], f*pred[:,11], f*pred[:,7], f*pred[:,12]])
        out[:,2,:] = torch.tensor([f*pred[:,4], f*pred[:,5], pred[:,2], f*pred[:,8], f*pred[:,13], f*pred[:,14]])
        out[:,3,:] = torch.tensor([f*pred[:,9], f*pred[:,11], f*pred[:,8], pred[:,15], f*pred[:,18], f*pred[:,19]])
        out[:,4,:] = torch.tensor([f*pred[:,10], f*pred[:,7], f*pred[:,13], f*pred[:,18], pred[:,16], f*pred[:,20]])
        out[:,5,:] = torch.tensor([f*pred[:,6], f*pred[:,12], f*pred[:,14], f*pred[:,19], f*pred[:,20], pred[:,17]])
    '''
    return out

# #-------------------------------------------------------------------------------------
# # helper function: convert prediction 1x21_to_6x6 (3D) (Voigt order):
# def pred_1x21_to_6x6(pred):
#     if pred.size()[0] < 28:
#         raise Exception("Input tensor must have 28 entries.")

#     gamma = torch.zeros(pred.size(0), 6, 6)
#     # fill diagonal
#     for i in range(3):
#         gamma[:,i,i] = torch.sqrt(2) * pred[:, 7+i]
#     for i in range(3):
#         gamma[:,3+i,3+i] = torch.sqrt(2) * pred[:, 22+i]
#     # fill off-diagonal
#     gamma[:,1,0] = pred[:,10]; gamma[:,2,0] = pred[:,11]; gamma[:,3,0] = pred[:,16]; gamma[:,4,0] = pred[:,17]; gamma[:,5,0] = pred[:,13]
#     gamma[:,2,1] = pred[:,12]; gamma[:,3,1] = pred[:,18]; gamma[:,4,1] = pred[:,14]; gamma[:,5,1] = pred[:,19]
#     gamma[:,3,2] = pred[:,15]; gamma[:,4,2] = pred[:,20]; gamma[:,5,2] = pred[:,21]
#     gamma[:,4,3] = pred[:,25]; gamma[:,5,3] = pred[:,26]
#     gamma[:,5,4] = pred[:,27]

#     return gamma

#-------------------------------------------------------------------------------------
# helper function: convert_3x3_to_1x6 (3D) (Voigt):
def convert_3x3_to_1x6(D):
    if not D.size()[1:] == (3,3):
        raise Exception("Tensor has wrong shape for Voigt notation.")
    f = np.sqrt(2)
    xx = D[:,0,0]; yy = D[:,1,1]; zz = D[:,2,2]
    xy = f * D[:,0,1]; xz = f * D[:,0,2]; yz = f *  D[:,1,2]
    return torch.stack((xx, yy, zz, xy, xz, yz), axis=-1)

#-------------------------------------------------------------------------------------
# helper function: convert_3x3_to_1x6 (3D) (Voigt):
def convert_6x6_to_1x21(C):
    if not C.size()[1:] == (6,6):
        raise Exception("Tensor has wrong shape for Voigt notation.")
    f = np.sqrt(2)

    xxxx = C[:,0,0]; yyyy = C[:,1,1]; zzzz = C[:,2,2]

    xxyy = f * C[:,0,1]; xxzz = f * C[:,0,2]; yyzz = f * C[:,1,2]

    xxyz = f * C[:,0,5]; yyxz = f * C[:,1,4]; zzxy = f * C[:,2,3]
    xxxy = f * C[:,0,3]; xxxz = f * C[:,0,4]; yyxy = f * C[:,1,3]
    yyyz = f * C[:,1,5]; zzxz = f * C[:,2,4]; zzyz = f * C[:,2,5]

    xyxy = C[:,3,3]; xzxz = C[:,4,4]; yzyz = C[:,5,5]

    xyxz = f * C[:,3,4]; xyyz = f * C[:,3,5]; xzyz = f * C[:,4,5]
    
    return torch.stack((xxxx, yyyy, zzzz, xxyy, xxzz, yyzz, xxyz, yyxz,\
                     zzxy, xxxy, xxxz, yyxy, yyyz, zzxz, zzyz, xyxy,\
                        xzxz, yzyz, xyxz, xyyz, xzyz), axis=-1)

#-------------------------------------------------------------------------------------
# helper function: outer product on Voigt tensor (2D):
def convert_1x6_to_1x21(n2):
    xx = n2[:, 0]
    yy = n2[:, 1]
    zz = n2[:, 2]
    xy = n2[:, 3]
    xz = n2[:, 4]
    yz = n2[:, 5]

    t = np.zeros((len(n2), 21))

    t[:, 0:3] = np.sqrt(1) * np.column_stack((xx * xx, yy * yy, zz * zz))
    t[:, 3:6] = np.sqrt(2) * np.column_stack((xx * yy, xx * zz, yy * zz))
    t[:, 6:9] = np.sqrt(2) * np.column_stack((xx * yz, yy * xz, zz * xy))
    t[:, 9:11] = np.sqrt(2) * np.column_stack((xx * xy, xx * xz))
    t[:, 11:13] = np.sqrt(2) * np.column_stack((yy * xy, yy * yz))
    t[:, 13:15] = np.sqrt(2) * np.column_stack((zz * xz, zz * yz))
    t[:, 15:18] = np.sqrt(1) * np.column_stack((xy * xy, xz * xz, yz * yz))
    t[:, 18:21] = np.sqrt(2) * np.column_stack((xy * xz, xy * yz, xz * yz))

    return t

#-------------------------------------------------------------------------------------
# helper function: outer product on Voigt tensor, but vectorized for 3D input:
def convert_1x6_to_1x21_3D(n2):

    n2_shape = n2.size()
    if n2_shape[-1] != 6:
        raise Exception("Voigt notation tensor has wrong shape along dimension 2.")
    elif len(n2_shape) == 2:
        n2 = n2[None, :]
        n2_shape = n2.size()
    elif len(n2_shape) == 1:
        n2 = n2[None, None, :]
        n2_shape = n2.size()
    elif len(n2_shape) > 3:
        raise Exception("Voigt notation tensor has number of dimensions > 3")

    xx = n2[:, :, 0]
    yy = n2[:, :, 1]
    zz = n2[:, :, 2]
    xy = n2[:, :, 3]
    xz = n2[:, :, 4]
    yz = n2[:, :, 5]
    t = torch.zeros(n2_shape[0], n2_shape[1], 21)

    # hier war ein Fehler!!!
    t[:, :, 0:3] = np.sqrt(1) * torch.stack((xx * xx, yy * yy, zz * zz), axis=-1)
    t[:, :, 3:6] = np.sqrt(2) * torch.stack((xx * yy, xx * zz, yy * zz), axis=-1)
    t[:, :, 6:9] = np.sqrt(2) *  torch.stack((xx * yz, yy * xz, zz * yz), axis=-1)
    t[:, :, 9:11] = np.sqrt(2) * torch.stack((xx * xy, xx * xz), axis=-1)
    t[:, :, 11:13] = np.sqrt(2) * torch.stack((yy * xy, yy * yz), axis=-1)
    t[:, :, 13:15] = np.sqrt(2) * torch.stack((zz * xz, zz * yz), axis=-1)
    t[:, :, 15:18] = np.sqrt(1) * torch.stack((xy * xy, xz * xz, yz * yz), axis=-1)
    t[:, :, 18:21] = np.sqrt(2) * torch.stack((xy * xz, xy * yz, xz * yz), axis=-1)

    return torch.squeeze(t)

#-------------------------------------------------------------------------------------
# helper function: NOT TESTED!
def tm_6x6_to_1x21(a):
    t = torch.tensor(a)
    if not t.size() == (6, 6):
        raise Exception("Tensor has wrong dimensions.")

    t1 = np.sqrt(1) * torch.tensor([t[0, 0], t[1, 1], t[2, 2]])
    t2 = np.sqrt(2) * torch.tensor([t[0, 1], t[0, 2], t[1, 2]])
    t3 = np.sqrt(2) * torch.tensor([t[0, 5], t[4, 1], t[3, 2]])  # xxyz, yyxz, zzxy
    t4 = np.sqrt(2) * torch.tensor([t[0, 3], t[0, 4], t[1, 3]])
    t5 = np.sqrt(2) * torch.tensor([t[1, 5], t[2, 4], t[2, 5]])
    t6 = np.sqrt(1) * torch.tensor([t[3, 3], t[4, 4], t[5, 5]])
    t7 = np.sqrt(2) * torch.tensor([t[3, 4], t[3, 5], t[4, 5]])

    t = torch.cat((t1, t2, t3, t4, t5, t6, t7))

    return t

#-------------------------------------------------------------------------------------
# inner product for Voigt notation tensors
def voigt_inner_product(a,b):
    return torch.sum(a*b, axis = -1)

# #-------------------------------------------------------------------------------------
# # outer product for Voigt notation tensors
# def voigt_outer_product(a,b):
#     return np.outer(a,b)