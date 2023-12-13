
#-------------------------------------------------------------------------------------
# main script for predicting with QTIp_MLP
#-------------------------------------------------------------------------------------
# imports
import torch
from torch import nn

import nibabel as nib
import numpy as np
import scipy.io as sio

from os.path import split, join, exists

from QTIp_MLP import QTIp_Dataset, QTIp_MLP
from QTIp_tensor_math import dw_signal, params_from_pred

#-------------------------------------------------------------------------------------
# paths and load the model:
model_load_path = '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Results/models/QTIp_MLP_P4_L2_Sigmoid_rescaled_20230921_10_47_LR0001_bs288'
# test
nii_pred_path = ['/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P4/og_NII_sub_min_dn_db_dg_tp_mc_b0_avg.nii.gz']
xps_pred_path = ['/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P4/xps_mc.mat']
mask_pred_path = ['/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P4/manual_mask.nii.gz']

#-------------------------------------------------------------------------------------
# output paths:
results_path = '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Results/fit_results/QTIp_MLP'
out_dir = 'High_res_ABSTRACT/min_wb'
#-------------------------------------------------------------------------------------
# params:
identifier = 'QTIp_MLP_P4_L2_Sigmoid_rescaled_LR0001_bs288'
# thus far, cpu was faster than mps:
device = ("cpu")
loss_fn =  nn.MSELoss() # vs. nn.L1Loss()
log_S = False
#-------------------------------------------------------------------------------------
#-------------------------------------------------------------------------------------
# create QTI_Dataset instance:
ds_pred = QTIp_Dataset(nii_pred_path, xps_pred_path, mask_pred_path, [[1, 22]])

# perform preparations/transformations
ds_pred.scale_btens(f_scale=1e-9)
ds_pred.expand_btens()
ds_pred.thresh_neg_vals()
ds_pred.mask_zero_vals()
ds_pred.mask_nan_vals()
# ds_pred.apply_masked_tensor()
# ds_pred.zscore_norm_input()
output_shape = ds_pred.X.size()
ds_pred.flatten_slice_dim()
# do not apply the mask in order to retain num of elems to allow for reshaping into orig 4D shape

#-------------------------------------------------------------------------------------
# create QTIp_MLP instance:
n_scans = ds_pred.X.size()[-1]
model = QTIp_MLP(n_scans=n_scans)
model.load_state_dict(torch.load(model_load_path))
model.to(device)
model.eval()

#-------------------------------------------------------------------------------------
# perform prediction:
X = ds_pred.X.to(device)
btens = ds_pred.btens.to(device)

# model tensor params (cholesky decomp.)
pred = model(X)
# calculate signal
X_pred = dw_signal(pred, btens)
# model tensor params
params = params_from_pred(pred)

if not log_S:
    pred_loss = loss_fn(X_pred, X)/torch.count_nonzero(X[..., 0]) # perhaps put mask count here
else:
    pred_loss = loss_fn(X_pred, torch.log(X))/torch.count_nonzero(X[..., 0]) # does this work?
print('\nTest loss per voxel =\n {} \n\n'.format(pred_loss))



#-------------------------------------------------------------------------------------
# write output:
#-------------------------------------------------------------------------------------
# .nii of predicted dw signal[
# reorder dimensions to x,y,z
X_pred = torch.permute(torch.reshape(X_pred, output_shape[1:]), (1,2,0,3)).detach().cpu().numpy()
if log_S:
    X_pred = np.exp(X_pred)
# drag affine from the y input along
affine = ds_pred.nii_affines[0] # not built to handle multiple files (yet?)
output_img = nib.Nifti1Image(X_pred, affine)
out_path = join(results_path, out_dir)
if not exists(out_path):
    makedirs(out_path)
nib.save(output_img, join(out_path, identifier) + '_prediction.nii')


#-------------------------------------------------------------------------------------
# write mfs.mat
mfs_dict = {}
out_shape = tuple(list(output_shape[1:-1]) + [params.size()[-1]])
# reorder dimensions to x,y,z
params = torch.permute(torch.reshape(params, out_shape), (1,2,0,3)).detach().cpu().numpy()

mfs_path = join(out_path, identifier) + '_' + 'mfs_pred.mat'
sio.savemat(mfs_path, {'mfs': params})

#-------------------------------------------------------------------------------------
# compute dps.mat from mfs.mat: hijack matlab code (perhaps add later, for now work
# from matlab)

# for ind, invar in enumerate(ds_pred.invar_keys):
#     affine = ds_pred.nii_affines[0]
#     output_img = nib.Nifti1Image(pred[:,:,:, ind], affine)
#     nib.save(output_img, ('/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Results/fit_results/' +\
#          identifier + '_' + invar + '_pred.nii'))

#     dps_dict[invar] = pred[:,:,:, ind]


# sio.savemat(('/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Results/fit_results/' +\
#          identifier + '_' + 'dps_pred.mat'), {'dps': dps_dict})