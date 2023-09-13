#-------------------------------------------------------------------------------------
# main script for predicting with QTIp_MLP
#-------------------------------------------------------------------------------------
# imports
import torch
from torch import nn

import nibabel as nib
import numpy as np
import scipy.io as sio

from QTIp_MLP import QTIp_Dataset, QTIp_MLP
from QTIp_tensor_math import dw_signal

#-------------------------------------------------------------------------------------
# paths and load the model:
model_load_path = '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Results/models/model_20230911_15_48'
# test
nii_pred_path = ['/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P17/og_NII_sub_min_dn_db_dg_tp_mc_b0_avg.nii.gz']
xps_pred_path = ['/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P17/dps3_clmpd.mat']
mask_pred_path = ['/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P17/manual_mask.nii.gz']

#-------------------------------------------------------------------------------------
# params:
invar_keys = ['s0', 'MD', 'FA', 'uFA', 'C_MD']
identifier = 'QTIp_MLP_non_constr_diag'
# thus far, cpu was faster than mps:
device = ("cpu")

#-------------------------------------------------------------------------------------
# create QTI_Dataset instance:
ds_pred = QTIp_Dataset(nii_pred_path, xps_pred_path, mask_pred_path)

# perform preparations/transformations
ds_pred.expand_btens()
ds_pred.thresh_neg_vals()
ds_pred.apply_masked_tensor()
ds_pred.zscore_norm_input()
ds_pred.flatten_slice_dim()
# do not apply the mask in order to retain num of elems to allow for reshaping into orig 4D shape

#-------------------------------------------------------------------------------------
# create QTI_MLP instance:
n_scans = ds_pred.X.size()[-1]
model = QTIp_MLP(n_scans=n_scans)
model.load_state_dict(torch.load(model_load_path))
model.to(device)
model.eval()

#-------------------------------------------------------------------------------------
# perform prediction:
X = ds_pred.X.to(device)
btens = ds_pred.btens.to(device)

pred = model(X)
# calculate loss per sample/voxel:
X_pred = dw_signal(pred, btens)
loss_fn = nn.L1Loss() # vs. nn.MSELoss()
pred_loss = loss_fn(X_pred, X)/torch.count_nonzero(X[..., 0]) # does this work?

#-------------------------------------------------------------------------------------
# write output: write a mfs.mat or so..?
# reorder dimensions to x,y,z
pred = torch.permute(torch.reshape(pred, output_shape[1:]), (1,2,0,3)).detach().cpu().numpy()
# drag affine from the y input along
affine = ds_pred.nii_affines[0] # not built to handle multiple files (yet?)
output_img = nib.Nifti1Image(pred, affine)
nib.save(output_img, '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Results/fit_results/' +\
         identifier + 'QTI_MLP_prediction.nii')

dps_dict = {}
for ind, invar in enumerate(ds_pred.invar_keys):
    affine = ds_pred.nii_affines[0]
    output_img = nib.Nifti1Image(pred[:,:,:, ind], affine)
    nib.save(output_img, ('/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Results/fit_results/' +\
         identifier + '_' + invar + '_pred.nii'))

    dps_dict[invar] = pred[:,:,:, ind]


sio.savemat(('/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Results/fit_results/' +\
         identifier + '_' + 'dps_pred.mat'), {'dps': dps_dict})