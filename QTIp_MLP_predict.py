#-------------------------------------------------------------------------------------
# main script for predicting with QTI_MLP
#-------------------------------------------------------------------------------------
# imports
import torch
from torch import nn

import nibabel as nib
import numpy as np
import scipy.io as sio

from QTIp_MLP import QTIp_Dataset, QTIp_MLP

#-------------------------------------------------------------------------------------
# paths and load the model:
model_load_path = '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Results/models/model_20230911_15_48'
# test
nii_pred_path = ['/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P17/og_NII_sub_min_dn_db_dg_tp_mc_b0_avg.nii.gz']
scalar_invars_pred_path = ['/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P17/dps3_clmpd.mat']
mask_pred_path = ['/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P17/manual_mask.nii.gz']

#-------------------------------------------------------------------------------------
# params:
invar_keys = ['s0', 'MD', 'FA', 'uFA', 'C_MD']
identifier = 's=_MD_FA_uFA__C_MD_norm_modul'
# thus far, cpu was faster than mps:
device = ("cpu")

#-------------------------------------------------------------------------------------
# create QTI_Dataset instance:
ds_pred = QTIp_Dataset(nii_pred_path, scalar_invars_pred_path, mask_pred_path, invar_keys)

# perform preparations/transformations
ds_pred.thresh_neg_vals()
ds_pred.apply_masked_tensor()
ds_pred.zscore_norm_input()
# pass list of invar keys that should be normalized here
ds_pred.zscore_norm_lables(invar_keys) # ['s0', 'MD', 'FA', 'uFA', 'C_MD']
output_shape = ds_pred.y.size()
ds_pred.flatten_slice_dim()
# do not apply the mask in order to retain num of elems to allow for reshaping into orig 4D shape

#-------------------------------------------------------------------------------------
# create QTI_MLP instance:
n_scans = ds_pred.X.size()[-1]; n_invars = ds_pred.y.size()[-1]
model = QTIp_MLP(n_scans, n_invars)
model.load_state_dict(torch.load(model_load_path))
model.to(device)
model.eval()

#-------------------------------------------------------------------------------------
# perform prediction:
X = ds_pred.X.to(device)
y = ds_pred.y.to(device)

pred = model(X)
# calculate loss per sample/voxel:
loss_fn = nn.MSELoss()
pred_loss = loss_fn(pred, y)/torch.count_nonzero(y[..., 0])

#-------------------------------------------------------------------------------------
# write output:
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