#-------------------------------------------------------------------------------------
# main script for predicting with QTI_MLP
#-------------------------------------------------------------------------------------
# imports
import torch
from torch import nn

import nibabel as nib
import numpy as np
import scipy.io as sio

from QTI_MLP import QTI_Dataset, QTI_MLP, QTIb_MLP, rev_zscore, plot_hist

#-------------------------------------------------------------------------------------
# paths and load the model:
model_load_path = '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Results/models/QTI_MLP_14P_output_norm_bm_MD_sub_naive_min_3_pp_20231010_13_75_LR1e-04_bs512'
# test
# nii_pred_path = ['/Volumes/Maxtor/#Uni/Master_Ph/MA/ML_TS/P4/og_NII_dn_db_dg_tp_mc_b0_avg_sub_min_pp.nii.gz']
nii_pred_path = ['/Volumes/Maxtor/#Uni/Master_Ph/MA/ML_TS/P4/og_NII_dn_db_dg_tp_mc_b0_avg_sub_naive_min_3_pp.nii.gz']
scalar_invars_pred_path = ['/Volumes/Maxtor/#Uni/Master_Ph/MA/ML_TS/P4/qtip_full_pipe_2/dps3_nan_clmpd_clmpd.mat']
mask_pred_path = ['/Volumes/Maxtor/#Uni/Master_Ph/MA/ML_TS/P4/manual_mask.nii.gz']
#-------------------------------------------------------------------------------------
# xps_path = ['']
# params:
invar_keys = ['MD', 'FA', 'uFA', 'C_c', 'C_MD'] #'s0', 'MD', 'FA', 'uFA', 'C_c', 'C_MD', 'C_M', 'C_mu', 'MKa', 'MKi']
identifier = 'QTI_MLP_14P_output_norm_bm_MD_sub_naive_min_3_pp'
final_sigmoid = False
# thus far, cpu was faster than mps:
device = ("cpu")
# device = ("mps")
loss_fn = nn.MSELoss()# nn.L1Loss()
xps_path = None

zscore_output = True
# zscore = torch.tensor([[0.2311, 0.5602, 0.1812, 0.1158],
#         [0.1864, 0.2180, 0.1884, 0.0539]]) # invars

zscore = torch.tensor([[1.1519716,0.23112178,0.56032646,0.18088841,0.11575394],
        [0.51073414,0.18647267,0.21798058,0.18778813,0.053884428]]) # MD invars

# zscore = torch.tensor([[0.0000, 1.1520, 0.2311, 0.5603, 0.1809, 0.1158],
#         [1.0000, 0.5107, 0.1865, 0.2180, 0.1878, 0.0539]]) # s0, MD, invars

#-------------------------------------------------------------------------------------
# create QTI_Dataset instance:
ds_pred = QTI_Dataset(nii_pred_path, scalar_invars_pred_path, mask_pred_path, invar_keys, [[0, 23]], zscore_output=True) # , xps_path, btens_der=True)

#-------------------------------------------------------------------------------------
# perform preparations/transformations
# signal input:
#--------------------------------------------------------
ds_pred.thresh_neg_vals()
# ds_pred.mask_zero_vals()
ds_pred.mask_nan_vals()
ds_pred.apply_masked_tensor()
ds_pred.zscore_norm_input()

# btens:
#--------------------------------------------------------
# ds_pred.zscore_norm_btens
# ds_pred.min_max_norm_btens()
# ds_pred.scale_btens(1e-10)

# btens derived quantities:
#--------------------------------------------------------
# ds_pred.scale_bval(5e-10)
# ds_pred.bvec_cart2sph()
# ds_pred.btens_drop_b_eta()

# ds_pred.cat_inputs()

# pass list of invar keys that should be normalized here
ds_pred.zscore_norm_labels(invar_keys) # ['s0', 'MD', 'FA', 'uFA', 'C_MD']
output_shape = ds_pred.y.size()

# do not apply the mask in order to retain num of elems to allow for reshaping into orig 4D shape
ds_pred.flatten_slice_dim()

#-------------------------------------------------------------------------------------
# create QTI_MLP instance:
n_scans = ds_pred.X.size()[-1]; n_invars = ds_pred.y.size()[-1]
model = QTI_MLP(n_scans, n_invars, final_sigmoid)
model.load_state_dict(torch.load(model_load_path))
model.to(device)
model.eval()

#-------------------------------------------------------------------------------------
# perform prediction:
X = ds_pred.X.to(device)
y = ds_pred.y.to(device)

pred = model(X)
if zscore_output:
    pred = rev_zscore(pred, zscore)

# remove nan, if desired
#--------------------------------------------------------
pred = torch.nan_to_num(pred, nan=0.0)
y = torch.nan_to_num(y, nan=0.0)
#--------------------------------------------------------
# calculate loss per sample/voxel:
# pred_loss = loss_fn(pred, y)/torch.count_nonzero(y[..., 0])
pred_loss = loss_fn(pred, y)/torch.count_nonzero(ds_pred.mask)
print('\nTest loss per voxel =\n {} \n\n'.format(pred_loss))

#-------------------------------------------------------------------------------------
# write output:
# reorder dimensions to x,y,z
pred = torch.permute(torch.reshape(pred, output_shape[1:]), (1,2,0,3)).detach().cpu().numpy()

# no need for single .nii with all quantities:
#--------------------------------------------------------
# drag affine from the y input along, write .nii with all outputs:
# affine = ds_pred.nii_affines[0] # not built to handle multiple files (yet?)
# output_img = nib.Nifti1Image(pred, affine)
# nib.save(output_img, '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Results/fit_results/QTI_MLP/' +\
#          identifier + '_prediction.nii')

# write .nii for each quantity:
#--------------------------------------------------------
dps_dict = {}
for ind, invar in enumerate(ds_pred.invar_keys):
    affine = ds_pred.nii_affines[0]
    output_img = nib.Nifti1Image(pred[:,:,:, ind], affine)
    nib.save(output_img, ('/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Results/fit_results/QTI_MLP/' +\
         identifier + '_' + invar + '_pred.nii'))

    dps_dict[invar] = pred[:,:,:, ind]

# write dps.mat:
# --------------------------------------------------------
sio.savemat(('/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Results/fit_results/QTI_MLP/' +\
         identifier + '_' + 'dps_pred.mat'), {'dps': dps_dict})