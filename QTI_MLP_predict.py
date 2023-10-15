#-------------------------------------------------------------------------------------
# main script for predicting with QTI_MLP
#-------------------------------------------------------------------------------------
# imports
import torch
from torch import nn

import nibabel as nib
import numpy as np
import scipy.io as sio
from os.path import split, join, exists
from os import makedirs

from QTI_MLP import QTI_Dataset, QTI_MLP, QTIb_MLP, rev_zscore, plot_hist

#-------------------------------------------------------------------------------------
# paths and load the model:
model_load_path = '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Results/models/QTI_MLP_11P_output_norm_layer_norm_test_20231014_22_50_LR1e-04_bs512'
# model_load_path = '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Results/models/BENCHMARKs/QTI_MLP_14P_q_FA_uFA_C_c_C_MD_BENCHMARK_20230929_09_50_LR1e-04_bs512'

# test
# nii_pred_path = ['/Volumes/Maxtor/#Uni/Master_Ph/MA/ML_TS/P4/og_NII_dn_db_dg_tp_mc_b0_avg_sub_naive_min_3_pp.nii.gz',\
#                 '/Volumes/Maxtor/#Uni/Master_Ph/MA/ML_TS/P15/og_NII_dn_db_dg_tp_mc_b0_avg_sub_naive_min_3_pp.nii.gz',\
#                 '/Volumes/Maxtor/#Uni/Master_Ph/MA/ML_TS/P16/og_NII_dn_db_dg_tp_mc_b0_avg_sub_naive_min_3_pp.nii.gz',\
#                 '/Volumes/Maxtor/#Uni/Master_Ph/MA/ML_TS/P7/og_NII_dn_db_dg_tp_mc_b0_avg_sub_naive_min_3_pp.nii.gz',\
#                 '/Volumes/Maxtor/#Uni/Master_Ph/MA/ML_TS/P18/og_NII_dn_db_dg_tp_mc_b0_avg_sub_naive_min_3_pp.nii.gz']

nii_pred_path = ['/Volumes/Maxtor/#Uni/Master_Ph/MA/ML_TS/P11/og_NII_min_dn_db_dg_tp_mc_b0_avg_reord.nii']
mask_pred_path = ['/Volumes/Maxtor/#Uni/Master_Ph/MA/ML_TS/P11/b0_for_bet_bet_min_mask.nii']
scalar_invars_pred_path = ['/Volumes/Maxtor/#Uni/Master_Ph/MA/ML_TS/P11/dps3_min.mat']

p_names = [split(split(path)[0])[1] for path in nii_pred_path]
identifier = split(model_load_path)[1][:-29]
results_path = '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Results/fit_results/QTI_MLP/High_res_test'

# nii_pred_path = ['/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P4/rician_noise.nii.gz']

# scalar_invars_pred_path = ['/Volumes/Maxtor/#Uni/Master_Ph/MA/ML_TS/P4/qtip_full_pipe_2/dps3_nan_clmpd_clmpd.mat',\
#                             '/Volumes/Maxtor/#Uni/Master_Ph/MA/ML_TS/P15/qtip_full_pipe_2/dps3_nan_clmpd_clmpd.mat',\
#                             '/Volumes/Maxtor/#Uni/Master_Ph/MA/ML_TS/P16/qtip_full_pipe_2/dps3_nan_clmpd_clmpd.mat',\
#                             '/Volumes/Maxtor/#Uni/Master_Ph/MA/ML_TS/P7/qtip_full_pipe_2/dps3_nan_clmpd_clmpd.mat',\
#                             '/Volumes/Maxtor/#Uni/Master_Ph/MA/ML_TS/P18/qtip_full_pipe_2/dps3_nan_clmpd_clmpd.mat']
# mask_pred_path = ['/Volumes/Maxtor/#Uni/Master_Ph/MA/ML_TS/P4/manual_mask.nii.gz',\
#                     '/Volumes/Maxtor/#Uni/Master_Ph/MA/ML_TS/P15/manual_mask.nii.gz',\
#                     '/Volumes/Maxtor/#Uni/Master_Ph/MA/ML_TS/P16/manual_mask.nii.gz',\
#                     '/Volumes/Maxtor/#Uni/Master_Ph/MA/ML_TS/P7/manual_mask.nii.gz',\
#                     '/Volumes/Maxtor/#Uni/Master_Ph/MA/ML_TS/P18/manual_mask.nii.gz']
# xps_path = ['']
#-------------------------------------------------------------------------------------
# hyperparams:
invar_keys = ['MD', 'FA', 'uFA', 'C_c', 'C_MD'] #'s0', 'MD', 'FA', 'uFA', 'C_c', 'C_MD', 'C_M', 'C_mu', 'MKa', 'MKi']
# identifier = 'QTI_MLP_11P_output_norm_MD_sub_min_pp'
#--------------------------------------------------------
final_sigmoid = False
zscore_output = True
if zscore_output:
    norm_keys = invar_keys
else:
    norm_keys = ['None']
#--------------------------------------------------------
device = ("cpu")
loss_fn = nn.MSELoss()# nn.L1Loss()
#--------------------------------------------------------
layer_norm = True
#--------------------------------------------------------
xps_path = None
#--------------------------------------------------------
# zscore = torch.tensor([[1.1519716,0.23112178,0.56032646,0.18088841,0.11575394],
#         [0.51073414,0.18647267,0.21798058,0.18778813,0.053884428]]) # MD invars, 14P
zscore = torch.tensor([[1.1557629,0.22933668,0.557813,0.1785723,0.11590578],
        [0.5101809,0.18595651,0.21704209,0.185997,0.05374427]]) # 11P
#--------------------------------------------------------
slice_ind_t = [[0, 23], [1, 22], [0, 22], [1, 23], [0, 22]] # 3:

#-------------------------------------------------------------------------------------
# create QTI_Dataset instance:
ds_pred = QTI_Dataset(nii_pred_path, scalar_invars_pred_path, mask_pred_path, invar_keys, slice_ind = [[0, 23]], zscore_output=zscore_output) # , xps_path, btens_der=True)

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

# labels:
#--------------------------------------------------------
# pass list of invar keys that should be normalized here
ds_pred.zscore_norm_labels(norm_keys) # ['s0', 'MD', 'FA', 'uFA', 'C_MD']
output_shape = ds_pred.y.size()

# do not apply the mask in order to retain num of elems to allow for reshaping into orig 4D shape
#--------------------------------------------------------
ds_pred.flatten_slice_dim()

#-------------------------------------------------------------------------------------
# create QTI_MLP instance, load model:
n_scans = ds_pred.X.size()[-1]; n_invars = ds_pred.y.size()[-1]
model = QTI_MLP(n_scans, n_invars, layer_norm, final_sigmoid)
model.load_state_dict(torch.load(model_load_path))
model.to(device)
model.eval()

#-------------------------------------------------------------------------------------
# perform prediction:
X = ds_pred.X.to(device)
y = ds_pred.y.to(device)

pred = model(X)

#--------------------------------------------------------
# calculate loss per sample/voxel:
pred_loss = loss_fn(pred[ds_pred.mask], y[ds_pred.mask])/torch.count_nonzero(ds_pred.mask)
print('\nTest loss per voxel =\n {} \n\n'.format(pred_loss))

#--------------------------------------------------------
# reverse z-score:
if zscore_output:
    pred = rev_zscore(pred, zscore)

#--------------------------------------------------------
# remove nan, if desired
pred = torch.nan_to_num(pred, nan=0.0)
y = torch.nan_to_num(y, nan=0.0)

#-------------------------------------------------------------------------------------
# reshape to orig. dim.s: reorder dimensions to x,y,z
pred = torch.permute(torch.reshape(pred, output_shape), (0,2,3,1,4)).detach().cpu().numpy()

if output_shape[0] != len(p_names):
    raise Exception('Dim and number of input files disagree.')

#-------------------------------------------------------------------------------------
# write output:
for file_ind, name in enumerate(p_names):
    out_path = join(results_path, name)
    if not exists(out_path):
        makedirs(out_path)

    # single .nii with all quantities:
    #--------------------------------------------------------
    # drag affine from the y input along, write .nii with all outputs:
    # affine = ds_pred.nii_affines[file_ind]
    # output_img = nib.Nifti1Image(pred[file_ind, ...], affine)
    # nib.save(output_img, (join(out_path,\
    #          identifier + '_prediction.nii')))

    # write .nii for each quantity:
    #--------------------------------------------------------
    dps_dict = {}
    for ind, invar in enumerate(ds_pred.invar_keys):
        affine = ds_pred.nii_affines[file_ind]
        output_img = nib.Nifti1Image(pred[file_ind, ..., ind], affine)
        nib.save(output_img, (join(out_path,\
            identifier + '_' + invar + '_pred.nii')))

        dps_dict[invar] = pred[file_ind, ..., ind]

    # write dps.mat:
    # --------------------------------------------------------
    sio.savemat((join(out_path,\
            identifier + '_' + 'dps_pred.mat')), {'dps': dps_dict})