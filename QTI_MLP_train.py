#-------------------------------------------------------------------------------------
# main script for training QTI_MLP
#-------------------------------------------------------------------------------------
# imports
import torch
from torch import nn
from torch.utils.data import DataLoader

from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

from QTI_MLP import QTI_Dataset, QTI_MLP, train_loop, test_loop, plot_hist

#-------------------------------------------------------------------------------------
# paths
nii_path = [\
            '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P1/og_NII_dn_db_dg_tp_mc_b0_avg_sub_min_pp.nii.gz',\
            '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P2/og_NII_dn_db_dg_tp_mc_b0_avg_sub_min_pp.nii.gz',\
            '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P17/og_NII_dn_db_dg_tp_mc_b0_avg_sub_min_pp.nii.gz',\
            '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P3/og_NII_dn_db_dg_tp_mc_b0_avg_sub_min_pp.nii.gz',\
            '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P5/og_NII_dn_db_dg_tp_mc_b0_avg_sub_min_pp.nii.gz',\
            '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P6/og_NII_dn_db_dg_tp_mc_b0_avg_sub_min_pp.nii.gz',\
            '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P8/og_NII_dn_db_dg_tp_mc_b0_avg_sub_min_pp.nii.gz',\
            '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P9/og_NII_dn_db_dg_tp_mc_b0_avg_sub_min_pp.nii.gz',\
            '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P10/og_NII_dn_db_dg_tp_mc_b0_avg_sub_min_pp.nii.gz',\
            '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P11/og_NII_dn_db_dg_tp_mc_b0_avg_sub_min_pp.nii.gz',\
            '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P12/og_NII_dn_db_dg_tp_mc_b0_avg_sub_min_pp.nii.gz',\
            '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P13/og_NII_dn_db_dg_tp_mc_b0_avg_sub_min_pp.nii.gz',\
            '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P14/og_NII_dn_db_dg_tp_mc_b0_avg_sub_min_pp.nii.gz',\
            '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P15/og_NII_dn_db_dg_tp_mc_b0_avg_sub_min_pp.nii.gz',\
            '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P16/og_NII_dn_db_dg_tp_mc_b0_avg_sub_min_pp.nii.gz',\
            '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P7/og_NII_dn_db_dg_tp_mc_b0_avg_sub_min_pp.nii.gz',\
            '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P18/og_NII_dn_db_dg_tp_mc_b0_avg_sub_min_pp.nii.gz'\
            ]#'/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P4/og_NII_dn_db_dg_tp_mc_b0_avg_sub_min_pp.nii.gz'
scalar_invars_path = [\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P1/dps3_nan_clmpd_clmpd.mat',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P2/dps3_nan_clmpd_clmpd.mat',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P17/dps3_nan_clmpd_clmpd.mat',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P3/dps3_nan_clmpd_clmpd.mat',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P5/dps3_nan_clmpd_clmpd.mat',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P6/dps3_nan_clmpd_clmpd.mat',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P8/dps3_nan_clmpd_clmpd.mat',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P9/dps3_nan_clmpd_clmpd.mat',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P10/dps3_nan_clmpd_clmpd.mat',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P11/dps3_nan_clmpd_clmpd.mat',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P12/dps3_nan_clmpd_clmpd.mat',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P13/dps3_nan_clmpd_clmpd.mat',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P14/dps3_nan_clmpd_clmpd.mat',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P15/dps3_nan_clmpd_clmpd.mat',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P16/dps3_nan_clmpd_clmpd.mat',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P7/dps3_nan_clmpd_clmpd.mat',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P18/dps3_nan_clmpd_clmpd.mat'\
            ]#'/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P4/manual_mask.nii.gz'
mask_path = [\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P1/manual_mask.nii.gz',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P2/manual_mask.nii.gz',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P17/manual_mask.nii.gz',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P3/manual_mask.nii.gz',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P5/manual_mask.nii.gz',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P6/manual_mask.nii.gz',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P8/manual_mask.nii.gz',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P9/manual_mask.nii.gz',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P10/manual_mask.nii.gz',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P11/manual_mask.nii.gz',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P12/manual_mask.nii.gz',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P13/manual_mask.nii.gz',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P14/manual_mask.nii.gz',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P15/manual_mask.nii.gz',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P16/manual_mask.nii.gz',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P7/manual_mask.nii.gz',\
             '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P18/manual_mask.nii.gz'\
            ]#'/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Data/QTI_ML_TS/P4/manual_mask.nii.gz'

#-------------------------------------------------------------------------------------
# hyperparams:
invar_keys = ['FA', 'uFA', 'C_c', 'C_MD'] #'s0', 'MD','FA', 'C_c', 'C_M', 'C_mu', 'MKa', 'MKi']
identifier = 'QTI_MLP_14P_q_FA_uFA_C_c_C_MD_case_e'
learning_rate = 1e-4
batch_size = 512
epochs = 50

# thus far, cpu was faster than mps:
device = ("cpu")
# device = ("mps")
# Initialize the loss function (squared L2-loss)
loss_fn = nn.MSELoss()# nn.L1Loss()

# slice_ind_t = [[0, 23], [0, 23], [1, 23], [1, 23],\
#               [0, 22], [0, 23], [0, 23], [0, 22], [0, 22],\
#                 [0, 23], [1, 22], [0, 22], [1, 23], [0, 22]] # 3:

slice_ind_t = [[1, 23],\
              [0, 22], [0, 23], [0, 23], [0, 22], [0, 22],\
                [0, 23], [1, 22], [0, 22], [1, 23], [0, 22]] # 6:

slice_ind_v = [[2, 23], [0, 23], [0, 22]] # :3

# slice_ind_t = [[0, 23], [0, 23], [1, 23], [1, 23],\
#               [0, 22], [0, 23], [0, 23], [0, 22], [0, 22],\
#                 [0, 23], [1, 22], [0, 22], [1, 23], [0, 22]] # :6
#-------------------------------------------------------------------------------------
# create QTI_Dataset instance:
ds_train = QTI_Dataset(nii_path[6:], scalar_invars_path[6:], mask_path[6:], invar_keys, slice_ind_t)
ds_test = QTI_Dataset(nii_path[:3], scalar_invars_path[:3], mask_path[:3], invar_keys, slice_ind_v)

# perform preparations/transformations
ds_train.thresh_neg_vals(); ds_test.thresh_neg_vals()
ds_train.mask_zero_vals(); ds_test.mask_zero_vals()
ds_train.mask_nan_vals(); ds_test.mask_nan_vals()
ds_train.apply_masked_tensor(); ds_test.apply_masked_tensor()
ds_train.zscore_norm_input(); ds_test.zscore_norm_input()
# pass list of invar keys that should be normalized here
# ds_train.zscore_norm_lables(); ds_test.zscore_norm_lables()
ds_train.min_max_norm_lables(invar_keys); ds_test.min_max_norm_lables(invar_keys)
# plot_hist(ds_train.X, file_index=range(6), last_index=[12,43])
# plot_hist(ds_train.y, file_index=range(6), last_index=[4,5])
ds_train.flatten_slice_dim(); ds_test.flatten_slice_dim()
ds_train.apply_mask(); ds_test.apply_mask()
# create DataLoader
train_dataloader = DataLoader(ds_train, batch_size=batch_size , shuffle=True, pin_memory=True)
test_dataloader = DataLoader(ds_test, batch_size=batch_size, shuffle=True, pin_memory=True)

#-------------------------------------------------------------------------------------
# create QTI_MLP instance
n_scans = ds_train.X.size()[-1]
n_invars = ds_train.y.size()[-1]

mlp = QTI_MLP(n_scans, n_invars).to(device)

# optimizer
optimizer = torch.optim.Adam(mlp.parameters(), lr=learning_rate)

#-------------------------------------------------------------------------------------
# PyTorch TensorBoard support
timestamp = datetime.now().strftime('%Y%m%d_%H%M')#_%H%M%S
writer = SummaryWriter('runs/' + 'QTI_MLP' + identifier + '_{}_LR{}_bs{}'.format(timestamp, learning_rate, batch_size))
epoch_number = 0

#-------------------------------------------------------------------------------------
# perform training (this only updates the model, if vloss is minimal):

best_vloss = 1_000_000.

for epoch in range(epochs):
    print('EPOCH {}:'.format(epoch_number + 1))
    mlp.to(device)
    # train
    avg_loss = train_loop(train_dataloader, mlp, loss_fn, optimizer, device, batch_size) # , epoch_number, writer
    # test
    avg_vloss = test_loop(test_dataloader, mlp, loss_fn, device, batch_size)

    print('Epoch loss/voxel train {} valid {}'.format(avg_loss, avg_vloss))

    # Log the running loss averaged per batch
    # for both training and validation
    writer.add_scalars('Training vs. Validation Loss',
                    { 'Training' : avg_loss, 'Validation' : avg_vloss },
                    epoch_number + 1)
    writer.flush()

    # # Track best performance, and save the model's state
    # if avg_vloss < best_vloss:
    #         best_vloss = avg_vloss
    #         model_path = '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Results/models/'\
    #             + identifier + '_{}_{}_LR{}_bs{}'.format(timestamp[:11], epoch_number, learning_rate, batch_size)
    #         torch.save(mlp.state_dict(), model_path)

    epoch_number += 1

model_path = '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Results/models/'\
+ identifier + '_{}_{}_LR{:.0e}_bs{}'.format(timestamp[:11], epoch_number, learning_rate, batch_size)
torch.save(mlp.state_dict(), model_path)