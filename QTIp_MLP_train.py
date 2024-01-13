# main script for training QTIp_MLP
#-------------------------------------------------------------------------------------
#-------------------------------------------------------------------------------------
# imports
import torch
from torch import nn
from torch.utils.data import DataLoader

from os.path import split, join, exists
from os import makedirs

from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

from QTIp_MLP import QTIp_Dataset, QTIp_MLP, train_loop, test_loop
from dw_signal_l1_loss import dw_signal_l1_loss

torch.set_default_dtype(torch.float64)
#-------------------------------------------------------------------------------------
# paths
nii_path = [\
            '/Volumes/Maxtor/ML_TS/P1/og_NII_sub_min_dn_db_dg_tp_mc_b0_avg.nii.gz',\
            '/Volumes/Maxtor/ML_TS/P10/og_NII_sub_min_dn_db_dg_tp_mc_b0_avg.nii.gz',\
            '/Volumes/Maxtor/ML_TS/P2/og_NII_sub_min_dn_db_dg_tp_mc_b0_avg.nii.gz',\
            '/Volumes/Maxtor/ML_TS/P11/og_NII_sub_min_dn_db_dg_tp_mc_b0_avg.nii.gz',\
            '/Volumes/Maxtor/ML_TS/P3/og_NII_sub_min_dn_db_dg_tp_mc_b0_avg.nii.gz',\
            '/Volumes/Maxtor/ML_TS/P12/og_NII_sub_min_dn_db_dg_tp_mc_b0_avg.nii.gz',\
            '/Volumes/Maxtor/ML_TS/P4/og_NII_sub_min_dn_db_dg_tp_mc_b0_avg.nii.gz',\
            '/Volumes/Maxtor/ML_TS/P13/og_NII_sub_min_dn_db_dg_tp_mc_b0_avg.nii.gz',\
            '/Volumes/Maxtor/ML_TS/P5/og_NII_sub_min_dn_db_dg_tp_mc_b0_avg.nii.gz',\
            '/Volumes/Maxtor/ML_TS/P14/og_NII_sub_min_dn_db_dg_tp_mc_b0_avg.nii.gz',\
            '/Volumes/Maxtor/ML_TS/P6/og_NII_sub_min_dn_db_dg_tp_mc_b0_avg.nii.gz',\
            '/Volumes/Maxtor/ML_TS/P15/og_NII_sub_min_dn_db_dg_tp_mc_b0_avg.nii.gz',\
            '/Volumes/Maxtor/ML_TS/P7/og_NII_sub_min_dn_db_dg_tp_mc_b0_avg.nii.gz',\
            '/Volumes/Maxtor/ML_TS/P16/og_NII_sub_min_dn_db_dg_tp_mc_b0_avg.nii.gz',\
            '/Volumes/Maxtor/ML_TS/P8/og_NII_sub_min_dn_db_dg_tp_mc_b0_avg.nii.gz',\
            '/Volumes/Maxtor/ML_TS/P17/og_NII_sub_min_dn_db_dg_tp_mc_b0_avg.nii.gz',\
            '/Volumes/Maxtor/ML_TS/P9/og_NII_sub_min_dn_db_dg_tp_mc_b0_avg.nii.gz',\
            '/Volumes/Maxtor/ML_TS/P18/og_NII_sub_min_dn_db_dg_tp_mc_b0_avg.nii.gz'
            ]#
mask_path = [\
             '/Volumes/Maxtor/ML_TS/P1/manual_mask.nii.gz',\
             '/Volumes/Maxtor/ML_TS/P10/manual_mask.nii.gz',\
             '/Volumes/Maxtor/ML_TS/P2/manual_mask.nii.gz',\
             '/Volumes/Maxtor/ML_TS/P11/manual_mask.nii.gz',\
             '/Volumes/Maxtor/ML_TS/P3/manual_mask.nii.gz',\
             '/Volumes/Maxtor/ML_TS/P12/manual_mask.nii.gz',\
             '/Volumes/Maxtor/ML_TS/P4/manual_mask.nii.gz',\
             '/Volumes/Maxtor/ML_TS/P13/manual_mask.nii.gz',\
             '/Volumes/Maxtor/ML_TS/P5/manual_mask.nii.gz',\
             '/Volumes/Maxtor/ML_TS/P14/manual_mask.nii.gz',\
             '/Volumes/Maxtor/ML_TS/P6/manual_mask.nii.gz',\
             '/Volumes/Maxtor/ML_TS/P15/manual_mask.nii.gz',\
             '/Volumes/Maxtor/ML_TS/P7/manual_mask.nii.gz',\
             '/Volumes/Maxtor/ML_TS/P16/manual_mask.nii.gz',\
             '/Volumes/Maxtor/ML_TS/P8/manual_mask.nii.gz',\
             '/Volumes/Maxtor/ML_TS/P17/manual_mask.nii.gz',\
             '/Volumes/Maxtor/ML_TS/P9/manual_mask.nii.gz',\
             '/Volumes/Maxtor/ML_TS/P18/manual_mask.nii.gz'
             ]#
xps_path = [\
             '/Volumes/Maxtor/ML_TS/P1/xps_sub_min_mc.mat',\
             '/Volumes/Maxtor/ML_TS/P10/xps_sub_min_mc.mat',\
             '/Volumes/Maxtor/ML_TS/P2/xps_sub_min_mc.mat',\
             '/Volumes/Maxtor/ML_TS/P11/xps_sub_min_mc.mat',\
             '/Volumes/Maxtor/ML_TS/P3/xps_sub_min_mc.mat',\
             '/Volumes/Maxtor/ML_TS/P12/xps_sub_min_mc.mat',\
             '/Volumes/Maxtor/ML_TS/P4/xps_sub_min_mc.mat',\
             '/Volumes/Maxtor/ML_TS/P13/xps_sub_min_mc.mat',\
             '/Volumes/Maxtor/ML_TS/P5/xps_sub_min_mc.mat',\
             '/Volumes/Maxtor/ML_TS/P14/xps_sub_min_mc.mat',\
             '/Volumes/Maxtor/ML_TS/P6/xps_sub_min_mc.mat',\
             '/Volumes/Maxtor/ML_TS/P15/xps_sub_min_mc.mat',\
             '/Volumes/Maxtor/ML_TS/P7/xps_sub_min_mc.mat',\
             '/Volumes/Maxtor/ML_TS/P16/xps_sub_min_mc.mat',\
             '/Volumes/Maxtor/ML_TS/P8/xps_sub_min_mc.mat',\
             '/Volumes/Maxtor/ML_TS/P17/xps_sub_min_mc.mat',\
             '/Volumes/Maxtor/ML_TS/P9/xps_sub_min_mc.mat',\
             '/Volumes/Maxtor/ML_TS/P18/xps_sub_min_mc.mat'
             ]#


#-------------------------------------------------------------------------------------
# hyperparams:
identifier = 'QTIp_MLP_P2_min_max_logS_L1_sigm_scaled_nocomp_float_64'
model_dir = '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Results/models/QTIp_MLP'
out_dir = 'Test_run_2'
log_S = True
final_sigmoid = True
comp_signal = False
comp_factor = 0.4
init_weights = False
#--------------------------------------------------------
learning_rate = 1e-4
batch_size = 64
epochs = 50
#--------------------------------------------------------
# thus far, cpu was faster than mps:
device = ("cpu")
# Initialize the loss function (squared L2-loss)
loss_fn = nn.L1Loss() # vs. nn.MSELoss() 
# loss_fn = dw_signal_l1_loss()


#-------------------------------------------------------------------------------------
# create QTI_Dataset instance:
ds_train = QTIp_Dataset([nii_path[2]], [xps_path[2]], [mask_path[2]], [[2, 21]])
ds_test = QTIp_Dataset([nii_path[2]], [xps_path[2]], [mask_path[2]], [[2, 21]])
# perform preparations/transformations
# ds_train.drop_b0(); ds_test.drop_b0()
ds_train.scale_btens(f_scale=1e-9); ds_test.scale_btens(f_scale=1e-9)
# ds_train.zscore_norm_btens; ds_test.zscore_norm_btens() # does this work? seems like it but no good
ds_train.expand_btens(); ds_test.expand_btens()
ds_train.thresh_neg_vals(); ds_test.thresh_neg_vals()
ds_train.mask_zero_vals(); ds_test.mask_zero_vals() # ?? ds_test was missing, why?
ds_train.mask_nan_vals(); ds_test.mask_nan_vals()
ds_train.apply_masked_tensor(); ds_test.apply_masked_tensor()
ds_train.max_norm_input(); ds_test.max_norm_input()
# ds_train.min_max_norm_input(); ds_test.min_max_norm_input()
# ds_train.zscore_norm_input(); ds_test.zscore_norm_input()
ds_train.flatten_slice_dim(); ds_test.flatten_slice_dim()
ds_train.apply_mask(); ds_test.apply_mask()

# create DataLoader
train_dataloader = DataLoader(ds_train, batch_size=batch_size , shuffle=True, pin_memory=True)
test_dataloader = DataLoader(ds_test, batch_size=batch_size, shuffle=True, pin_memory=True)

#-------------------------------------------------------------------------------------
# create QTI_MLP instance
n_scans = ds_train.X.size()[-1]

mlp = QTIp_MLP(n_scans=n_scans, final_sigmoid=final_sigmoid, init_weights=init_weights).to(device)

# optimizer
optimizer = torch.optim.Adam(mlp.parameters(), lr=learning_rate)

#-------------------------------------------------------------------------------------
# PyTorch TensorBoard support
timestamp = datetime.now().strftime('%Y%m%d_%H%M')#_%H%M%S

writer = SummaryWriter(join('runs', out_dir, identifier +
            '_{}h_LR{:.0e}_bs{}'.format(timestamp[:11], learning_rate, batch_size)))
epoch_number = 0

#-------------------------------------------------------------------------------------
# perform training (this only updates the model, if vloss is minimal):

# best_vloss = 1_000_000.

for epoch in range(epochs):
    print('EPOCH {}:'.format(epoch_number + 1))
    mlp.to(device)
    # train
    avg_loss = train_loop(train_dataloader, mlp, loss_fn, optimizer, device, batch_size, log_S, comp_signal, comp_factor) # , epoch_number, writer
    # test
    avg_vloss = test_loop(test_dataloader, mlp, loss_fn, device, batch_size, log_S)

    print('LOSS train {} valid {}'.format(avg_loss, avg_vloss))

    # Log the running loss averaged per batch
    # for both training and validation
    writer.add_scalars('Training vs. Validation Loss',
                    { 'Training' : avg_loss, 'Validation' : avg_vloss },
                    epoch_number + 1)
    writer.flush()
    
    epoch_number += 1

'''
    # Track best performance, and save the model's state
    if avg_vloss < best_vloss:
            best_vloss = avg_vloss
            model_path = '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Results/models/'\
                + identifier + '_{}_{}_LR{}_bs{}'.format(timestamp[:11], epoch_number, learning_rate, batch_size)
            torch.save(mlp.state_dict(), model_path)
'''


#-------------------------------------------------------------------------------------
# save the model:
#-------------------------------------------------------------------------------------
model_path = join(model_dir, out_dir)
if not exists(model_path):
    makedirs(model_path)

model_path = join(model_path, identifier +\
                '_{}h_ep{}_LR{:.0e}_bs{}'.format(timestamp[:11], epoch_number, learning_rate, batch_size))

torch.save(mlp.state_dict(), model_path)

#-------------------------------------------------------------------------------------
#-------------------------------------------------------------------------------------