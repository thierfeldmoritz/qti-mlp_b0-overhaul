#-------------------------------------------------------------------------------------
# base classes for QTI_MLP: QTI_Dataset, QTI_MLP
# corresponding methods and functions
# def of train and test loop
# why do the functions defined outside import automatically?
#-------------------------------------------------------------------------------------
# imports
import torch
from torch import nn
from torch.utils.data import Dataset
from torch.masked import masked_tensor

# Disable prototype warnings and such
import warnings
warnings.filterwarnings(action='ignore', category=UserWarning)

import nibabel as nib
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.pyplot import hist

#-------------------------------------------------------------------------------------
# plot settings:
SMALL_SIZE = 8

matplotlib.rc('font', size=SMALL_SIZE)          # controls default text sizes
matplotlib.rc('axes', titlesize=SMALL_SIZE)     # fontsize of the axes title
matplotlib.rc('axes', labelsize=SMALL_SIZE)    # fontsize of the x and y labels
matplotlib.rc('xtick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
matplotlib.rc('ytick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
matplotlib.rc('legend', fontsize=SMALL_SIZE)    # legend fontsize
matplotlib.rc('legend', markerscale=SMALL_SIZE)

#-------------------------------------------------------------------------------------
# QTI_Dataset class
#-------------------------------------------------------------------------------------
# prepare QTI data and fit results for regression
class QTI_Dataset(Dataset):

    def __init__(self, nii_path, scalar_invars_path, mask_path, slice_ind = None, invar_keys = ['FA', 'uFA', 'C_c', 'C_MD'], xps_path = None, btens_der = False, zscore_output = False):
        self.invar_keys = invar_keys

        self.X, self.nii_affines = read_nii(nii_path)
        self.y, self.y_headers = read_mat(scalar_invars_path, invar_keys)
        self.mask = read_mask_nii(mask_path)
        
        self.zscore_output = zscore_output
        self.zscore = None

        if slice_ind == None:
            self.slice_ind = [[0, self.X.size()[1]] for _ in range(self.X.size()[0])]
        else:
            self.slice_ind = slice_ind

        self.sel_slices()

        if xps_path is not None:
            # select between direct btens input or derived measures here:
            if not btens_der:
                self.btens = read_bt_mat(xps_path)
            else:
                self.btens = read_xps_mat(xps_path)
        else:
            self.btens = None

    def __len__(self):
        return len(self.X)

    def __getitem__(self, batch):
        return self.X[batch], self.y[batch]

    def sel_slices(self):
        # adapted to allow flexible exclusion of lower/upper slices per brain
        # ind[0]: 1st included slice, ind[1]: last included slice (0-based)
        for i, ind in enumerate(self.slice_ind):
            self.mask[i, :ind[0], ...] = False
            self.mask[i, (ind[1] + 1) :, ...] = False

    def apply_masked_tensor(self):
        self.X = masked_tensor(self.X, self.mask[...,None].expand(-1,-1,-1,-1, self.X.size()[-1]))
        self.y = masked_tensor(self.y, self.mask[...,None].expand(-1,-1,-1,-1, self.y.size()[-1]))

    def apply_mask(self):
        self.X = self.X[self.mask]
        self.y = self.y[self.mask]
    
    def flatten_slice_dim(self, stop = -2):
        self.X = torch.flatten(self.X.contiguous(), end_dim=stop) # masked tensor requires .contiguous()
        self.y = torch.flatten(self.y.contiguous(), end_dim=-2)
        self.mask = torch.flatten(self.mask.contiguous())

    def zscore_norm_input(self, disable = False):
        nan = float ('nan')   # use nans to track masked values
        if disable:
            self.X = (self.X.to_tensor(nan))
            return
        S_mean = torch.mean(self.X, dim=tuple(range(1, len(self.X.size()))), keepdim = True, dtype=torch.float32)
        S_std = torch.std(self.X, dim=tuple(range(1, len(self.X.size()))), keepdim = True)
        # masked tensors currently do not broadcast for elementwise operations.. convert back and forth:
        # print('\ns_mean =\n {} \nS_std =\n {}\n'.format(torch.squeeze(S_mean.to_tensor(nan)), torch.squeeze(S_std.to_tensor(nan))))
        self.X = (self.X.to_tensor(nan) - S_mean.to_tensor(nan)) / S_std.to_tensor(nan)   # regular Tensors will broadcast
        # self.X = masked_tensor(self.X, ~self.X.isnan())   # convert back to MaskedTensor - removed!
        
    def zscore_norm_labels(self, norm_keys = ['None']):
        norm_y = []
        nan = float ('nan')    # use nans to track masked values
        if self.zscore_output:
            start_dim = 0
            self.zscore = torch.cat((torch.zeros(len(self.invar_keys))[None,...], torch.ones(len(self.invar_keys))[None,...]), dim = 0)
        else:
            start_dim = 1
        for invar, name in enumerate(self.invar_keys):
            dim = start_dim
            if name in norm_keys:
                if name == 's0':
                    dim = 1 # always z-score norm every brain individually for s0
                    # print('\ns0_mean =\n {} \nS0_std =\n {}\n'.format(torch.squeeze(invar_mean.to_tensor(nan)), torch.squeeze(invar_std.to_tensor(nan))))

                invar_mean = torch.mean(self.y[..., invar], dim=tuple(range(dim, len(self.y.size()) - 1)), keepdim = True, dtype=torch.float32)
                invar_std = torch.std(self.y[..., invar], dim=tuple(range(dim, len(self.y.size()) - 1)), keepdim = True)
                # masked tensors currently do not broadcast for elementwise operations.. convert back and forth:
                norm_y.append((self.y[..., invar].to_tensor(nan) - invar_mean.to_tensor(nan)) / invar_std.to_tensor(nan))   # regular Tensors will broadcast

                # print('\n' + name + ' mean =\n {} \n'.format(torch.squeeze(invar_mean.to_tensor(nan))) + name + ' std =\n {}\n'.format(torch.squeeze(torch.squeeze(invar_std.to_tensor(nan)))))

            else:
                norm_y.append(self.y[..., invar].to_tensor(nan))
            if self.zscore_output and name != 's0':
                self.zscore[0,invar] = torch.squeeze(invar_mean.to_tensor(nan))
                self.zscore[1,invar] = torch.squeeze(invar_std.to_tensor(nan))

        norm_y = torch.from_numpy(np.asarray(norm_y, dtype=np.float32))
        norm_y = torch.permute(norm_y, (1, 2, 3, 4, 0))
        self.y = norm_y
        # self.y = masked_tensor(norm_y, ~norm_y.isnan()) # removed!
        del norm_y

    def min_max_norm_labels(self, norm_keys = ['None']):
        norm_y = []
        nan = float ('nan')    # use nans to track masked values
        for invar, name in enumerate(self.invar_keys): # , 'FA'
            if name in norm_keys:
                # only mean/std/min/max along spatial dims, keep file dim seperate
                invar_min = torch.amin(self.y[..., invar], dim=tuple(range(1, len(self.y.size()) - 1)), keepdim = True)
                invar_max = torch.amax(self.y[..., invar], dim=tuple(range(1, len(self.y.size()) - 1)), keepdim = True)
                if name == 's0':
                    print('\ns0_min =\n {} \ns0_max =\n {}\n'.format(torch.squeeze(invar_min.to_tensor(nan)), torch.squeeze(invar_max.to_tensor(nan))))
                elif name == 'MD':
                    print('\nMD_min =\n {} \nMD_max =\n {}\n'.format(torch.squeeze(invar_min.to_tensor(nan)), torch.squeeze(invar_max.to_tensor(nan))))
            # masked tensors currently do not broadcast for elementwise operations.. convert back and forth:
                norm_y.append((self.y[..., invar].to_tensor(nan) - invar_min.to_tensor(nan)) / (invar_max.to_tensor(nan) - invar_min.to_tensor(nan)))   # regular Tensors will broadcast
            else:
                # if invar not normalized, simply copy
                norm_y.append(self.y[..., invar].to_tensor(nan))

        norm_y = torch.from_numpy(np.asarray(norm_y, dtype=np.float32))
        # reorder to preserve dim order: (file/head, slice z, x, y, n_invar) 
        norm_y = torch.permute(norm_y, (1, 2, 3, 4, 0))
        self.y = norm_y
        del norm_y

    def thresh_neg_vals(self):
        self.X[self.X < 0.0] = 0.0 # basically relu lol

    def mask_nan_vals(self):
        # method to remove nan values from input and labels
        # useful if clamping of extreme values by nan masking is used
        # rough check for plausible numbers done.
        mask_X = torch.count_nonzero(torch.isnan(self.X), dim=-1)
        mask_y = torch.count_nonzero(torch.isnan(self.y), dim=-1)
        mask = torch.logical_and((mask_X == 0), (mask_y == 0))

        self.mask = torch.logical_and(self.mask, mask)

    def mask_zero_vals(self):
        # method to remove zero values if log signal should be calculated
        # only if no normalization is used, since it introduces neg. values inevitably
        mask = torch.count_nonzero(self.X, dim=-1)
        mask = self.X.size()[-1] - mask
        mask = mask == 0

        self.mask = torch.logical_and(self.mask, mask)

    def drop_b0(self):
        # do this before normalization!
        self.X = self.X[..., 1:]

    def cat_inputs(self):
        if self.btens is not None:
            # extension from QTIp_MLP to add btens as feature
            # replicate btens along missing dims to match X.size(),
            # then cat, not used unless btens becomes feature
            # dim order: (file/head, slice z, x, y, n_scan, 6)
            self.btens = self.btens[:, None, None, None,...].expand(-1, self.X.size()[1],self.X.size()[2],\
                                                            self.X.size()[3], -1, -1)
            # self.btens = self.btens[:, None, None, None,...].expand(self.btens.size()[0],self.X.size()[1],self.X.size()[2],self.X.size()[3], self.btens.size()[1], self.btens.size()[-1])

            # dummy dim for X: torch.Linear: last dim must have size of layer!
            # add dummy dim at axis -2?
            self.X = self.X[..., None]
            # concatenate
            self.X = torch.cat((self.X, self.btens), dim=-1)
            # torch.nn.Linear: retains all dims for input, except the last one:
            # self.X = torch.permute(self.X, (0, 1, 2, 3, 5, 4))
            self.X = torch.flatten(self.X, start_dim=-2, end_dim=-1)
            print(self.X.size())
        else:
            raise Exception("No input for btens has been passed.")

    def zscore_norm_btens(self):
        if self.btens is not None:
            # analogous to zscore_norm_input(), btens not masked_tensor
            # should work both before and after expansion of btens, since copy dims in middle
            S_mean = torch.mean(self.btens, dim=tuple(range(1, len(self.btens.size()))), keepdim = True, dtype=torch.float32)
            S_std = torch.std(self.btens, dim=tuple(range(1, len(self.btens.size()))), keepdim = True)
            self.btens = (self.btens - S_mean) / S_std
            print(torch.std(self.btens[0]))
        else:
            raise Exception("No input for btens has been passed.")

    def min_max_norm_btens(self):
        if self.btens is not None:
            # analogous to min_max_norm_labels(), btens not masked_tensor
            # should work both before and after expansion of btens, since copy dims in middle
            btens_min = torch.amin(self.btens, dim=tuple(range(1, len(self.btens.size()))), keepdim = True)
            btens_max = torch.amax(self.btens, dim=tuple(range(1, len(self.btens.size()))), keepdim = True)
            self.btens = (self.btens - btens_min) / (btens_max - btens_min)
            print(torch.amax(self.btens[0]))
        else:
            raise Exception("No input for btens has been passed.")
        
    def scale_btens(self, f_scale = 5e-10):
        self.btens = f_scale * self.btens

#-------------------------------------------------------------------------------------
# set of methods to transform alt. representation of btens

    def scale_bval(self, f_scale = 5e-10):
        bval = f_scale * self.btens[..., 0]
        self.btens = torch.cat((bval[..., None], self.btens[..., 1:]), dim=-1)
        del bval

    def bvec_cart2sph(self):
        # transform bvec to spherical coordinates (angles only, since |bvec| = 1)
        # normalize angles to [0, 1]
        theta = torch.atan(torch.divide(self.btens[..., 2], self.btens[..., 1]))
        theta /= torch.pi/2.0
        phi = torch.acos(torch.divide(self.btens[..., 3], torch.linalg.vector_norm(self.btens[..., 1:4], dim = -1)))
        phi /= torch.pi
        self.btens = torch.cat((torch.unsqueeze(self.btens[..., 0], dim=-1) , theta[..., None], phi[..., None], self.btens[..., 4:]), dim=-1)
        del theta, phi
    
    def btens_drop_b_eta(self):
        self.btens = self.btens[..., :-1]

#-------------------------------------------------------------------------------------
# file reading functions:

def read_nii(file_path):
    # always pass list as file_path, even when only one file
    # eventually list content of dir or so
    if isinstance(file_path, list):
        data = []
        nii_affines = []
        for path in file_path:
            img = nib.load(path)
            data.append(img.get_fdata())
            nii_affines.append(img.affine)
        data = np.asarray(data, dtype=np.float32) # check if this preserves dimensions! changed dtype from 64 -> 32
    # else:
    #     img = nib.load(path)
    #     data.append(img.get_fdata())
    # dim order: (file/head, slice z, x, y, n_scan)
    else:
        raise Exception("file_path argument has to be of type list.")
    return torch.permute(torch.from_numpy(data), (0, 3, 1, 2, 4)), nii_affines

def read_mat(file_path, invar_keys):
    # always pass list as file_path, even when only one file
    # eventually list content of dir or so
    if isinstance(file_path, list):
        data = []
        nii_headers = []
        for path in file_path:
            values = []
            container = sio.loadmat(path)
            for key in invar_keys:
                values.append(container['dps'][key][0,0])
            data.append(values)
            nii_headers.append(container['dps']['nii_h'])
            # print(len(data))
            # print(np.shape(values[0]))
        data = np.asarray(data, dtype=np.float32) # check if this preserves dimensions! changed dtype from 64 -> 32
        # dim order: (file/head, slice z, x, y, n_invar)
    else:
        raise Exception("file_path argument has to be of type list.")
    return torch.permute(torch.from_numpy(data), (0, 4, 2, 3, 1)), nii_headers

def read_xps_mat(file_path):
    # load btens derived vars
    if isinstance(file_path, list):
        data = []
        for path in file_path:
            values = []
            container = sio.loadmat(path)
            for key in ['b', 'u', 'b_delta', 'b_eta']:
                tmp = container['xps'][key][0,0]
                tmp_size = tmp.shape[-1]
                if tmp_size > 1:
                    for ind in range(tmp_size):
                        values.append(tmp[:, ind])
                else:
                    values.append(np.squeeze(tmp))
            data.append(values)
        data = np.asarray(data, dtype=np.float32) # changed dtype from 64 -> 32
        # dim order: (file/head , n_scan, len(btens))
    else:
        raise Exception("file_path argument has to be of type list.")
    return torch.permute(torch.from_numpy(data), (0, 2, 1)) # try this, btens not an input to opt.

def read_bt_mat(file_path):
    # always pass list as file_path, even when only one file
    # this is being recycled to load xps.mat, not dps.mat
    if isinstance(file_path, list):
        btens = []
        for path in file_path:
            container = sio.loadmat(path)
            btens.append(container['xps']['bt'][0,0])

        btens = np.asarray(btens, dtype=np.float32) # changed dtype from 64 -> 32
        # dim order: (file/head , n_scan, len(btens))
    else:
        raise Exception("file_path argument has to be of type list.")
    return torch.from_numpy(btens) # try this, btens not an input to opt.

def read_mask_nii(file_path):
    # always pass list as file_path, even when only one file
    if isinstance(file_path, list):
        data = []
        for path in file_path:
            img = nib.load(path)
            data.append(img.get_fdata())
        data = np.asarray(data, dtype=bool)
    else:
        raise Exception("file_path argument has to be of type list.")
    return torch.permute(torch.from_numpy(data), (0, 3, 1, 2))

#-------------------------------------------------------------------------------------
# histogram plotting:

def plot_hist(data, file_index, last_index, flip=False):
    if len(data.size()) > 5:
        raise Exception("Input has too many dimension.\n\
        If btens present, select along last dimension accordingly.")   
    # function for plotting histograms of inputs X & y
    # only works before flattening, oc.
    # flip: plot one n_scan/n_invar index of all files in one hist
    # no flip: plot all passed n_scan/n_invar in one hist per file
    fig_list = []
    if not flip:
        for a, ind_1 in enumerate(file_index):
            fig_list.append((plt.subplots()))
            for b, ind_2 in enumerate(last_index):
                fig_list[a][1].hist(torch.flatten(data[ind_1, ..., ind_2].contiguous()), bins = 1000, label='file_{}_{}'.format(ind_1, ind_2), alpha = 0.75)
            fig_list[a][1].legend(loc='best', frameon=False)
            fig_list[a][1].set_ylabel(r'Ocurrences')
            fig_list[a][1].set_xlabel(r'Value')
    else:
        for b, ind_2 in enumerate(last_index):
            fig_list.append((plt.subplots()))
            for a, ind_1 in enumerate(file_index):
                fig_list[b][1].hist(torch.flatten(data[ind_1, ..., ind_2].contiguous()), bins = 1000, label='file_{}_{}'.format(ind_1, ind_2), alpha = 0.25)
            fig_list[b][1].legend(loc='best', frameon=False)
            fig_list[b][1].set_ylabel(r'Ocurrences')
            fig_list[b][1].set_xlabel(r'Value')

#-------------------------------------------------------------------------------------
# QTI_MLP class
#-------------------------------------------------------------------------------------
# class QTI_MLP(nn.Module):
#     def __init__(self, n_scans, n_invars, layer_norm = True, final_sigmoid = False):
#         super().__init__()
#         self.n_scans = n_scans
#         self.n_invars = n_invars
#         self.final_sigmoid = final_sigmoid
#         self.layer_norm = layer_norm
#         self.layers = nn.Sequential(
#             nn.Linear(self.n_scans, 128),
#             nn.ReLU(),
#             nn.Linear(128, 256),
#             nn.ReLU(),
#             nn.Linear(256, 128),
#             nn.ReLU(),
#             nn.Linear(128, 32),
#             nn.ReLU(),
#             nn.Linear(32, n_invars))
#         if self.final_sigmoid:
#             self.layers.append(nn.Sigmoid())
class QTI_MLP(nn.Module):
    def __init__(self, n_scans, n_invars, layer_norm = True, final_sigmoid = False):
        super().__init__()
        self.n_scans = n_scans
        self.n_invars = n_invars
        self.final_sigmoid = final_sigmoid
        self.layer_norm = layer_norm
        self.layers = nn.Sequential()
        if self.layer_norm:
            self.layers.append(nn.LayerNorm(self.n_scans, elementwise_affine=False))
        linear_ReLU_stack = [
            nn.Linear(self.n_scans, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Linear(32, n_invars)
            ]
        for layer in linear_ReLU_stack:
            self.layers.append(layer)
        if self.final_sigmoid:
            self.layers.append(nn.Sigmoid())

       # old architecture:
        # self.layers = nn.Sequential(nn.Linear(self.n_scans, 108), nn.ReLU(), nn.Linear(108, 216), nn.ReLU(), nn.Linear(216, 108), nn.ReLU(), nn.Linear(108, n_invars))

    def forward(self, x):
        pred = self.layers(x)
        # # must adequately scale logits after sigmoid activation, needs to be custom tailored
        # if self.final_sigmoid:
        #     pred = torch.cat((torch.unsqueeze((pred[:,0])*2800, dim=-1), \
        #             torch.unsqueeze(pred[:,1]*4, dim=-1), pred[:,2:]), dim = -1)
        return pred 

#-------------------------------------------------------------------------------------
# QTIb_MLP class (eats btens, too)
#-------------------------------------------------------------------------------------
class QTIb_MLP(nn.Module):
    def __init__(self, n_scans, n_invars, final_sigmoid = False):
        super().__init__()
        self.n_scans = n_scans
        self.n_invars = n_invars
        self.final_sigmoid = final_sigmoid
        self.layers = nn.Sequential(
            nn.Linear(self.n_scans, 512),
            nn.ReLU(),
            nn.Linear(512, 1024), # (512, 512) (512, 512)
            nn.ReLU(),
            nn.Linear(1024, 512), # (512, 256) (512, 128)
            nn.ReLU(),
            nn.Linear(512, 128), # (512, 256) (128, 32)
            nn.ReLU(),
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Linear(32, n_invars))
        if self.final_sigmoid:
            self.layers.append(nn.Sigmoid())

    def forward(self, x):
        pred = self.layers(x)
        # # must adequately scale logits after sigmoid activation, needs to be custom tailored
        # if self.final_sigmoid:
        #     pred = torch.cat((torch.unsqueeze((pred[:,0])*2800, dim=-1), \
        #             torch.unsqueeze(pred[:,1]*4, dim=-1), pred[:,2:]), dim = -1)
        return pred 
    
#-------------------------------------------------------------------------------------
# define training loop:
#-------------------------------------------------------------------------------------
def train_loop(dataloader, model, loss_fn, optimizer, device, batch_size):

    epoch_loss = 0.
    size = len(dataloader.dataset)
    # Set the model to training mode - important for batch normalization and dropout layers
    model.train()
    
    for batch, (X, y) in enumerate(dataloader):

        X = X.to(device)
        y = y.to(device)
        # Compute prediction and loss: Perform forward pass
        pred = model(X)
        # Compute loss
        loss = loss_fn(pred, y) # , sigmoid(y))

        # Backpropagation: Perform backward pass
        loss.backward()
        # Perform optimization
        optimizer.step()
        # Zero the gradients
        optimizer.zero_grad()
            
        # Epoch loss for TB
        epoch_loss += loss.item()
            
    return epoch_loss/((batch + 1)*batch_size)

#-------------------------------------------------------------------------------------
# test loop:
#-------------------------------------------------------------------------------------
def test_loop(dataloader, model, loss_fn, device, batch_size):
    # Set the model to evaluation mode - important for batch normalization and dropout layers
    model.eval()
    running_vloss = 0.0

    # Evaluating the model with torch.no_grad() ensures that no gradients are computed during test mode
    # also serves to reduce unnecessary gradient computations and memory usage for tensors with requires_grad=True
    with torch.no_grad():
        for batch, (X, y) in enumerate(dataloader):
            X = X.to(device)
            y = y.to(device)
            pred = model(X)
            vloss = loss_fn(pred, y) # , sigmoid(y))
            running_vloss += vloss.item()

    avg_vloss = running_vloss / ((batch + 1)*batch_size)
    return avg_vloss

def rev_zscore(pred, zscore):
    invar_mean = torch.unsqueeze(zscore[0, :], 0).expand(pred.size(0), -1)
    invar_std = torch.unsqueeze(zscore[1, :], 0).expand(pred.size(0), -1)

    return torch.add(torch.multiply(pred, invar_std), invar_mean)