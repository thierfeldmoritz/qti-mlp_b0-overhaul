#-------------------------------------------------------------------------------------
# base classes for QTIp_MLP: QTIp_Dataset, QTIp_MLP
# implementation of physics-informed, self-supervised QTIp_MLP
# corresponding methods and functions
# def of train and test loop
#-------------------------------------------------------------------------------------
# imports
import torch
from torch import nn
from torch.utils.data import Dataset
from torch.masked import masked_tensor

import nibabel as nib
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.pyplot import hist

from QTIp_tensor_math import *

torch.set_default_dtype(torch.float64)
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
# QTIp_Dataset class
class QTIp_Dataset(Dataset):
    '''
    prepare QTIp data and fit results for regression
    '''
    def __init__(self, nii_path, xps_path, mask_path, slice_ind = None):

        #--------------------------------------------------------
        # dw-signal input (.nii), affines for writing output:
        self.X, self.nii_affines = read_nii(nii_path)
        # self.X = sel_slices(self.X, 1, 23)
 
        #--------------------------------------------------------
        # b-tensor input (.mat):
        self.btens = read_mat(xps_path)
        # self.btens.requires_grad = False # so far btens no input to the nn

        #--------------------------------------------------------
        # read mask (.nii), if not present, fit all voxels
        if mask_path is not None:
            self.mask = read_mask_nii(mask_path)
        else:
            self.mask = self.create_dummy_mask()

        #--------------------------------------------------------
        # absorb bottom/top slices into mask, if specified:
        if slice_ind == None:
            self.slice_ind = [[0, self.X.size()[1]] for _ in range(self.X.size()[0])]
        else:
            self.slice_ind = slice_ind

        self.sel_slices()

    #-------------------------------------------------------------------------------------
    # Default methods:
    def __len__(self):
        return len(self.X)

    def __getitem__(self, batch):
        return self.X[batch], self.btens[batch]

    #-------------------------------------------------------------------------------------
    # Methods/data preparation:
    #-------------------------------------------------------------------------------------
    # masking:
    # edge slice exclusion
    # adapted to allow flexible exclusion of lower/upper slices per brain
    # ind[0]: 1st included slice, ind[1]: last included slice (0-based)
    def sel_slices(self):
        for i, ind in enumerate(self.slice_ind):
            self.mask[i, :ind[0], ...] = False
            self.mask[i, (ind[1] + 1) :, ...] = False

    def cat_inputs(self):
        # repclicate btens along missing dims to match X.size(),
        # then cat, not used unless btens becomes feature
        # dim order: (file/head, slice z, x, y, n_scan, 6)
        self.btens = self.btens[:, None, None, None,...].expand(-1, self.X.size()[1],self.X.size()[2],\
                                                        self.X.size()[3], -1, -1)
        # self.btens = self.btens[:, None, None, None,...].expand(self.btens.size()[0],self.X.size()[1],self.X.size()[2],self.X.size()[3], self.btens.size()[1], self.btens.size()[-1])
       
        # dummy dim for X
        self.X = self.X[..., None]
        # concatenate
        self.X = torch.cat((self.X, self.btens), dim=-1)
        print(self.X.size())

    def expand_btens(self):
        # repclicate btens along missing dims to match X.size(),
        # used if btens bypassed/no feature
        # dim order: (file/head, slice z, x, y, n_scan, 6)
        self.btens = self.btens[:, None, None, None,...].expand(-1, self.X.size()[1],self.X.size()[2],\
                                                        self.X.size()[3], -1, -1)
        # self.btens = self.btens[:, None, None, None,...].expand(self.btens.size()[0],self.X.size()[1],self.X.size()[2],self.X.size()[3], self.btens.size()[1], self.btens.size()[-1])

    def scale_btens(self, f_scale = 1e-9):
        self.btens = f_scale * self.btens

    def create_dummy_mask(self):
        return torch.ones(self.X.size()[:-1], dtype=torch.bool)

    def apply_masked_tensor(self):
        self.X = masked_tensor(self.X, self.mask[...,None].expand(-1,-1,-1,-1, self.X.size()[-1]))

    def apply_mask(self):
        self.X = self.X[self.mask]
        self.btens = self.btens[self.mask]
    
    def flatten_slice_dim(self):
        self.X = torch.flatten(self.X.contiguous(), end_dim=-2) # add dim if btens feature # masked tensor requires .contiguous()
        self.btens = torch.flatten(self.btens.contiguous(), end_dim=-3) # added dim
        self.mask = torch.flatten(self.mask.contiguous())

    #--------------------------------------------------------
    # brain-wise z-score normalization of dw-signal:
    def zscore_norm_input(self, disable = False):
        nan = float ('nan')   # use nans to track masked values

        if disable:
            # option to disable, convert back to normal tensor:
            self.X = (self.X.to_tensor(nan))
            return
        S_mean = torch.mean(self.X, dim=tuple(range(1, len(self.X.size()))), keepdim = True, dtype=torch.float64)
        S_std = torch.std(self.X, dim=tuple(range(1, len(self.X.size()))), keepdim = True)
        # masked tensors currently do not broadcast for elementwise operations.. convert back and forth:
        # print('\ns_mean =\n {} \nS_std =\n {}\n'.format(torch.squeeze(S_mean.to_tensor(nan)), torch.squeeze(S_std.to_tensor(nan))))
        self.X = (self.X.to_tensor(nan) - S_mean.to_tensor(nan)) / S_std.to_tensor(nan)   # regular Tensors will broadcast

    #--------------------------------------------------------
    # brain-wise min-max normalization input signal:
    def min_max_norm_input(self):
        nan = float ('nan')    # use nans to track masked values

        S_min = torch.amin(self.X, dim=tuple(range(1, len(self.X.size()))), keepdim = True)
        S_max = torch.amax(self.X, dim=tuple(range(1, len(self.X.size()))), keepdim = True)

        # masked tensors currently do not broadcast for elementwise operations.. convert back and forth:
        self.X = (self.X.to_tensor(nan) - S_min.to_tensor(nan)) / (S_max.to_tensor(nan) - S_min.to_tensor(nan))   # regular Tensors will broadcast

    #--------------------------------------------------------
    # brain-wise max normalization input signal:
    def max_norm_input(self):
        nan = float ('nan')    # use nans to track masked values

        S_max = torch.amax(self.X, dim=tuple(range(1, len(self.X.size()))), keepdim = True)

        # masked tensors currently do not broadcast for elementwise operations.. convert back and forth:
        self.X = (self.X.to_tensor(nan)) / (S_max.to_tensor(nan))   # regular Tensors will broadcast
        

    def take_log_signal(self):
        # compute the log signal
        # only use after removing zero and negative values
        self.X = torch.log(self.X)
        #  in matlab they take real() and then filter out inf vals...

    def zscore_norm_btens(self):
        # analogous to zscore_norm_input(), btens not masked_tensor
        S_mean = torch.mean(self.btens, dim=tuple(range(1, len(self.btens.size()))), keepdim = True, dtype=torch.float64)
        S_std = torch.std(self.btens, dim=tuple(range(1, len(self.btens.size()))), keepdim = True)
        self.btens = (self.btens - S_mean) / S_std
        print(torch.std(self.btens[0]))

    def thresh_neg_vals(self):
        self.X[self.X < 0] = 0 # basically ReLU lol

    def mask_nan_vals(self):
        # method to remove nan values from input and labels
        # useful if clamping of extreme values by nan masking is used
        # btens in there, too, for saftey, only use after self.expand_btens()
        mask_X = torch.count_nonzero(torch.isnan(self.X), dim=-1)
        mask_bt = torch.count_nonzero(torch.isnan(self.btens), dim=(-1,-2)) # highly optional, perhaps remove
        mask = torch.logical_and((mask_X == 0), (mask_bt == 0))

        self.mask = torch.logical_and(self.mask, mask)

    def mask_zero_vals(self):
        # method to remove zero values if log signal should be calculated
        # only if no normalization is used, since it introduces neg. values inevitably
        mask = torch.count_nonzero(self.X, dim=-1)
        mask = self.X.size()[-1] - mask
        mask = mask == 0

        self.mask = torch.logical_and(self.mask, mask)
        # self.mask = self.mask[mask] # just 2 be safe, only if masked the mask

    def drop_b0(self):
        # do this before normalization and expansion of btens!
        self.X = self.X[..., 1:]
        self.btens = self.btens[:, 1:, :]
        print(self.X.size())
        print(self.btens.size())


#-------------------------------------------------------------------------------------
# Functions:
#-------------------------------------------------------------------------------------
# file reading functions:
#--------------------------------------------------------
# dw-signal input as .nii
# always pass list as file_path, even when only one file
def read_nii(file_path):
    if isinstance(file_path, list):
        data = []
        nii_affines = []
        for path in file_path:
            img = nib.load(path)
            data.append(img.get_fdata())
            nii_affines.append(img.affine)
        data = np.asarray(data, dtype=np.float64) # check if this preserves dimensions! changed dtype from 64 -> 32
    else:
        raise Exception("file_path argument has to be of type list.")
    # dim order: (file/head, slice z, x, y, n_scan)
    return torch.permute(torch.from_numpy(data), (0, 3, 1, 2, 4)), nii_affines

def read_mat(file_path):
    # always pass list as file_path, even when only one file
    # this is being recycled to load xps.mat, not dps.mat
    if isinstance(file_path, list):
        btens = []
        for path in file_path:
            container = sio.loadmat(path)
            btens.append(container['xps']['bt'][0,0])

        btens = np.asarray(btens, dtype=np.float64) # changed dtype from 64 -> 32
        # dim order: (file/head , n_scan, len(btens))
    else:
        raise Exception("file_path argument has to be of type list.")
    return torch.from_numpy(btens) # try this, btens not an input to opt.

#--------------------------------------------------------
# binary brain mask input as .nii
# always pass list as file_path, even when only one file
def read_mask_nii(file_path):
    if isinstance(file_path, list):
        data = []
        for path in file_path:
            img = nib.load(path)
            data.append(img.get_fdata())
        data = np.asarray(data, dtype=bool)
    else:
        raise Exception("file_path argument has to be of type list.")
    return torch.permute(torch.from_numpy(data), (0, 3, 1, 2))

# def sel_slices(data, start, end):
#     data = data[:, start:end, ...]
#     return data

def plot_hist(data, file_index, last_index, flip=False):
    fig_list = []
    if not flip:
        for a, ind_1 in enumerate(file_index):
            fig_list.append((plt.subplots()))
            for b, ind_2 in enumerate(last_index):
                fig_list[a][1].hist(torch.flatten(data[ind_1, :, :, :, ind_2].contiguous()), bins = 1000, label='file_{}_{}'.format(ind_1, ind_2), alpha = 0.75)
            fig_list[a][1].legend(loc='best', frameon=False)
            fig_list[a][1].set_ylabel(r'Ocurrences')
            fig_list[a][1].set_xlabel(r'Value')
    else:
        for b, ind_2 in enumerate(last_index):
            fig_list.append((plt.subplots()))
            for a, ind_1 in enumerate(file_index):
                fig_list[b][1].hist(torch.flatten(data[ind_1, :, :, :, ind_2].contiguous()), bins = 1000, label='file_{}_{}'.format(ind_1, ind_2), alpha = 0.75)
            fig_list[b][1].legend(loc='best', frameon=False)
            fig_list[b][1].set_ylabel(r'Ocurrences')
            fig_list[b][1].set_xlabel(r'Value')



#-------------------------------------------------------------------------------------
#-------------------------------------------------------------------------------------
# QTIp_MLP class
#-------------------------------------------------------------------------------------
class QTIp_MLP(nn.Module):
    def __init__(self, n_scans, n_invars=28, final_sigmoid=False, init_weights=False):
        super().__init__()
        self.n_scans = n_scans
        self.n_invars = n_invars
        self.final_sigmoid = final_sigmoid
        #--------------------------------------------------------
        self.layers = nn.Sequential()

        linear_ReLU_stack = [
            nn.Linear(self.n_scans, 2*n_scans), 
            nn.ReLU(),
            nn.Linear(2*n_scans, 4*n_scans),
            nn.ReLU(),
            nn.Linear(4*n_scans, 2*n_scans), 
            nn.ReLU(),
            nn.Linear(2*n_scans, n_invars),
            ]
        
        for layer in linear_ReLU_stack:
            self.layers.append(layer)
        # if self.final_sigmoid:
        #     self.layers.append(nn.Sigmoid())

        if init_weights:
            self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=1e-6)
            if module.bias is not None:
                module.bias.data.normal_(mean=0.0, std=1e-7)
                # module.bias.data.zero_()


    def forward(self, x):
        if not self.final_sigmoid:
            return self.layers(x)
        else:
            pred = self.layers(x)

            # return torch.cat((torch.unsqueeze(pred[:,0]*3000, dim=-1), pred[:,1:4]*100, (pred[:,4:7] - 0.5)*200,\
            #                 (pred[:,7:13])*100, (pred[:,13:] - 0.5)*200), dim = -1)

            # # abs vllt. besser als ReLU? nope..
            # return torch.cat((torch.unsqueeze(torch.abs(pred[:,0]), dim=-1), (torch.abs(pred[:,1:4])), pred[:,4:7],\
            #                 (torch.abs(pred[:,7:13])), pred[:,13:]), dim = -1)
        
            # #hau mal den sigmoid direkt hier nur auf die entsprechenden Elemente...
            sigm = nn.Sigmoid()
            return torch.cat((torch.unsqueeze((pred[:,0]), dim=-1), sigm(pred[:,1:4])*5, pred[:,4:7],\
                            (sigm(pred[:,7:13])), pred[:,13:]), dim = -1)
        
            # hau mal den sigmoid direkt hier nur auf die entsprechenden Elemente...
            # return torch.cat((torch.unsqueeze(pred[:,0], dim=-1), pred[:,1:4]*5, (pred[:,4:7] - 0.5)*5,\
            #                 (pred[:,7:13]), (pred[:,13:] - 0.5)), dim = -1)

            # return torch.cat((torch.unsqueeze(pred[:,0], dim=-1), pred[:,1:4]*5, (pred[:,4:7] - 0.5)*5,\
            #                 (pred[:,7:13]), (pred[:,13:] - 0.5)), dim = -1)
        
            # return torch.cat((torch.unsqueeze(pred[:,0]-0.5, dim=-1), pred[:,1:4]*5, (pred[:,4:7] - 0.5)*5,\
            #                 (pred[:,7:13])*4e-5, (pred[:,13:] - 0.5)*2e-5), dim = -1)

            # return torch.cat((torch.unsqueeze(pred[:,0]*1200, dim=-1), pred[:,1:4]*5, (pred[:,4:7] - 0.5)*10,\
            #                 (pred[:,7:13])*1e-9, (pred[:,13:] - 0.5)*2e-9), dim = -1)
    
            # ReLU = nn.ReLU(); sigm = nn.Sigmoid()
            # return torch.cat((torch.unsqueeze(sigm(pred[:,0]), dim=-1)*3000, ReLU(pred[:,1:4]), pred[:,4:7], ReLU(pred[:,7:13]), pred[:,13:]), dim = -1)
            
        # return torch.cat((torch.unsqueeze(pred[:,0]*1200, dim=-1), pred[:,1:4]*2, (pred[:,4:7])*2,\
        #                  (pred[:,7:13])*2e-8, (pred[:,13:] - 0.5)*2e-8), dim = -1)

    


        # must adequately scale logits after sigmoid activation! how to choose these numbers?

        # return torch.cat((torch.unsqueeze(pred[:,0]*1000, dim=-1), pred[:,1:4]*2e-9, (pred[:,4:7] - 0.5)*2e-9,\
        #                  (pred[:,7:13])*1e-18, (pred[:,13:] - 0.5)*1e-18), dim = -1)


#-------------------------------------------------------------------------------------
#-------------------------------------------------------------------------------------
# Training loop:
#-------------------------------------------------------------------------------------
def train_loop(dataloader, model, loss_fn, optimizer, device, batch_size, log_S=False,\
                comp_signal=False, comp_factor=0.1):
    """
    Trains the model for one epoch using the given dataloader, loss function, and optimizer.

    Keyword Args:   
        log_S (bool, optional): Whether to take the logarithm of the input signal. Defaults to False.
        comp_signal (bool, optional): Whether to compute the composite signal, for manually weighting
        optimization of d vs c. Defaults to False.
        comp_factor (float, optional): The weighting factor for d in the composite signal. Defaults to 0.1.

    Args:
        dataloader (torch.utils.data.DataLoader): The dataloader containing the training data.
        model (torch.nn.Module): The model to be trained.
        loss_fn (torch.nn.Module): The loss function used to compute the loss.
        optimizer (torch.optim.Optimizer): The optimizer used to update the model's parameters.
        device (torch.device): The device on which the model and data are located.
        batch_size (int): The batch size used during training.

    Returns:
        float: The average loss per sample over the entire training set.
    """

    # running_loss = 0.
    # last_loss = 0.
    epoch_loss = 0.
    # size = len(dataloader.dataset)
    # relu = torch.nn.ReLU()
    # Set the model to training mode
    model.train()
    
    
    for batch, (X, btens) in enumerate(dataloader):

        X = X.to(device)
        btens = btens.to(device)
        # Compute prediction and loss
        # Perform forward pass
        pred = model(X)
# --------------------------------------------------------------------------------------------------------------
        # # estimate signal
        # X_pred = dw_signal(pred, btens, log_S)
        if comp_signal:
            # estimate signal: composite (weighting):
            X_pred_d = dw_signal(pred, btens, detach_c=True, log_S=log_S)
            X_pred_c = dw_signal(pred, btens, detach_d=True, log_S=log_S)
            X_pred = comp_factor * X_pred_d + (1 - comp_factor) * X_pred_c
        else:
            # estimate signal
            X_pred = dw_signal(pred, btens, log_S=log_S)

        # Compute loss: discriminate against input signal
        loss = loss_fn(X_pred, X) # torch.log(X)

        # loss = loss_fn(X_pred,  torch.log(X)) # X
# --------------------------------------------------------------------------------------------------------------
        # loss = loss_fn(X, btens, pred) # torch.log(X)

        # Backpropagation
        # Perform backward pass
        loss.backward()
        # Perform optimization
        optimizer.step()
        # Zero the gradients
        optimizer.zero_grad()
            
        # Gather data and report
        # running_loss += loss.item()
        epoch_loss += loss.item()
        # if batch*batch_size % 3000 == 0:
        #     last_loss = running_loss / 3000 # loss per sample
        #     # print('  sample {} loss: {}'.format((batch + 1)*batch_size, last_loss))
        #     # tb_x = epoch_index * len(dataloader) + batch + 1
        #     # tb_writer.add_scalar('Loss/train', last_loss, tb_x)
        #     running_loss = 0.
            
    return epoch_loss/((batch + 1)*batch_size)

#-------------------------------------------------------------------------------------
#-------------------------------------------------------------------------------------
# test loop:
#-------------------------------------------------------------------------------------
def test_loop(dataloader, model, loss_fn, device, batch_size, log_S=False):
    # Set the model to evaluation mode
    model.eval()
    # relu = torch.nn.ReLU()
    running_vloss = 0.0

    # Evaluating the model with torch.no_grad() ensures that no gradients are computed during test mode
    # also serves to reduce unnecessary gradient computations and memory usage for tensors with requires_grad=True
    with torch.no_grad():
        for batch, (X, btens) in enumerate(dataloader):
            X = X.to(device)
            btens = btens.to(device)

            pred = model(X)
            # pred = torch.cat((relu(pred[:,:4]), pred[:,4:7], relu(pred[:,7:13]), pred[:,13:]), dim = -1)

# --------------------------------------------------------------------------------------------------------------
            X_pred = dw_signal(pred, btens, log_S=log_S)

            vloss = loss_fn(X_pred, X) # torch.log(X)            
            # vloss = loss_fn(X_pred, torch.log(X)) 
# --------------------------------------------------------------------------------------------------------------
            # vloss = loss_fn(X,btens ,pred)

            running_vloss += vloss

            # test_loss += loss_fn(pred, y).item()
    # print(batch)
    return running_vloss / ((batch + 1)*batch_size)
