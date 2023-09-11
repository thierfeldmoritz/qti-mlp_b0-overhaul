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
from torch.masked import masked_tensor, as_masked_tensor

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
# QTIp_Dataset class
class QTIp_Dataset(Dataset):
    '''
    prepare QTI data and fit results for regression
    '''
    def __init__(self, nii_path, xps_path, mask_path, invar_keys = ['s0', 'MD', 'FA', 'uFA', 'C_MD']): #, 'uFA', 'C_MD' ,   'uFA', 'C_MD' ,  transform=None, target_transform=None):
        self.invar_keys = invar_keys
        self.X, self.nii_affines = read_nii(nii_path)
        self.X = sel_slices(self.X, 1, 23)
        self.btens = read_mat(xps_path) # hier vorher 15???
        # self.y = sel_slices(self.y, 5, 13) # hier vorher 15???
        self.mask = sel_slices(read_mask_nii(mask_path), 1, 23)
        # ds_train.mask_X = ds_train.mask[...,None].expand(-1,-1,-1,-1, self.X.size()[-1])
        # self.mask_y = self.mask[...,None].expand(-1,-1,-1,-1, self.y.size()[-1])

        # self.transform = transform
        # self.target_transform = target_transform

    def __len__(self):
        return len(self.X)

    def __getitem__(self, batch):
        return self.X[batch], self.btens[batch]
    
    def cat_inputs(self):
        # repclicate btens along missing dims to match X.size(),
        # then cat, not used unless btens becomes feature
        # dim order: (file/head, slice z, x, y, n_scan, 6)
        self.btens = self.btens[:, None, None, None,...].expand(-1, self.X.size()[1],self.X.size()[2],\
                                                        self.X.size()[3], -1, -1)
        # self.btens = self.btens[:, None, None, None,...].expand(self.btens.size()[0],self.X.size()[1],self.X.size()[2],self.X.size()[3], self.btens.size()[1], self.btens.size()[-1])
       
        print(self.btens.size())
        # dummy dim for X
        self.X = self.X[..., None]
        print(self.X.size())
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
       
        print(self.btens.size())


    def apply_masked_tensor(self):
        self.X = masked_tensor(self.X, self.mask[...,None].expand(-1,-1,-1,-1, self.X.size()[-1]))

    def apply_mask(self):
        self.X = self.X[self.mask]
        self.btens = self.btens[self.mask]
    
    def flatten_slice_dim(self):
        self.X = torch.flatten(self.X.contiguous(), end_dim=-2) # add dim if btens feature # masked tensor requires .contiguous()
        self.btens = torch.flatten(self.btens.contiguous(), end_dim=-3)
        self.mask = torch.flatten(self.mask.contiguous())
        # self.mask_X = torch.flatten(self.mask_X.contiguous(), end_dim=-2)
        # self.mask_y = torch.flatten(self.mask_y.contiguous(), end_dim=-2)

    def zscore_norm_input(self):
        S_mean = torch.mean(self.X, dim=tuple(range(1, len(self.X.size()))), keepdim = True, dtype=torch.float32)
        S_std = torch.std(self.X, dim=tuple(range(1, len(self.X.size()))), keepdim = True)

        # masked tensors currently do not broadcast for elementwise operations.. convert back and forth:
        nan = float ('nan')   # use nans to track masked values

        self.X = (self.X.to_tensor(nan) - S_mean.to_tensor(nan)) / S_std.to_tensor(nan)   # regular Tensors will broadcast
        # self.X = masked_tensor(self.X, ~self.X.isnan())   # convert back to MaskedTensor - removed!

        # self.X = (self.X - S_mean[:, None, None,]) / STD[:, None, None]
        # self.X = (self.X - S_mean) / S_std
        # norm = transforms.Normalize(S_mean, S_std)
        # normX = norm(self.X)
        # print(self.X.size())
        # self.X = norm(self.X)

    def thresh_neg_vals(self):
        self.X[self.X < 0.0] = 0.0 # basically ReLU lol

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

def read_mat(file_path):
    # always pass list as file_path, even when only one file
    # this is being recycled to load xps.mat, not dps.mat
    if isinstance(file_path, list):
        btens = []
        for path in file_path:
            container = sio.loadmat(path)
            btens.append(container['xps']['bt'][0,0])

        btens = np.asarray(btens, dtype=np.float32) # check if this preserves dimensions! changed dtype from 64 -> 32
        # dim order: (file/head, n_scan, len(btens))
    else:
        raise Exception("file_path argument has to be of type list.")
    return torch.from_numpy(btens)

def read_mask_nii(file_path):
    # always pass list as file_path, even when only one file
    # eventually list content of dir or so
    if isinstance(file_path, list):
        data = []
        for path in file_path:
            img = nib.load(path)
            data.append(img.get_fdata())
        data = np.asarray(data, dtype=bool) # check if this preserves dimensions!
    # else:
    #     img = nib.load(path)
    #     data.append(img.get_fdata())
    # dim order: (file/head, slice z, x, y)
    else:
        raise Exception("file_path argument has to be of type list.")
    return torch.permute(torch.from_numpy(data), (0, 3, 1, 2))

def sel_slices(data, start, end):
    data = data[:, start:end, ...]
    return data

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
# QTI_MLP class
class QTIp_MLP(nn.Module):
    def __init__(self, n_scans, n_invars):
        super().__init__()
        self.n_scans = n_scans
        self.n_invars = n_invars
        # self.flatten = nn.Flatten() # necessary?
        self.layers = nn.Sequential(
            nn.Linear(self.n_scans, 108), # 150
            nn.ReLU(),
            nn.Linear(108, 216), # 150, 150
            nn.ReLU(),
            nn.Linear(216, 108), # 150, 150
            nn.ReLU(),
            nn.Linear(108, n_invars), # 150
        )

    def forward(self, x):
        # x = self.flatten(x) # necessary?
        return self.layers(x)
    

#-------------------------------------------------------------------------------------
# define training loop:
def train_loop(dataloader, model, loss_fn, optimizer, device, batch_size): # , epoch_index, tb_writer

    running_loss = 0.
    last_loss = 0.
    epoch_loss = 0.
    size = len(dataloader.dataset)
    # Set the model to training mode - important for batch normalization and dropout layers
    # Unnecessary in this situation but added for best practices
    model.train()
    
    for batch, (X, y) in enumerate(dataloader):

        X = X.to(device)
        y = y.to(device)
        # Compute prediction and loss
        # Perform forward pass
        pred = model(X)
        # Compute loss
        loss = loss_fn(pred, y)

        # Backpropagation
        # Perform backward pass
        loss.backward()
        # Perform optimization
        optimizer.step()
        # Zero the gradients
        optimizer.zero_grad()
            
        # Gather data and report
        running_loss += loss.item()
        epoch_loss += loss.item()
        if batch*batch_size % 3000 == 0:
            last_loss = running_loss / 3000 # loss per sample
            # print('  sample {} loss: {}'.format((batch + 1)*batch_size, last_loss))
            # tb_x = epoch_index * len(dataloader) + batch + 1
            # tb_writer.add_scalar('Loss/train', last_loss, tb_x)
            running_loss = 0.
            
    return epoch_loss/((batch + 1)*batch_size)

#-------------------------------------------------------------------------------------
# define test loop:
def test_loop(dataloader, model, loss_fn, device, batch_size):
    # Set the model to evaluation mode - important for batch normalization and dropout layers
    # Unnecessary in this situation but added for best practices
    model.eval()
    running_vloss = 0.0

    # Evaluating the model with torch.no_grad() ensures that no gradients are computed during test mode
    # also serves to reduce unnecessary gradient computations and memory usage for tensors with requires_grad=True
    with torch.no_grad():
        for batch, (X, y) in enumerate(dataloader):
            X = X.to(device)
            y = y.to(device)
            pred = model(X)
            vloss = loss_fn(pred, y)
            running_vloss += vloss


            # test_loss += loss_fn(pred, y).item()
    # print(batch)
    avg_vloss = running_vloss / ((batch + 1)*batch_size)
    return avg_vloss