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
    def __init__(self, nii_path, xps_path, mask_path, invar_keys = ['s0', 'MD', 'FA', 'uFA', 'C_MD']):
        self.invar_keys = invar_keys
        self.X, self.nii_affines = read_nii(nii_path)
        self.X = sel_slices(self.X, 1, 23)
        self.btens = read_mat(xps_path)
        self.mask = sel_slices(read_mask_nii(mask_path), 1, 23)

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


    def apply_masked_tensor(self):
        self.X = masked_tensor(self.X, self.mask[...,None].expand(-1,-1,-1,-1, self.X.size()[-1]))

    def apply_mask(self):
        self.X = self.X[self.mask]
        self.btens = self.btens[self.mask]
    
    def flatten_slice_dim(self):
        self.X = torch.flatten(self.X.contiguous(), end_dim=-2) # add dim if btens feature # masked tensor requires .contiguous()
        self.btens = torch.flatten(self.btens.contiguous(), end_dim=-3) # added dim
        self.mask = torch.flatten(self.mask.contiguous())

    def zscore_norm_input(self):
        S_mean = torch.mean(self.X, dim=tuple(range(1, len(self.X.size()))), keepdim = True, dtype=torch.float32)
        S_std = torch.std(self.X, dim=tuple(range(1, len(self.X.size()))), keepdim = True)

        # masked tensors currently do not broadcast for elementwise operations.. convert back and forth:
        nan = float ('nan')   # use nans to track masked values

        self.X = (self.X.to_tensor(nan) - S_mean.to_tensor(nan)) / S_std.to_tensor(nan)   # regular Tensors will broadcast
        # self.X = masked_tensor(self.X, ~self.X.isnan())   # convert back to MaskedTensor - removed!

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

        btens = np.asarray(btens, dtype=np.float32) # changed dtype from 64 -> 32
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
        data = np.asarray(data, dtype=bool)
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
    def __init__(self, n_scans, n_invars=28):
        super().__init__()
        self.n_scans = n_scans
        self.n_invars = n_invars
        self.layers = nn.Sequential(
            nn.Linear(self.n_scans, 2*n_scans), 
            nn.ReLU(),
            nn.Linear(2*n_scans, 4*n_scans),
            nn.ReLU(),
            nn.Linear(4*n_scans, 2*n_scans), 
            nn.ReLU(),
            nn.Linear(2*n_scans, n_invars),
        )

    def forward(self, x):
        return self.layers(x)
    

#-------------------------------------------------------------------------------------
# define training loop:
def train_loop(dataloader, model, loss_fn, optimizer, device, batch_size): # , epoch_index, tb_writer

    running_loss = 0.
    last_loss = 0.
    epoch_loss = 0.
    size = len(dataloader.dataset)
    # Set the model to training mode
    model.train()
    
    for batch, (X, btens) in enumerate(dataloader):

        X = X.to(device)
        btens = btens.to(device)
        # Compute prediction and loss
        # Perform forward pass
        pred = model(X)

        # how to enforce the non negativity of diag elems?

        # insert tensor computations here
        # estimate signal

        X_pred = dw_signal(pred, btens)

        # Compute loss: discriminate against input signal
        loss = loss_fn(X_pred, X)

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
    # Set the model to evaluation mode
    model.eval()
    running_vloss = 0.0

    # Evaluating the model with torch.no_grad() ensures that no gradients are computed during test mode
    # also serves to reduce unnecessary gradient computations and memory usage for tensors with requires_grad=True
    with torch.no_grad():
        for batch, (X, btens) in enumerate(dataloader):
            X = X.to(device)
            btens = btens.to(device)
            pred = model(X)
            vloss = loss_fn(pred, X)
            running_vloss += vloss


            # test_loss += loss_fn(pred, y).item()
    # print(batch)
    avg_vloss = running_vloss / ((batch + 1)*batch_size)
    return avg_vloss

#-------------------------------------------------------------------------------------
# calculate diffusion weighted signal (2nd order cumulant expansion):
def dw_signal(qti_params, btens):

    S_0 = qti_params[:, 0]
    btens_2 = convert_1x6_to_1x21_3D(btens)
    L = pred_1x6_to_3x3(qti_params)
    gamma = pred_1x21_to_6x6(qti_params)
    d = convert_3x3_to_1x6(rev_cholesky_factorization(L))
    c = convert_6x6_to_1x21(rev_cholesky_factorization(gamma))

    pred_Signal = S_0[:, None]*np.exp(-voigt_inner_product(btens, d[:, None, :])+ 0.5 * voigt_inner_product(btens_2, c[:, None, :]))

    return pred_Signal

#-------------------------------------------------------------------------------------
# 'reverse cholesky factorization'
def rev_cholesky_factorization(P):
    # we build lower traingular matrix here, so transposed goes 2nd
    return np.matmul(P, P.transpose(0,2,1))

#-------------------------------------------------------------------------------------
# helper function: convert 1x6_to_3x3 (3D) (arbitrary order! not Voigt):
def pred_1x6_to_3x3(pred):
    L = np.zeros((np.shape(pred)[0], 3, 3))
    for i in range(3):
        L[:,i,i] = pred[:, 1+i]
    # L[:,0,0] = pred[:, 1]; L[:,1,1] = pred[:, 2]; L[:,2,2] = pred[:, 3]
    L[:,1,0] = pred[:, 4]; L[:,2,0] = pred[:, 5]; L[:,2,1] = pred[:, 6]
    return L

#-------------------------------------------------------------------------------------
# helper function: convert prediction 1x21_to_6x6 (3D) (arbitrary order! not Voigt):
def pred_1x21_to_6x6(pred):
    gamma = np.zeros((np.shape(pred)[0], 6, 6))
    # fill diagonal
    for i in range(6):
        gamma[:,i,i] = pred[:, 7+i]
    for i in range(5):
        gamma[:,i+1,0] = pred[:, 13 + i]
    for i in range(4):
        gamma[:,i+2,1] = pred[:, 18 + i]
    for i in range(3):
        gamma[:,i+3,2] = pred[:, 22 + i]
    for i in range(2):
        gamma[:,i+4,3] = pred[:, 25 + i]
    gamma[:,5,4] = pred[:, 27]
    return gamma

#-------------------------------------------------------------------------------------
# helper function: convert_3x3_to_1x6 (3D) (Voigt):
def convert_3x3_to_1x6(D):
    if not np.shape(D)[1:] == (3,3):
        raise Exception("Tensor has wrong shape for Voigt notation.")
    f = np.sqrt(2)
    xx = D[:,0,0]; yy = D[:,1,1]; zz = D[:,2,2]
    xy = f * D[:,0,1]; xz = f * D[:,0,2]; yz = f *  D[:,1,2]
    return np.stack((xx, yy, zz, xy, xz, yz), axis=-1)

#-------------------------------------------------------------------------------------
# helper function: convert_3x3_to_1x6 (3D) (Voigt):
def convert_6x6_to_1x21(C):
    if not np.shape(C)[1:] == (6,6):
        raise Exception("Tensor has wrong shape for Voigt notation.")
    f = np.sqrt(2)

    xxxx = C[:,0,0]; yyyy = C[:,1,1]; zzzz = C[:,2,2]

    xxyy = f * C[:,0,1]; xxzz = f * C[:,0,2]; yyzz = f * C[:,1,2]

    xxyz = f * C[:,0,5]; yyxz = f * C[:,1,4]; zzxy = f * C[:,2,3]
    xxxy = f * C[:,0,3]; xxxz = f * C[:,0,4]; yyxy = f * C[:,1,3]
    yyyz = f * C[:,1,5]; zzxz = f * C[:,2,4]; zzyz = f * C[:,2,5]

    xyxy = C[:,3,3]; xzxz = C[:,4,4]; yzyz = C[:,5,5]

    xyxz = f * C[:,3,4]; xyyz = f * C[:,3,5]; xzyz = f * C[:,4,5]
    
    return np.stack((xxxx, yyyy, zzzz, xxyy, xxzz, yyzz, xxyz, yyxz,\
                     zzxy, xxxy, xxxz, yyxy, yyyz, zzxz, zzyz, xyxy,\
                        xzxz, yzyz, xyxz, xyyz, xzyz), axis=-1)

#-------------------------------------------------------------------------------------
# helper function: outer product on Voigt tensor (2D):
def convert_1x6_to_1x21(n2):
    xx = n2[:, 0]
    yy = n2[:, 1]
    zz = n2[:, 2]
    xy = n2[:, 3]
    xz = n2[:, 4]
    yz = n2[:, 5]

    t = np.zeros((len(n2), 21))

    t[:, 0:3] = np.sqrt(1) * np.column_stack((xx * xx, yy * yy, zz * zz))
    t[:, 3:6] = np.sqrt(2) * np.column_stack((xx * yy, xx * zz, yy * zz))
    t[:, 6:9] = np.sqrt(2) * np.column_stack((xx * yz, yy * xz, zz * xy))
    t[:, 9:11] = np.sqrt(2) * np.column_stack((xx * xy, xx * xz))
    t[:, 11:13] = np.sqrt(2) * np.column_stack((yy * xy, yy * yz))
    t[:, 13:15] = np.sqrt(2) * np.column_stack((zz * xz, zz * yz))
    t[:, 15:18] = np.sqrt(1) * np.column_stack((xy * xy, xz * xz, yz * yz))
    t[:, 18:21] = np.sqrt(2) * np.column_stack((xy * xz, xy * yz, xz * yz))

    return t
#-------------------------------------------------------------------------------------
# helper function: outer product on Voigt tensor, but vectorized for 3D input:
def convert_1x6_to_1x21_3D(n2):

    n2_shape = np.shape(n2)
    if n2_shape[-1] != 6:
        raise Exception("Voigt notation tensor has wrong shape along dimension 2.")
    elif len(n2_shape) == 2:
        n2 = n2[None, :]
        n2_shape = np.shape(n2)
    elif len(n2_shape) == 1:
        n2 = n2[None, None, :]
        n2_shape = np.shape(n2)
    elif len(n2_shape) > 3:
        raise Exception("Voigt notation tensor has number of dimensions > 3")

    xx = n2[:, :, 0]
    yy = n2[:, :, 1]
    zz = n2[:, :, 2]
    xy = n2[:, :, 3]
    xz = n2[:, :, 4]
    yz = n2[:, :, 5]

    t = np.zeros((n2_shape[0], n2_shape[1], 21))

    t[:, :, 0:3] = np.sqrt(1) * np.stack((xx * xx, yy * yy, zz * zz), axis=-1)
    t[:, :, 3:6] = np.sqrt(2) * np.stack((xx * yy, xx * zz, yy * zz), axis=-1)
    t[:, :, 6:9] = np.sqrt(2) *  np.stack((xx * yz, yy * xz, zz * xy), axis=-1)
    t[:, :, 11:13] = np.sqrt(2) * np.stack((yy * xy, yy * yz), axis=-1)
    t[:, :, 13:15] = np.sqrt(2) * np.stack((zz * xz, zz * yz), axis=-1)
    t[:, :, 15:18] = np.sqrt(1) * np.stack((xy * xy, xz * xz, yz * yz), axis=-1)
    t[:, :, 18:21] = np.sqrt(2) * np.stack((xy * xz, xy * yz, xz * yz), axis=-1)

    return np.squeeze(t)

def tm_6x6_to_1x21(a):
    t = np.array(a)  # Convert t to a NumPy array if it's not already
    if not np.shape(t) == (6, 6):
        raise Exception("Tensor has wrong dimensions.")

    t1 = np.sqrt(1) * np.array([t[0, 0], t[1, 1], t[2, 2]])
    t2 = np.sqrt(2) * np.array([t[0, 1], t[0, 2], t[1, 2]])
    t3 = np.sqrt(2) * np.array([t[0, 5], t[4, 1], t[3, 2]])  # xxyz, yyxz, zzxy
    t4 = np.sqrt(2) * np.array([t[0, 3], t[0, 4], t[1, 3]])
    t5 = np.sqrt(2) * np.array([t[1, 5], t[2, 4], t[2, 5]])
    t6 = np.sqrt(1) * np.array([t[3, 3], t[4, 4], t[5, 5]])
    t7 = np.sqrt(2) * np.array([t[3, 4], t[3, 5], t[4, 5]])

    t = np.concatenate((t1, t2, t3, t4, t5, t6, t7))

    return t

def voigt_inner_product(a,b):
    return np.sum(np.multiply(a,b), axis = -1)

def voigt_outer_product(a,b):
    return np.outer(a,b)
