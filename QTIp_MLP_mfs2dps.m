function QTIp_MLP_mfs2dps(mfs_fn, nii_path)
% main function configuring and executing the QTI+ fit

if nargin == 0
    mfs_fn = '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Results/fit_results/QTIp_MLP/QTIp_MLP_p12_L2_Sigmoid_rescaled_2_mfs_pred.mat';
    nii_path = '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Results/fit_results/QTIp_MLP/QTIp_MLP_p12_L2_Sigmoid_rescaled_2_prediction.nii';
end

dps_id = 'dps_P12_BASELINE';

% intermingle with mdm framework to adopt some functionality later
opt   = mdm_opt();
opt   = dtd_covariance_opt(opt);

[pn, ~, ~] = fileparts(mfs_fn);
% as a quick fix: load the .nii to grab the header..
[~, h] = mdm_nii_read(nii_path);

% there might have to be a unit conversion due to the btens scaling...
mfs = load(mfs_fn, 'mfs');
mfs = double(mfs.mfs);
mfs(isnan(mfs))=0;

% have to rescale i.o.t. get the units right:
mfs(:,:,:, 2:7) = mfs(:,:,:, 2:7) * 1e-9;
% mfs(:,:,:, 8:end) = mfs(:,:,:, 8:end) * 1e-18;
dps = compute_invariants(mfs);
dps.nii_h = h;

%% adapt to mdm naming conventions
oldnames = {'K_bulk', 'K_shear'};
newnames = {'MKi', 'MKa'};
for name_ind=1:numel(oldnames)
  dps.(newnames{name_ind}) = dps.(oldnames{name_ind}) ;
end

dps_fn = [pn '/dps_pred', '.mat'];
save(dps_fn, 'dps');

%% save parameter maps to .nii
fn_out = fullfile(pn, dps_id);
out_fn = mdm_param2nii(dps_fn, fn_out, opt.dtd_covariance, opt); 