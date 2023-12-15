function QTIp_MLP_mfs2dps(mfs_fn, nii_path)
% main function configuring and executing the QTI+ fit

if nargin == 0
    mfs_fn = '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Results/fit_results/QTIp_MLP/Test_run_2/QTIp_MLP_P2_L2_no_sigmoid_no_scale_comp_4_weight_init_float_64_20231215_17h_ep50_LR1e-04_bs64_mfs_pred.mat';
    nii_path = '/Users/olivergoedicke/Documents/Uni/Master_Ph/MA/Results/fit_results/QTIp_MLP/Test_run_2/QTIp_MLP_P4_L2_Sigmoid_scaled_20231213_18h_ep50_LR1e-04_bs64_prediction.nii';
end

[~,  dps_id, ~] = fileparts(mfs_fn);
% dps_id = 'dps_P2_test_run';
% dps_id = strcat(dps_id,'_noscale');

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
mfs(:,:,:, 2:7) = mfs(:,:,:, 2:7) * 1e-9; % if removed, sigmoid & scaling dont work no more
% mfs(:,:,:, 8:end) = mfs(:,:,:, 8:end) * 1e-18; # defies logic, C should
% scale with b^2.. 1e-9 bc. sigmoid scaling?
dps = compute_invariants(mfs);
dps.nii_h = h;

%% adapt to mdm naming conventions
oldnames = {'K_bulk', 'K_shear'};
newnames = {'MKi', 'MKa'};
for name_ind=1:numel(oldnames)
  dps.(newnames{name_ind}) = dps.(oldnames{name_ind}) ;
end

fn_out = fullfile(pn, dps_id);
if ~ exist("fn_out", "dir")
    mkdir(fn_out)
end
dps_fn = [fn_out '/dps_pred', '.mat'];
save(dps_fn, 'dps');

%% save parameter maps to .nii
out_fn = mdm_param2nii(dps_fn, fn_out, opt.dtd_covariance, opt); 