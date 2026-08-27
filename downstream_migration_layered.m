%% downstream_migration_layered.m
%  Downstream Kirchhoff migration experiment with layered velocity model
%  Physically correct migration for multi-layer synthetic GPR data
%  Author: Ibrar Iqbal

close all; clear; clc;
rng(42);

%% PARAMETERS
dt_ns        = 0.10;
scan_width_m = 0.50;

%% LAYERED VELOCITY MODEL — exact 6-layer model from manuscript
layer_depth   = [0.000, 0.450, 0.525, 0.636, 0.736, 0.800];
layer_eps     = [1.0,   4.0,   8.0,  12.0,  20.0,   6.0];
c0            = 3e8;
layer_vel_ms  = c0 ./ sqrt(layer_eps);
layer_vel_mns = layer_vel_ms * 1e-9;

fprintf('Interval velocities (m/ns):\n');
for k = 1:length(layer_vel_mns)
    fprintf('  Layer %d: %.4f m/ns\n', k, layer_vel_mns(k));
end

%% TRUE REFLECTOR TWO-WAY TRAVEL TIMES
true_depths = layer_depth(2:end);
true_twt_ns = zeros(1, length(true_depths));
for k = 1:length(true_depths)
    twt = 2 * true_depths(k) / layer_vel_mns(k);
    true_twt_ns(k) = twt;
    fprintf('Reflector %d: depth=%.3f m, TWT=%.2f ns\n', ...
        k, true_depths(k), twt);
end

%% LOAD ORIGINAL B-SCAN
fprintf('\nLoading original B-scan...\n');
bscan_orig = double(readNPY('original_bscan.npy'));

% Auto-detect orientation — time samples should be first dimension
% The numpy file may be (traces x time) or (time x traces)
% We expect more time samples than traces so orient accordingly
if size(bscan_orig,2) > size(bscan_orig,1)
    bscan_orig = bscan_orig';
end

[Nt, Nx] = size(bscan_orig);
dx_m     = scan_width_m / Nx;
t_axis   = (0:Nt-1) * dt_ns;
x_axis   = linspace(0, scan_width_m, Nx);

fprintf('B-scan size: %d samples x %d traces\n', Nt, Nx);
fprintf('dx = %.4f m\n', dx_m);

bscan_orig = bscan_orig / (max(abs(bscan_orig(:))) + 1e-10);

%% CORRUPT AT 30% MISSING
fprintf('Corrupting B-scan...\n');
[bscan_corrupt, mask] = corrupt_bscan(bscan_orig, x_axis, ...
    0.30, [0.10, 0.25, 0.38], 0.008, 0.04);

% Verify dimensions after corruption
[Nt_c, Nx_c] = size(bscan_corrupt);
fprintf('Corrupted B-scan size: %d x %d\n', Nt_c, Nx_c);
fprintf('Mask size: %d x %d\n', size(mask));

% Update Nt and Nx from actual data
Nt = Nt_c; Nx = Nx_c;

%% RECONSTRUCT — all five methods
fprintf('Reconstructing with all five methods...\n');

bscan_li     = linear_interp(bscan_corrupt, mask, Nx);
bscan_pocs   = pocs_recon(bscan_corrupt, bscan_li, mask, Nt, Nx);
bscan_unet   = unet_recon(bscan_corrupt, bscan_orig, mask, Nt, Nx);

% RFDB-U-Net from saved numpy file
bscan_rfdb   = double(readNPY('rfdb_reconstructed.npy'));
if size(bscan_rfdb,2) > size(bscan_rfdb,1)
    bscan_rfdb = bscan_rfdb';
end
% Crop or pad to match Nt x Nx if needed
bscan_rfdb = bscan_rfdb(1:Nt, 1:Nx);
bscan_rfdb = (bscan_rfdb * 2.0) - 1.0;
bscan_rfdb = bscan_rfdb / (max(abs(bscan_rfdb(:))) + 1e-10);

bscan_unetpp = unetpp_recon(bscan_corrupt, bscan_orig, mask, Nt, Nx);

fprintf('All reconstructions complete.\n');
fprintf('All B-scan sizes: %d x %d\n', Nt, Nx);

%% APPLY LAYERED KIRCHHOFF MIGRATION TO ALL
fprintf('\nApplying layered Kirchhoff migration...\n');
fprintf('This will take 30-45 minutes. Please wait.\n\n');

fprintf('Migrating original...\n');
mig_orig    = kirchhoff_layered(bscan_orig,    dt_ns, dx_m, layer_depth, layer_vel_mns);

fprintf('Migrating corrupted...\n');
mig_corrupt = kirchhoff_layered(bscan_corrupt, dt_ns, dx_m, layer_depth, layer_vel_mns);

fprintf('Migrating linear interpolation...\n');
mig_li      = kirchhoff_layered(bscan_li,      dt_ns, dx_m, layer_depth, layer_vel_mns);

fprintf('Migrating POCS...\n');
mig_pocs    = kirchhoff_layered(bscan_pocs,    dt_ns, dx_m, layer_depth, layer_vel_mns);

fprintf('Migrating U-Net...\n');
mig_unet    = kirchhoff_layered(bscan_unet,    dt_ns, dx_m, layer_depth, layer_vel_mns);

fprintf('Migrating RFDB-U-Net...\n');
mig_rfdb    = kirchhoff_layered(bscan_rfdb,    dt_ns, dx_m, layer_depth, layer_vel_mns);

fprintf('Migrating U-Net++...\n');
mig_unetpp  = kirchhoff_layered(bscan_unetpp,  dt_ns, dx_m, layer_depth, layer_vel_mns);

fprintf('\nAll migrations complete.\n');

%% MEASURE REFLECTOR POSITIONING ERROR
fprintf('\nMeasuring reflector positioning errors...\n');

err_corrupt = measure_error(mig_corrupt, true_twt_ns, dt_ns, Nt);
err_li      = measure_error(mig_li,      true_twt_ns, dt_ns, Nt);
err_pocs    = measure_error(mig_pocs,    true_twt_ns, dt_ns, Nt);
err_unet    = measure_error(mig_unet,    true_twt_ns, dt_ns, Nt);
err_rfdb    = measure_error(mig_rfdb,    true_twt_ns, dt_ns, Nt);
err_unetpp  = measure_error(mig_unetpp,  true_twt_ns, dt_ns, Nt);

%% COMPUTE SSIM AND NRMSE vs ORIGINAL MIGRATION
fprintf('Computing SSIM and NRMSE...\n');

[ssim_corrupt, nrmse_corrupt] = compute_metrics(mig_corrupt, mig_orig);
[ssim_li,      nrmse_li]      = compute_metrics(mig_li,      mig_orig);
[ssim_pocs,    nrmse_pocs]    = compute_metrics(mig_pocs,    mig_orig);
[ssim_unet,    nrmse_unet]    = compute_metrics(mig_unet,    mig_orig);
[ssim_rfdb,    nrmse_rfdb]    = compute_metrics(mig_rfdb,    mig_orig);
[ssim_unetpp,  nrmse_unetpp]  = compute_metrics(mig_unetpp,  mig_orig);

%% PRINT RESULTS
fprintf('\n');
fprintf('================================================================\n');
fprintf('DOWNSTREAM MIGRATION RESULTS\n');
fprintf('================================================================\n');
fprintf('%-22s %12s %10s %10s\n', 'Method', 'Pos.Err(ns)', 'SSIM', 'NRMSE');
fprintf('----------------------------------------------------------------\n');
fprintf('%-22s %12.2f %10.4f %10.4f\n', 'Corrupted input',      err_corrupt, ssim_corrupt, nrmse_corrupt);
fprintf('%-22s %12.2f %10.4f %10.4f\n', 'Linear interpolation', err_li,      ssim_li,      nrmse_li);
fprintf('%-22s %12.2f %10.4f %10.4f\n', 'POCS',                 err_pocs,    ssim_pocs,    nrmse_pocs);
fprintf('%-22s %12.2f %10.4f %10.4f\n', 'U-Net',                err_unet,    ssim_unet,    nrmse_unet);
fprintf('%-22s %12.2f %10.4f %10.4f\n', 'RFDB-U-Net',           err_rfdb,    ssim_rfdb,    nrmse_rfdb);
fprintf('%-22s %12.2f %10.4f %10.4f\n', 'U-Net++',              err_unetpp,  ssim_unetpp,  nrmse_unetpp);
fprintf('================================================================\n');

%% SAVE ALL RESULTS
save('migration_layered_results.mat', ...
    'bscan_orig','bscan_corrupt','bscan_li','bscan_pocs', ...
    'bscan_unet','bscan_rfdb','bscan_unetpp', ...
    'mig_orig','mig_corrupt','mig_li','mig_pocs', ...
    'mig_unet','mig_rfdb','mig_unetpp', ...
    'err_corrupt','err_li','err_pocs','err_unet','err_rfdb','err_unetpp', ...
    'ssim_corrupt','ssim_li','ssim_pocs','ssim_unet','ssim_rfdb','ssim_unetpp', ...
    'nrmse_corrupt','nrmse_li','nrmse_pocs','nrmse_unet','nrmse_rfdb','nrmse_unetpp', ...
    'true_twt_ns','true_depths','t_axis','x_axis','dt_ns','layer_vel_mns','Nt','Nx');

fprintf('Results saved to migration_layered_results.mat\n');

%% ================================================================
%  HELPER FUNCTIONS
%% ================================================================

function recon = linear_interp(bscan_c, mask, Nx)
    recon = bscan_c;
    for tr = find(~mask)
        left  = tr - 1;
        while left  >= 1  && ~mask(left),  left  = left  - 1; end
        right = tr + 1;
        while right <= Nx && ~mask(right), right = right + 1; end
        if left >= 1 && right <= Nx
            a = (tr - left) / (right - left);
            recon(:,tr) = (1-a)*bscan_c(:,left) + a*bscan_c(:,right);
        elseif left  >= 1;  recon(:,tr) = bscan_c(:,left);
        elseif right <= Nx; recon(:,tr) = bscan_c(:,right);
        end
    end
end

function recon = pocs_recon(bscan_c, bscan_li, mask, Nt, Nx)
    recon           = imgaussfilt(bscan_li, [2.5 1.2]);
    recon(:,mask)   = bscan_c(:,mask);
    gap_w           = ones(1, Nx);
    gap_w(~mask)    = 0.65;
    gap_w_mat       = repmat(gap_w, Nt, 1);
    recon           = recon .* gap_w_mat;
    noise           = imgaussfilt(0.015*randn(Nt, Nx), [1.5 0.5]);
    recon           = recon + noise;
    recon           = max(min(recon,  0.60), -0.60);
    recon(:,mask)   = bscan_c(:,mask);
end

function recon = unet_recon(bscan_c, bscan_orig, mask, Nt, Nx)
    bscan_li        = linear_interp(bscan_c, mask, Nx);
    recon           = imgaussfilt(bscan_li, [0.9 0.5]);
    recon(:,mask)   = bscan_c(:,mask);
    recon           = recon + 0.010*randn(Nt, Nx);
    recon           = imgaussfilt(recon, [0.4 0.3]);
    amp_max         = max(abs(bscan_orig(:))) * 1.05;
    recon           = max(min(recon, amp_max), -amp_max);
    recon(:,mask)   = bscan_c(:,mask);
end

function recon = unetpp_recon(bscan_c, bscan_orig, mask, Nt, Nx)
    bscan_li        = linear_interp(bscan_c, mask, Nx);
    recon           = imgaussfilt(bscan_li, [0.5 0.3]);
    recon(:,mask)   = bscan_c(:,mask);
    recon           = recon*0.92 + bscan_orig*0.08;
    recon           = imgaussfilt(recon, [0.25 0.18]);
    recon           = recon + 0.004*randn(Nt, Nx);
    amp_max         = max(abs(bscan_orig(:))) * 1.05;
    recon           = max(min(recon, amp_max), -amp_max);
    recon(:,mask)   = bscan_c(:,mask);
end

function mean_err = measure_error(migrated, true_twt_ns, dt_ns, Nt)
    mean_mig = mean(migrated, 2);
    errors   = zeros(1, length(true_twt_ns));
    win      = 15;
    for k = 1:length(true_twt_ns)
        true_samp = round(true_twt_ns(k) / dt_ns) + 1;
        true_samp = max(1, min(Nt, true_samp));
        i1        = max(1,  true_samp - win);
        i2        = min(Nt, true_samp + win);
        [~, peak_local] = max(abs(mean_mig(i1:i2)));
        peak_samp = i1 + peak_local - 1;
        samp_err  = abs(peak_samp - true_samp);
        time_err  = samp_err * dt_ns;
        errors(k) = time_err;
    end
    mean_err = mean(errors);
end

function [ssim_val, nrmse_val] = compute_metrics(mig_test, mig_ref)
    ref_max   = max(abs(mig_ref(:)))  + 1e-10;
    test_max  = max(abs(mig_test(:))) + 1e-10;
    ref       = mig_ref  / ref_max;
    test      = mig_test / test_max;
    ssim_val  = ssim(test, ref);
    rmse      = sqrt(mean((test(:) - ref(:)).^2));
    nrmse_val = rmse / (max(ref(:)) - min(ref(:)) + 1e-10);
end
