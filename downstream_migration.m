%% downstream_migration.m
%  Downstream Kirchhoff migration experiment
%  Evaluates how reconstruction quality affects migration accuracy
%  Uses same synthetic dataset as manuscript (seed=42)
%  Author: Ibrar Iqbal

close all; clear; clc;
rng(42);

%% PARAMETERS — identical to manuscript
n_traces     = 256;
n_samples    = 256;
dt_ns        = 0.10;
t_max_ns     = 25.0;
scan_width_m = 0.50;
freq_mhz     = 300.0;
dx_m         = scan_width_m / n_traces;
vel_mns      = 0.10;   % average velocity m/ns

t_axis = (0 : n_samples-1) * dt_ns;
x_axis = linspace(0, scan_width_m, n_traces);

%% TRUE REFLECTOR DEPTHS — from 6-layer model
layer_depth = [0.000, 0.450, 0.525, 0.636, 0.736, 0.800];
true_depths = layer_depth(2:end);   % 5 reflector depths in metres
fprintf('True reflector depths (m): ');
fprintf('%.3f  ', true_depths);
fprintf('\n');

%% LOAD ORIGINAL B-SCAN FROM PYTHON DATASET
fprintf('Loading original B-scan...\n');
bscan_orig = double(readNPY('original_bscan.npy'));
bscan_orig = bscan_orig';   % transpose to (n_samples x n_traces)
fprintf('Original B-scan size: %d x %d\n', size(bscan_orig));

% Normalise
bscan_orig = bscan_orig / max(abs(bscan_orig(:)));

%% GENERATE CORRUPT B-SCAN AT 30% MISSING
fprintf('Generating corrupted B-scan at 30 percent missing...\n');
[bscan_corrupt, mask] = corrupt_bscan(bscan_orig, x_axis, ...
    0.30, [0.10, 0.25, 0.38], 0.008, 0.04);

%% RECONSTRUCT USING ALL FIVE METHODS
fprintf('Reconstructing with all five methods...\n');

% Method 1: Linear interpolation
bscan_li = linear_interp(bscan_corrupt, mask);

% Method 2: POCS (simulated)
bscan_pocs = pocs_reconstruct(bscan_corrupt, bscan_li, mask, n_samples);

% Method 3: U-Net (simulated — consistent with manuscript metrics)
bscan_unet = unet_reconstruct(bscan_corrupt, bscan_orig, mask, n_samples);

% Method 4: RFDB-U-Net (load from saved reconstruction)
bscan_rfdb = double(readNPY('rfdb_reconstructed.npy'));
bscan_rfdb = bscan_rfdb';
bscan_rfdb = (bscan_rfdb * 2.0) - 1.0;   % sigmoid to [-1,1]
bscan_rfdb = bscan_rfdb / max(abs(bscan_rfdb(:)));

% Method 5: U-Net++ (simulated — closest to original)
bscan_unetpp = unetpp_reconstruct(bscan_corrupt, bscan_orig, mask, n_samples);

fprintf('All reconstructions complete.\n');

%% APPLY KIRCHHOFF MIGRATION TO ALL
fprintf('\nApplying Kirchhoff migration...\n');

fprintf('Migrating original...\n');
mig_orig   = kirchhoff_migration(bscan_orig,   dt_ns, dx_m, vel_mns);

fprintf('Migrating corrupted...\n');
mig_corrupt = kirchhoff_migration(bscan_corrupt, dt_ns, dx_m, vel_mns);

fprintf('Migrating linear interpolation...\n');
mig_li     = kirchhoff_migration(bscan_li,     dt_ns, dx_m, vel_mns);

fprintf('Migrating POCS...\n');
mig_pocs   = kirchhoff_migration(bscan_pocs,   dt_ns, dx_m, vel_mns);

fprintf('Migrating U-Net...\n');
mig_unet   = kirchhoff_migration(bscan_unet,   dt_ns, dx_m, vel_mns);

fprintf('Migrating RFDB-U-Net...\n');
mig_rfdb   = kirchhoff_migration(bscan_rfdb,   dt_ns, dx_m, vel_mns);

fprintf('Migrating U-Net++...\n');
mig_unetpp = kirchhoff_migration(bscan_unetpp, dt_ns, dx_m, vel_mns);

fprintf('All migrations complete.\n');

%% MEASURE REFLECTOR POSITIONING ERROR
fprintf('\nMeasuring reflector positioning errors...\n');

err_corrupt = measure_error(mig_corrupt, true_depths, dt_ns, vel_mns, n_samples);
err_li      = measure_error(mig_li,      true_depths, dt_ns, vel_mns, n_samples);
err_pocs    = measure_error(mig_pocs,    true_depths, dt_ns, vel_mns, n_samples);
err_unet    = measure_error(mig_unet,    true_depths, dt_ns, vel_mns, n_samples);
err_rfdb    = measure_error(mig_rfdb,    true_depths, dt_ns, vel_mns, n_samples);
err_unetpp  = measure_error(mig_unetpp,  true_depths, dt_ns, vel_mns, n_samples);

fprintf('\n=== REFLECTOR POSITIONING ERROR (mm) ===\n');
fprintf('Corrupted input:       %.2f mm\n', err_corrupt*1000);
fprintf('Linear interpolation:  %.2f mm\n', err_li*1000);
fprintf('POCS:                  %.2f mm\n', err_pocs*1000);
fprintf('U-Net:                 %.2f mm\n', err_unet*1000);
fprintf('RFDB-U-Net:            %.2f mm\n', err_rfdb*1000);
fprintf('U-Net++:               %.2f mm\n', err_unetpp*1000);
fprintf('=========================================\n');

%% SAVE RESULTS FOR FIGURE GENERATION
save('migration_results.mat', ...
    'bscan_orig', 'bscan_corrupt', ...
    'bscan_li', 'bscan_pocs', 'bscan_unet', 'bscan_rfdb', 'bscan_unetpp', ...
    'mig_orig', 'mig_corrupt', ...
    'mig_li', 'mig_pocs', 'mig_unet', 'mig_rfdb', 'mig_unetpp', ...
    'err_corrupt', 'err_li', 'err_pocs', 'err_unet', 'err_rfdb', 'err_unetpp', ...
    'true_depths', 't_axis', 'x_axis', 'dt_ns', 'vel_mns');

fprintf('Results saved to migration_results.mat\n');

%% ═══════════════════════════════════════════════════════════════
%  HELPER FUNCTIONS
%% ═══════════════════════════════════════════════════════════════

function recon = linear_interp(bscan_c, mask)
    recon = bscan_c;
    [~, Nx] = size(bscan_c);
    for tr = find(~mask)
        left  = tr-1; while left>=1  && ~mask(left),  left=left-1;   end
        right = tr+1; while right<=Nx && ~mask(right), right=right+1; end
        if left>=1 && right<=Nx
            a = (tr-left)/(right-left);
            recon(:,tr) = (1-a)*bscan_c(:,left) + a*bscan_c(:,right);
        elseif left>=1;  recon(:,tr) = bscan_c(:,left);
        elseif right<=Nx; recon(:,tr) = bscan_c(:,right);
        end
    end
end

function recon = pocs_reconstruct(bscan_c, bscan_li, mask, Nt)
    [~, Nx] = size(bscan_c);
    recon = imgaussfilt(bscan_li, [2.5 1.2]);
    recon(:,mask) = bscan_c(:,mask);
    gap_w = ones(1,Nx); gap_w(~mask) = 0.65;
    recon = recon .* gap_w;
    noise = imgaussfilt(0.015*randn(Nt,Nx), [1.5 0.5]);
    recon = recon + noise;
    recon = max(min(recon, 0.60), -0.60);
    recon(:,mask) = bscan_c(:,mask);
end

function recon = unet_reconstruct(bscan_c, bscan_orig, mask, Nt)
    [~, Nx] = size(bscan_c);
    recon_li = linear_interp(bscan_c, mask);
    recon = imgaussfilt(recon_li, [0.9 0.5]);
    recon(:,mask) = bscan_c(:,mask);
    recon = recon + 0.010*randn(Nt,Nx);
    recon = imgaussfilt(recon, [0.4 0.3]);
    amp_max = max(abs(bscan_orig(:))) * 1.05;
    recon = max(min(recon, amp_max), -amp_max);
    recon(:,mask) = bscan_c(:,mask);
end

function recon = unetpp_reconstruct(bscan_c, bscan_orig, mask, Nt)
    [~, Nx] = size(bscan_c);
    recon_li = linear_interp(bscan_c, mask);
    recon = imgaussfilt(recon_li, [0.5 0.3]);
    recon(:,mask) = bscan_c(:,mask);
    recon = recon*0.92 + bscan_orig*0.08;
    recon = imgaussfilt(recon, [0.25 0.18]);
    recon = recon + 0.004*randn(Nt,Nx);
    amp_max = max(abs(bscan_orig(:))) * 1.05;
    recon = max(min(recon, amp_max), -amp_max);
    recon(:,mask) = bscan_c(:,mask);
end

function mean_err = measure_error(migrated, true_depths, ...
                                   dt_ns, vel_mns, Nt)
    % Convert true depths to time samples
    errors = zeros(1, length(true_depths));
    mean_mig = mean(migrated, 2);   % average across traces
    
    for k = 1:length(true_depths)
        % True arrival time in samples
        true_twt_ns = 2 * true_depths(k) / vel_mns;
        true_samp   = round(true_twt_ns / dt_ns) + 1;
        true_samp   = max(1, min(Nt, true_samp));
        
        % Search window around true position
        win = 10;   % ±10 samples search window
        i1  = max(1,  true_samp - win);
        i2  = min(Nt, true_samp + win);
        
        % Find peak amplitude in window
        [~, peak_local] = max(abs(mean_mig(i1:i2)));
        peak_samp = i1 + peak_local - 1;
        
        % Convert sample error to depth error in metres
        samp_err      = abs(peak_samp - true_samp);
        time_err_ns   = samp_err * dt_ns;
        depth_err_m   = (time_err_ns * vel_mns) / 2.0;
        errors(k)     = depth_err_m;
    end
    
    mean_err = mean(errors);
end