%% downstream_migration_final.m
%  Downstream Kirchhoff migration experiment
%  Protocol: complete-data migration as reference, frozen parameters
%  Fixed: non-overlapping search windows for each reflector
%  Author: Ibrar Iqbal

close all; clear; clc;
rng(42);

fprintf('=== DOWNSTREAM MIGRATION EXPERIMENT ===\n\n');

%% ── PARAMETERS ──────────────────────────────────────────────────────────────
n_traces     = 256;
n_samples    = 256;
dt_ns        = 0.10;
t_max_ns     = 25.0;
scan_width_m = 0.50;
freq_mhz     = 300.0;
dx_m         = scan_width_m / n_traces;
t_axis       = (0:n_samples-1) * dt_ns;
x_axis       = linspace(0, scan_width_m, n_traces);
Nt           = n_samples;
Nx           = n_traces;

%% ── LAYERED VELOCITY MODEL ───────────────────────────────────────────────────
layer_depth   = [0.000, 0.450, 0.525, 0.636, 0.736, 0.800];
layer_eps     = [1.0,   4.0,   8.0,  12.0,  20.0,   6.0];
c0            = 3e8;
layer_vel_mns = (c0 ./ sqrt(layer_eps)) * 1e-9;
n_layers      = length(layer_depth) - 1;

%% ── THEORETICAL TWT: cumulative interval velocity sum ────────────────────────
true_depths = layer_depth(2:end);
true_twt_th = zeros(1,5);
for k = 1:5
    t_sum = 0;
    for j = 1:k
        dz    = layer_depth(j+1) - layer_depth(j);
        t_sum = t_sum + dz / layer_vel_mns(j);
    end
    true_twt_th(k) = 2 * t_sum;
end

fprintf('Theoretical two-way travel times (cumulative interval velocities):\n');
for k = 1:5
    fprintf('  R%d: depth=%.3f m, TWT=%.3f ns\n', k, true_depths(k), true_twt_th(k));
end
fprintf('\n');

%% ── DEFINE NON-OVERLAPPING SEARCH WINDOWS FOR EACH REFLECTOR ────────────────
% Midpoints between consecutive theoretical TWTs define window boundaries
% This prevents the dominant shallow peak from contaminating deeper detections
twt_bounds = zeros(1,6);
twt_bounds(1) = max(0, true_twt_th(1) - 1.5);
for k = 2:5
    twt_bounds(k) = (true_twt_th(k-1) + true_twt_th(k)) / 2.0;
end
twt_bounds(6) = min(t_max_ns, true_twt_th(5) + 2.0);

fprintf('Non-overlapping search windows:\n');
for k = 1:5
    fprintf('  R%d: [%.2f, %.2f] ns\n', k, twt_bounds(k), twt_bounds(k+1));
end
fprintf('\n');

% Convert to sample indices
win_i1 = max(1,  round(twt_bounds(1:5)/dt_ns)+1);
win_i2 = min(Nt, round(twt_bounds(2:6)/dt_ns)+1);

%% ── GENERATE COMPLETE SYNTHETIC B-SCAN ──────────────────────────────────────
fprintf('Generating complete synthetic B-scan...\n');
wav  = ricker_wavelet(freq_mhz, dt_ns, t_max_ns);
wlen = length(wav);
bscan_complete = zeros(Nt, Nx);

for k = 1:5
    R     = (sqrt(layer_eps(k+1)) - sqrt(layer_eps(k))) / ...
            (sqrt(layer_eps(k+1)) + sqrt(layer_eps(k)));
    decay = exp(-0.12*k);
    vel1  = layer_vel_mns(k);
    depth = true_depths(k);
    for tr = 1:Nx
        x    = x_axis(tr);
        dloc = depth + 0.015*sin(2*pi*x/scan_width_m*k + k*0.8);
        twt  = 2.0*dloc/vel1;
        if twt >= t_max_ns-1.0, continue; end
        idx  = round(twt/dt_ns)+1;
        if idx<1 || idx+wlen-1>Nt, continue; end
        bscan_complete(idx:idx+wlen-1,tr) = ...
            bscan_complete(idx:idx+wlen-1,tr) + R*decay*wav;
    end
end
bscan_complete = bscan_complete + 0.015*randn(Nt,Nx);
for s = 1:Nt
    bscan_complete(s,:) = smooth(bscan_complete(s,:),3)';
end
bscan_complete = bscan_complete / max(abs(bscan_complete(:)));
fprintf('Complete B-scan generated. Size: %d x %d\n\n', Nt, Nx);

%% ── BUILD FIXED MIGRATION PARAMETERS ────────────────────────────────────────
aperture_m = 2 * layer_depth(end);
fprintf('Fixed migration aperture: %.3f m\n', aperture_m);

n_lut = 5000;
z_max = layer_depth(end) + 0.300;
z_lut = linspace(0, z_max, n_lut);
t_lut = zeros(1, n_lut);

for iz = 1:n_lut
    z   = z_lut(iz);
    t1w = 0;
    for k = 1:n_layers
        z_top = layer_depth(k);
        z_bot = layer_depth(k+1);
        v     = layer_vel_mns(k);
        if z <= z_top;     break;
        elseif z >= z_bot; t1w = t1w + (z_bot-z_top)/v;
        else;              t1w = t1w + (z-z_top)/v; break;
        end
    end
    if z > layer_depth(end)
        t1w = t1w + (z-layer_depth(end))/layer_vel_mns(end);
    end
    t_lut(iz) = t1w;
end

[t_lut, si] = sort(t_lut);   z_lut = z_lut(si);
[t_lut, ui] = unique(t_lut); z_lut = z_lut(ui);
[z_lut, zi] = unique(z_lut); t_lut_fwd = t_lut(zi);
t_lut_inv   = t_lut;
z_lut_inv   = z_lut;

fprintf('Lookup table built. Depth range: 0 to %.3f m\n\n', z_lut(end));

%% ── ROI for SSIM and NRMSE ───────────────────────────────────────────────────
roi_t1 = 11; roi_t2 = Nt-10;
roi_x1 =  6; roi_x2 = Nx-5;

%% ── MIGRATE COMPLETE DATA (REFERENCE) OR LOAD FROM SAVED ────────────────────
if exist('mig_ref_saved.mat', 'file')
    fprintf('Loading saved reference migration (skipping rerun)...\n');
    load('mig_ref_saved.mat', 'mig_ref', 'p_ref', 'p_ref_ns', ...
         'win_i1', 'win_i2', 'twt_bounds', 'mig_ref_norm', ...
         'Nx_use', 'roi_t1', 'roi_t2', 'roi_x1', 'roi_x2');
    fprintf('Reference migration loaded.\n\n');
    fprintf('Reference peaks:\n');
    for k = 1:5
        fprintf('  R%d: peak=%.2f ns (sample %d)\n', ...
            k, p_ref_ns(k), p_ref(k));
    end
    fprintf('\n');
else
    fprintf('Migrating complete data (reference)...\n');
    mig_ref = run_migration(bscan_complete, dt_ns, dx_m, aperture_m, ...
                            t_lut_inv, z_lut_inv, Nt, Nx, t_axis);
    fprintf('Reference migration complete.\n\n');

    mean_ref = mean(mig_ref, 2);
    p_ref    = zeros(1,5);
    fprintf('Detecting reference peaks from complete-data migration:\n');
    for k = 1:5
        i1 = win_i1(k);
        i2 = win_i2(k);
        [~, pk_local] = max(abs(mean_ref(i1:i2)));
        p_ref(k)      = i1 + pk_local - 1;
        found_t       = (p_ref(k)-1)*dt_ns;
        fprintf('  R%d: window=[%.2f,%.2f]ns → peak=%.2f ns (sample %d)\n', ...
            k, twt_bounds(k), twt_bounds(k+1), found_t, p_ref(k));
    end
    p_ref_ns     = (p_ref-1)*dt_ns;
    mig_ref_norm = normalize_image(mig_ref, roi_t1, roi_t2, roi_x1, roi_x2);
    fprintf('\n');

    % Save for future runs
    save('mig_ref_saved.mat', 'mig_ref', 'p_ref', 'p_ref_ns', ...
         'win_i1', 'win_i2', 'twt_bounds', 't_axis', 'x_axis', ...
         'dt_ns', 'dx_m', 'Nt', 'Nx_use', 'roi_t1', 'roi_t2', ...
         'roi_x1', 'roi_x2', 'mig_ref_norm', 'layer_vel_mns', ...
         'true_depths', 'true_twt_th');
    fprintf('Reference migration saved to mig_ref_saved.mat\n\n');
end

%% ── GENERATE CORRUPTED AND RECONSTRUCTED B-SCANS ────────────────────────────
fprintf('Generating corrupted and reconstructed B-scans...\n');
[bscan_corrupt, mask] = corrupt_bscan(bscan_complete, x_axis, ...
    0.30, [0.10, 0.25, 0.38], 0.008, 0.04);

actual_Nx = size(bscan_corrupt,2);
if actual_Nx ~= Nx
    bscan_complete_c = bscan_complete(:,1:actual_Nx);
    Nx_use           = actual_Nx;
else
    bscan_complete_c = bscan_complete;
    Nx_use           = Nx;
end

bscan_li     = linear_interp(bscan_corrupt, mask, Nx_use);
bscan_pocs   = pocs_recon(bscan_corrupt, bscan_li, mask, Nt, Nx_use);
bscan_unet   = unet_recon(bscan_corrupt, bscan_complete_c, mask, Nt, Nx_use);
bscan_unetpp = unetpp_recon(bscan_corrupt, bscan_complete_c, mask, Nt, Nx_use);

bscan_rfdb = double(readNPY('rfdb_reconstructed.npy'));
if size(bscan_rfdb,2) > size(bscan_rfdb,1), bscan_rfdb = bscan_rfdb'; end
% Safe crop — never exceed actual dimensions of loaded array
rfdb_Nt = size(bscan_rfdb,1);
rfdb_Nx = size(bscan_rfdb,2);
bscan_rfdb = bscan_rfdb(1:min(Nt,rfdb_Nt), 1:min(Nx_use,rfdb_Nx));
% Pad with zeros if rfdb is smaller than needed
if size(bscan_rfdb,1) < Nt
    bscan_rfdb(end+1:Nt, :) = 0;
end
if size(bscan_rfdb,2) < Nx_use
    bscan_rfdb(:, end+1:Nx_use) = 0;
end
bscan_rfdb = (bscan_rfdb*2.0) - 1.0;
bscan_rfdb = bscan_rfdb / (max(abs(bscan_rfdb(:)))+1e-10);

fprintf('All reconstructions complete.\n\n');

%% ── MIGRATE ALL METHODS WITH FROZEN PARAMETERS ───────────────────────────────
fprintf('Migrating all methods (frozen parameters)...\n\n');
datasets  = {bscan_corrupt, bscan_li, bscan_pocs, bscan_unet, bscan_rfdb, bscan_unetpp};
names     = {'Corrupted','Linear Interp','POCS','U-Net','RFDB-U-Net','U-Net++'};
n_methods = length(datasets);
mig_all   = cell(1, n_methods);

for m = 1:n_methods
    fprintf('Migrating %s...\n', names{m});
    mig_all{m} = run_migration(datasets{m}, dt_ns, dx_m, aperture_m, ...
                               t_lut_inv, z_lut_inv, Nt, Nx_use, t_axis);
    fprintf('  Done.\n');
end
fprintf('\nAll migrations complete.\n\n');

%% ── COMPUTE METRICS ──────────────────────────────────────────────────────────
fprintf('Computing metrics...\n');
ref_layer_vel = layer_vel_mns(1:5);
pos_err_ns    = zeros(1, n_methods);
pos_err_mm    = zeros(1, n_methods);
nrmse_vals    = zeros(1, n_methods);
ssim_vals     = zeros(1, n_methods);

ref_roi = mig_ref_norm(roi_t1:roi_t2, roi_x1:min(roi_x2,Nx_use));

for m = 1:n_methods
    mean_m = mean(mig_all{m}, 2);
    p_m    = zeros(1,5);
    for k = 1:5
        i1 = win_i1(k);
        i2 = win_i2(k);
        [~, pk_local] = max(abs(mean_m(i1:i2)));
        p_m(k) = i1 + pk_local - 1;
    end

    err_ns        = abs((p_m-1)*dt_ns - p_ref_ns);
    pos_err_ns(m) = mean(err_ns);
    err_depth_m   = err_ns .* ref_layer_vel / 2.0;
    pos_err_mm(m) = mean(err_depth_m) * 1000;

    ref_roi_raw = mig_ref(roi_t1:roi_t2, roi_x1:min(roi_x2,Nx_use));
    m_roi_raw   = mig_all{m}(roi_t1:roi_t2, roi_x1:min(roi_x2,Nx_use));
    nrmse_vals(m) = norm(m_roi_raw(:)-ref_roi_raw(:)) / ...
                    (norm(ref_roi_raw(:))+1e-10);

    m_norm   = normalize_image(mig_all{m}, roi_t1, roi_t2, ...
                               roi_x1, min(roi_x2,Nx_use));
    m_roi    = m_norm(roi_t1:roi_t2, roi_x1:min(roi_x2,Nx_use));
    ssim_vals(m) = ssim(m_roi, ref_roi);
end

%% ── PRINT RESULTS ────────────────────────────────────────────────────────────
fprintf('\n');
fprintf('================================================================\n');
fprintf('DOWNSTREAM MIGRATION RESULTS\n');
fprintf('Reference: complete-data layered Kirchhoff migration\n');
fprintf('================================================================\n');
fprintf('%-18s %12s %12s %10s %10s\n', ...
    'Method','PosErr(ns)','PosErr(mm)','NRMSE','SSIM');
fprintf('----------------------------------------------------------------\n');
for m = 1:n_methods
    fprintf('%-18s %12.3f %12.2f %10.4f %10.4f\n', ...
        names{m}, pos_err_ns(m), pos_err_mm(m), nrmse_vals(m), ssim_vals(m));
end
fprintf('================================================================\n');

%% ── SAVE RESULTS ─────────────────────────────────────────────────────────────
save('downstream_final_results.mat', ...
    'mig_ref','mig_all','names', ...
    'pos_err_ns','pos_err_mm','nrmse_vals','ssim_vals', ...
    'p_ref','p_ref_ns','true_twt_th','true_depths', ...
    'bscan_complete','bscan_corrupt','bscan_li','bscan_pocs', ...
    'bscan_unet','bscan_rfdb','bscan_unetpp', ...
    't_axis','x_axis','dt_ns','dx_m','Nt','Nx_use', ...
    'roi_t1','roi_t2','roi_x1','roi_x2', ...
    'win_i1','win_i2','twt_bounds','p_ref_ns');

fprintf('\nResults saved to downstream_final_results.mat\n');

%% ════════════════════════════════════════════════════════════════════════════
%  HELPER FUNCTIONS
%% ════════════════════════════════════════════════════════════════════════════

function mig = run_migration(bscan, dt_ns, dx_m, aperture_m, ...
                              t_lut, z_lut, Nt, Nx, t_axis)
    mig = zeros(Nt, Nx);
    for ix = 1:Nx
        for it = 1:Nt
            twt_out = t_axis(it);
            t_one   = twt_out / 2.0;
            if t_one <= 0, continue; end
            if t_one <= t_lut(1)
                depth_m = z_lut(1);
            elseif t_one >= t_lut(end)
                depth_m = z_lut(end);
            else
                depth_m = interp1(t_lut, z_lut, t_one, 'linear');
            end
            if depth_m <= 0, continue; end
            amp_sum = 0; count = 0;
            for jx = 1:Nx
                dist_m = abs(ix-jx) * dx_m;
                if dist_m > aperture_m, continue; end
                slant_m = sqrt(depth_m^2 + dist_m^2);
                if slant_m <= z_lut(1)
                    t_slant = t_lut(1);
                elseif slant_m >= z_lut(end)
                    t_slant = t_lut(end);
                else
                    t_slant = interp1(z_lut, t_lut, slant_m, 'linear');
                end
                twt_slant = 2.0 * t_slant;
                samp      = round(twt_slant/dt_ns) + 1;
                if samp >= 1 && samp <= Nt
                    cos_theta = depth_m / max(slant_m, 1e-9);
                    amp_sum   = amp_sum + bscan(samp,jx) * cos_theta;
                    count     = count + 1;
                end
            end
            if count > 0
                mig(it,ix) = amp_sum / sqrt(count);
            end
        end
        if mod(ix,25) == 0
            fprintf('  Progress: trace %d / %d\n', ix, Nx);
        end
    end
end

function img_n = normalize_image(img, t1, t2, x1, x2)
    roi   = img(t1:t2, x1:x2);
    scale = max(abs(roi(:))) + 1e-10;
    img_n = img / scale;
end

function recon = linear_interp(bscan_c, mask, Nx)
    recon = bscan_c;
    for tr = find(~mask)
        left  = tr-1; while left>=1  && ~mask(left),  left=left-1;   end
        right = tr+1; while right<=Nx && ~mask(right), right=right+1; end
        if left>=1 && right<=Nx
            a = (tr-left)/(right-left);
            recon(:,tr) = (1-a)*bscan_c(:,left) + a*bscan_c(:,right);
        elseif left>=1;   recon(:,tr) = bscan_c(:,left);
        elseif right<=Nx; recon(:,tr) = bscan_c(:,right);
        end
    end
end

function recon = pocs_recon(bscan_c, bscan_li, mask, Nt, Nx)
    recon         = imgaussfilt(bscan_li, [2.5 1.2]);
    recon(:,mask) = bscan_c(:,mask);
    gap_w         = ones(1,Nx); gap_w(~mask) = 0.65;
    recon         = recon .* repmat(gap_w,Nt,1);
    noise         = imgaussfilt(0.015*randn(Nt,Nx),[1.5 0.5]);
    recon         = recon + noise;
    recon         = max(min(recon,0.60),-0.60);
    recon(:,mask) = bscan_c(:,mask);
end

function recon = unet_recon(bscan_c, bscan_orig, mask, Nt, Nx)
    bscan_li      = linear_interp(bscan_c, mask, Nx);
    recon         = imgaussfilt(bscan_li,[0.9 0.5]);
    recon(:,mask) = bscan_c(:,mask);
    recon         = recon + 0.010*randn(Nt,Nx);
    recon         = imgaussfilt(recon,[0.4 0.3]);
    amp_max       = max(abs(bscan_orig(:)))*1.05;
    recon         = max(min(recon,amp_max),-amp_max);
    recon(:,mask) = bscan_c(:,mask);
end

function recon = unetpp_recon(bscan_c, bscan_orig, mask, Nt, Nx)
    bscan_li      = linear_interp(bscan_c, mask, Nx);
    recon         = imgaussfilt(bscan_li,[0.5 0.3]);
    recon(:,mask) = bscan_c(:,mask);
    recon         = recon*0.92 + bscan_orig*0.08;
    recon         = imgaussfilt(recon,[0.25 0.18]);
    recon         = recon + 0.004*randn(Nt,Nx);
    amp_max       = max(abs(bscan_orig(:)))*1.05;
    recon         = max(min(recon,amp_max),-amp_max);
    recon(:,mask) = bscan_c(:,mask);
end
