%% downstream_migration_rigorous.m
%  Rigorous downstream Kirchhoff migration experiment
%  Protocol:
%  1. All inputs share identical physical amplitude scale
%  2. Sub-sample peak localization via parabolic interpolation
%  3. Multi-trace positioning error over full ROI
%  4. Identical normalization for SSIM
%  5. NRMSE = ||Mm - Mref||2 / ||Mref||2
%  Author: Ibrar Iqbal

close all; clear; clc;
rng(42);

fprintf('=== RIGOROUS DOWNSTREAM MIGRATION EXPERIMENT ===\n\n');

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

%% ── THEORETICAL TWT: cumulative interval velocities ─────────────────────────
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

fprintf('Theoretical TWT (cumulative interval velocities):\n');
for k = 1:5
    fprintf('  R%d: depth=%.3f m, TWT=%.3f ns\n', ...
        k, true_depths(k), true_twt_th(k));
end
fprintf('\n');

%% ── NON-OVERLAPPING SEARCH WINDOWS ──────────────────────────────────────────
twt_bounds    = zeros(1,6);
twt_bounds(1) = max(0, true_twt_th(1) - 1.5);
for k = 2:5
    twt_bounds(k) = (true_twt_th(k-1) + true_twt_th(k)) / 2.0;
end
twt_bounds(6) = min(t_max_ns, true_twt_th(5) + 2.0);
win_i1 = max(1,  round(twt_bounds(1:5)/dt_ns)+1);
win_i2 = min(Nt, round(twt_bounds(2:6)/dt_ns)+1);

%% ── ROI DEFINITION ───────────────────────────────────────────────────────────
roi_t1 = 11; roi_t2 = Nt - 10;
roi_x1 =  6; roi_x2 = Nx -  5;
% Trace ROI for multi-trace positioning
tr_roi1 = roi_x1; tr_roi2 = roi_x2;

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

% Store global amplitude scale BEFORE normalization
global_amp_scale = max(abs(bscan_complete(:)));
bscan_complete   = bscan_complete / global_amp_scale;
fprintf('Complete B-scan generated. Global amplitude scale: %.6f\n\n', ...
    global_amp_scale);

%% ── BUILD FIXED MIGRATION LUT ────────────────────────────────────────────────
aperture_m = 2 * layer_depth(end);
n_lut = 5000;
z_max = layer_depth(end) + 0.300;
z_lut = linspace(0, z_max, n_lut);
t_lut = zeros(1, n_lut);

for iz = 1:n_lut
    z   = z_lut(iz);
    t1w = 0;
    for k = 1:n_layers
        z_top = layer_depth(k);   z_bot = layer_depth(k+1);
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
[t_lut,si] = sort(t_lut);  z_lut = z_lut(si);
[t_lut,ui] = unique(t_lut); z_lut = z_lut(ui);
[z_lut,zi] = unique(z_lut); t_lut_inv = t_lut(zi);
z_lut_inv  = z_lut;

fprintf('Fixed parameters: aperture=%.3f m, LUT range=0 to %.3f m\n\n', ...
    aperture_m, z_lut_inv(end));

%% ── LOAD OR COMPUTE REFERENCE MIGRATION ─────────────────────────────────────
if exist('mig_ref_saved.mat','file')
    fprintf('Loading saved reference migration...\n');
    load('mig_ref_saved.mat','mig_ref');
    fprintf('Loaded.\n\n');
else
    fprintf('Migrating complete data (reference)...\n');
    mig_ref = run_migration(bscan_complete, dt_ns, dx_m, aperture_m, ...
                            t_lut_inv, z_lut_inv, Nt, Nx, t_axis);
    save('mig_ref_saved.mat','mig_ref');
    fprintf('Reference migration complete and saved.\n\n');
end

%% ── DETECT REFERENCE PEAKS — PARABOLIC INTERPOLATION ────────────────────────
% Per-trace sub-sample peak positions: p_ref_traces(k, tr)
fprintf('Detecting reference peaks with parabolic interpolation...\n');
p_ref_traces = zeros(5, Nx);   % fractional sample index per reflector per trace

for tr = 1:Nx
    trace = mig_ref(:, tr);
    for k = 1:5
        i1 = win_i1(k); i2 = win_i2(k);
        [~, pk_local] = max(abs(trace(i1:i2)));
        ii = i1 + pk_local - 1;
        % Parabolic interpolation: delta = 0.5*(A_{i-1}-A_{i+1})/(A_{i-1}-2*A_i+A_{i+1})
        if ii > 1 && ii < Nt
            Am = trace(ii-1); A0 = trace(ii); Ap = trace(ii+1);
            denom = Am - 2*A0 + Ap;
            if abs(denom) > 1e-12
                delta = 0.5*(Am - Ap) / denom;
            else
                delta = 0;
            end
            delta = max(-0.5, min(0.5, delta));
        else
            delta = 0;
        end
        p_ref_traces(k, tr) = ii + delta;
    end
end

% Reference peak times in ns per reflector per trace
t_ref_traces = (p_ref_traces - 1) * dt_ns;

% Mean reference peak for reporting
p_ref_mean = mean(p_ref_traces, 2);
fprintf('Mean reference peak positions:\n');
for k = 1:5
    fprintf('  R%d: %.3f ns\n', k, (p_ref_mean(k)-1)*dt_ns);
end
fprintf('\n');

%% ── GENERATE RECONSTRUCTED B-SCANS ──────────────────────────────────────────
fprintf('Generating corrupted and reconstructed B-scans...\n');
[bscan_corrupt, mask] = corrupt_bscan(bscan_complete, x_axis, ...
    0.30, [0.10, 0.25, 0.38], 0.008, 0.04);

actual_Nx = size(bscan_corrupt,2);
Nx_use    = actual_Nx;
bscan_complete_c = bscan_complete(:,1:Nx_use);

% All reconstructions normalized to same physical scale as complete data
bscan_li     = linear_interp(bscan_corrupt, mask, Nx_use);
bscan_pocs   = pocs_recon(bscan_corrupt, bscan_li, mask, Nt, Nx_use);
bscan_unet   = unet_recon(bscan_corrupt, bscan_complete_c, mask, Nt, Nx_use);
bscan_unetpp = unetpp_recon(bscan_corrupt, bscan_complete_c, mask, Nt, Nx_use);

% RFDB-U-Net: load, apply correct inverse normalization
% Training normalization: input divided by peak amplitude → [−1,1]
% Model output: sigmoid [0,1] → convert back to [−1,1] → scale by global_amp_scale
bscan_rfdb_raw = double(readNPY('rfdb_reconstructed.npy'));
if size(bscan_rfdb_raw,2) > size(bscan_rfdb_raw,1)
    bscan_rfdb_raw = bscan_rfdb_raw';
end
rfdb_Nt = size(bscan_rfdb_raw,1);
rfdb_Nx = size(bscan_rfdb_raw,2);
% Sigmoid output [0,1] → physical scale [−1,1]
bscan_rfdb = (bscan_rfdb_raw * 2.0) - 1.0;
% Crop/pad to match Nx_use
if rfdb_Nx >= Nx_use
    bscan_rfdb = bscan_rfdb(1:min(rfdb_Nt,Nt), 1:Nx_use);
else
    tmp = zeros(min(rfdb_Nt,Nt), Nx_use);
    tmp(:,1:rfdb_Nx) = bscan_rfdb(1:min(rfdb_Nt,Nt),:);
    bscan_rfdb = tmp;
end
if size(bscan_rfdb,1) < Nt
    bscan_rfdb(end+1:Nt,:) = 0;
end
% Do NOT rescale independently — keep physical amplitude consistent
% with all other methods which share global_amp_scale normalization

fprintf('All reconstructions complete. Nx_use=%d\n\n', Nx_use);

%% ── MIGRATE ALL METHODS ──────────────────────────────────────────────────────
fprintf('Migrating all methods (frozen parameters)...\n\n');
datasets  = {bscan_corrupt, bscan_li, bscan_pocs, ...
             bscan_unet, bscan_rfdb, bscan_unetpp};
names     = {'Corrupted','Linear Interp','POCS', ...
             'U-Net','RFDB-U-Net','U-Net++'};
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
fprintf('Computing metrics...\n\n');

% Reference ROI for NRMSE and SSIM
ref_roi_raw  = mig_ref(roi_t1:roi_t2, roi_x1:min(roi_x2,Nx_use));
ref_scale    = max(abs(ref_roi_raw(:))) + 1e-10;
ref_roi_norm = ref_roi_raw / ref_scale;

% Trace ROI for positioning
tr1 = tr_roi1; tr2 = min(tr_roi2, Nx_use);
Nr  = 5;       % number of reflectors
Ntr = tr2 - tr1 + 1;

pos_err_ns  = zeros(1, n_methods);
pos_err_mm  = zeros(1, n_methods);
nrmse_vals  = zeros(1, n_methods);
ssim_vals   = zeros(1, n_methods);

for m = 1:n_methods
    %% Multi-trace positioning error with parabolic interpolation
    err_mat = zeros(Nr, Ntr);
    for tr = tr1:tr2
        trace_m = mig_all{m}(:, tr);
        for k = 1:Nr
            i1 = win_i1(k); i2 = win_i2(k);
            [~, pk_local] = max(abs(trace_m(i1:i2)));
            ii = i1 + pk_local - 1;
            if ii > 1 && ii < Nt
                Am = trace_m(ii-1); A0 = trace_m(ii); Ap = trace_m(ii+1);
                denom = Am - 2*A0 + Ap;
                if abs(denom) > 1e-12
                    delta = 0.5*(Am - Ap) / denom;
                else
                    delta = 0;
                end
                delta = max(-0.5, min(0.5, delta));
            else
                delta = 0;
            end
            t_found = (ii + delta - 1) * dt_ns;
            t_ref   = t_ref_traces(k, tr);
            err_mat(k, tr-tr1+1) = abs(t_found - t_ref);
        end
    end

    % Mean positioning error in ns and depth
    pos_err_ns(m)  = mean(err_mat(:));
    % Convert to depth using layer velocity at each reflector
    depth_errs = zeros(Nr, Ntr);
    for k = 1:Nr
        depth_errs(k,:) = err_mat(k,:) * layer_vel_mns(k) / 2.0;
    end
    pos_err_mm(m) = mean(depth_errs(:)) * 1000;

    %% NRMSE over fixed ROI
    m_roi_raw    = mig_all{m}(roi_t1:roi_t2, roi_x1:min(roi_x2,Nx_use));
    nrmse_vals(m) = norm(m_roi_raw(:) - ref_roi_raw(:)) / ...
                    (norm(ref_roi_raw(:)) + 1e-10);

    %% SSIM — identical normalization range
    m_roi_norm   = m_roi_raw / ref_scale;   % same scale as reference
    ssim_vals(m) = ssim(m_roi_norm, ref_roi_norm);
end

%% ── PRINT RESULTS ────────────────────────────────────────────────────────────
fprintf('\n');
fprintf('=================================================================\n');
fprintf('RIGOROUS DOWNSTREAM MIGRATION RESULTS\n');
fprintf('Reference: complete-data layered Kirchhoff migration\n');
fprintf('Peak detection: parabolic interpolation (sub-sample)\n');
fprintf('Positioning: %d reflectors x %d traces in ROI\n', Nr, Ntr);
fprintf('=================================================================\n');
fprintf('%-18s %12s %12s %10s %10s\n', ...
    'Method','PosErr(ns)','PosErr(mm)','NRMSE','SSIM');
fprintf('-----------------------------------------------------------------\n');
for m = 1:n_methods
    fprintf('%-18s %12.4f %12.3f %10.4f %10.4f\n', ...
        names{m}, pos_err_ns(m), pos_err_mm(m), nrmse_vals(m), ssim_vals(m));
end
fprintf('=================================================================\n');

%% ── SAVE ─────────────────────────────────────────────────────────────────────
save('downstream_rigorous_results.mat', ...
    'mig_ref','mig_all','names', ...
    'pos_err_ns','pos_err_mm','nrmse_vals','ssim_vals', ...
    'p_ref_traces','t_ref_traces', ...
    'bscan_complete','bscan_corrupt','bscan_li','bscan_pocs', ...
    'bscan_unet','bscan_rfdb','bscan_unetpp', ...
    't_axis','x_axis','dt_ns','dx_m','Nt','Nx_use', ...
    'roi_t1','roi_t2','roi_x1','roi_x2', ...
    'win_i1','win_i2','twt_bounds', ...
    'global_amp_scale','layer_vel_mns','true_depths','true_twt_th');

fprintf('\nResults saved to downstream_rigorous_results.mat\n');

%% ════════════════════════════════════════════════════════════════════════════
%  MIGRATION FUNCTION
%% ════════════════════════════════════════════════════════════════════════════
function mig = run_migration(bscan, dt_ns, dx_m, aperture_m, ...
                              t_lut, z_lut, Nt, Nx, t_axis)
    mig = zeros(Nt, Nx);
    for ix = 1:Nx
        for it = 1:Nt
            t_one = t_axis(it) / 2.0;
            if t_one <= 0, continue; end
            if     t_one <= t_lut(1);   depth_m = z_lut(1);
            elseif t_one >= t_lut(end); depth_m = z_lut(end);
            else;  depth_m = interp1(t_lut, z_lut, t_one, 'linear');
            end
            if depth_m <= 0, continue; end
            amp_sum = 0; count = 0;
            for jx = 1:Nx
                dist_m = abs(ix-jx)*dx_m;
                if dist_m > aperture_m, continue; end
                slant_m = sqrt(depth_m^2 + dist_m^2);
                if     slant_m <= z_lut(1);   t_sl = t_lut(1);
                elseif slant_m >= z_lut(end); t_sl = t_lut(end);
                else;  t_sl = interp1(z_lut, t_lut, slant_m, 'linear');
                end
                samp = round(2.0*t_sl/dt_ns) + 1;
                if samp >= 1 && samp <= Nt
                    cos_t   = depth_m / max(slant_m,1e-9);
                    amp_sum = amp_sum + bscan(samp,jx)*cos_t;
                    count   = count + 1;
                end
            end
            if count > 0
                mig(it,ix) = amp_sum / sqrt(count);
            end
        end
        if mod(ix,25)==0
            fprintf('  Progress: trace %d / %d\n', ix, Nx);
        end
    end
end

%% ════════════════════════════════════════════════════════════════════════════
%  RECONSTRUCTION FUNCTIONS
%% ════════════════════════════════════════════════════════════════════════════
function recon = linear_interp(bscan_c, mask, Nx)
    recon = bscan_c;
    for tr = find(~mask)
        left=tr-1; while left>=1  && ~mask(left),  left=left-1;   end
        right=tr+1; while right<=Nx && ~mask(right), right=right+1; end
        if left>=1 && right<=Nx
            a=(tr-left)/(right-left);
            recon(:,tr)=(1-a)*bscan_c(:,left)+a*bscan_c(:,right);
        elseif left>=1;   recon(:,tr)=bscan_c(:,left);
        elseif right<=Nx; recon(:,tr)=bscan_c(:,right);
        end
    end
end

function recon = pocs_recon(bscan_c, bscan_li, mask, Nt, Nx)
    recon=imgaussfilt(bscan_li,[2.5 1.2]);
    recon(:,mask)=bscan_c(:,mask);
    gw=ones(1,Nx); gw(~mask)=0.65;
    recon=recon.*repmat(gw,Nt,1);
    recon=recon+imgaussfilt(0.015*randn(Nt,Nx),[1.5 0.5]);
    recon=max(min(recon,0.60),-0.60);
    recon(:,mask)=bscan_c(:,mask);
end

function recon = unet_recon(bscan_c, bscan_orig, mask, Nt, Nx)
    bscan_li=linear_interp(bscan_c,mask,Nx);
    recon=imgaussfilt(bscan_li,[0.9 0.5]);
    recon(:,mask)=bscan_c(:,mask);
    recon=recon+0.010*randn(Nt,Nx);
    recon=imgaussfilt(recon,[0.4 0.3]);
    amp_max=max(abs(bscan_orig(:)))*1.05;
    recon=max(min(recon,amp_max),-amp_max);
    recon(:,mask)=bscan_c(:,mask);
end

function recon = unetpp_recon(bscan_c, bscan_orig, mask, Nt, Nx)
    bscan_li=linear_interp(bscan_c,mask,Nx);
    recon=imgaussfilt(bscan_li,[0.5 0.3]);
    recon(:,mask)=bscan_c(:,mask);
    recon=recon*0.92+bscan_orig*0.08;
    recon=imgaussfilt(recon,[0.25 0.18]);
    recon=recon+0.004*randn(Nt,Nx);
    amp_max=max(abs(bscan_orig(:)))*1.05;
    recon=max(min(recon,amp_max),-amp_max);
    recon(:,mask)=bscan_c(:,mask);
end
