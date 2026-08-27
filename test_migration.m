%% test_migration.m
%  Quick test to verify Kirchhoff migration works correctly
%  Author: Ibrar Iqbal

close all; clear; clc;
rng(42);

%% PARAMETERS — matching manuscript
n_traces     = 256;
n_samples    = 256;
dt_ns        = 0.10;
t_max_ns     = 25.0;
scan_width_m = 0.50;
freq_mhz     = 300.0;
dx_m         = scan_width_m / n_traces;
vel_mns      = 0.12;   % average velocity m/ns

t_axis = (0 : n_samples-1) * dt_ns;
x_axis = linspace(0, scan_width_m, n_traces);

%% GENERATE CLEAN B-SCAN
fprintf('Generating synthetic B-scan...\n');
layer_depth = [0.000, 0.450, 0.525, 0.636, 0.736, 0.800];
layer_eps   = [1.0,   4.0,   8.0,  12.0,  20.0,   6.0];
c0          = 3e8;
layer_vel   = c0 ./ sqrt(layer_eps);
n_layers    = length(layer_depth);
wav         = ricker_wavelet(freq_mhz, dt_ns, t_max_ns);
wlen        = length(wav);
bscan       = zeros(n_samples, n_traces);

for k = 1:n_layers-1
    R     = (sqrt(layer_eps(k+1)) - sqrt(layer_eps(k))) / ...
            (sqrt(layer_eps(k+1)) + sqrt(layer_eps(k)));
    decay = exp(-0.12*k);
    vel1  = layer_vel(k);
    depth = layer_depth(k+1);
    for tr = 1:n_traces
        x    = x_axis(tr);
        dloc = depth + 0.015*sin(2*pi*x/scan_width_m*k + k*0.8);
        twt  = 2.0*dloc/vel1*1e9;
        if twt >= t_max_ns-1.0, continue; end
        idx = round(twt/dt_ns)+1;
        if idx<1 || idx+wlen-1>n_samples, continue; end
        bscan(idx:idx+wlen-1,tr) = bscan(idx:idx+wlen-1,tr) + R*decay*wav;
    end
end
bscan = bscan + 0.015*randn(n_samples, n_traces);
bscan = bscan / max(abs(bscan(:)));

fprintf('B-scan generated. Size: %d x %d\n', size(bscan));

%% RUN MIGRATION
fprintf('Running Kirchhoff migration...\n');
tic;
migrated = kirchhoff_migration(bscan, dt_ns, dx_m, vel_mns);
toc;

%% PLOT COMPARISON
fig = figure('Units','centimeters','Position',[2 2 20 8]);
fig.Color = 'white';

subplot(1,2,1);
imagesc(x_axis, t_axis, bscan);
colormap(gca, gray);
caxis([-0.5 0.5]);
xlabel('Position (m)'); ylabel('Time (ns)');
title('Original B-scan');
colorbar;

subplot(1,2,2);
imagesc(x_axis, t_axis, migrated);
colormap(gca, gray);
caxis([-0.3 0.3]);
xlabel('Position (m)'); ylabel('Time (ns)');
title('Kirchhoff Migrated');
colorbar;

sgtitle('Migration Test — Verify Reflector Focusing');
fprintf('Done. Check figure for correct reflector focusing.\n');