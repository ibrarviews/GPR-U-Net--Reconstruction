%% verify_migration.m
%  Step 1: Verify layered Kirchhoff migration focuses correctly
%  on complete synthetic GPR data before comparing any methods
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

t_axis = (0 : n_samples-1) * dt_ns;
x_axis = linspace(0, scan_width_m, n_traces);

%% LAYERED VELOCITY MODEL
layer_depth   = [0.000, 0.450, 0.525, 0.636, 0.736, 0.800];
layer_eps     = [1.0,   4.0,   8.0,  12.0,  20.0,   6.0];
c0            = 3e8;
layer_vel_ms  = c0 ./ sqrt(layer_eps);
layer_vel_mns = layer_vel_ms * 1e-9;

%% TRUE REFLECTOR POSITIONS
true_depths = layer_depth(2:end);
true_twt_ns = zeros(1, length(true_depths));

fprintf('=== TRUE REFLECTOR POSITIONS ===\n');
for k = 1:length(true_depths)
    % Correct two-way travel time using interval velocity of overlying layer
    twt = 2.0 * true_depths(k) / layer_vel_mns(k);
    true_twt_ns(k) = twt;
    fprintf('Reflector %d: depth=%.3f m | vel=%.4f m/ns | TWT=%.2f ns | sample=%d\n', ...
        k, true_depths(k), layer_vel_mns(k), twt, round(twt/dt_ns)+1);
end
fprintf('\n');

%% GENERATE CLEAN SYNTHETIC B-SCAN IN MATLAB
fprintf('Generating synthetic B-scan...\n');
wav  = ricker_wavelet(freq_mhz, dt_ns, t_max_ns);
wlen = length(wav);
bscan = zeros(n_samples, n_traces);

for k = 1:length(true_depths)
    R     = (sqrt(layer_eps(k+1)) - sqrt(layer_eps(k))) / ...
            (sqrt(layer_eps(k+1)) + sqrt(layer_eps(k)));
    decay = exp(-0.12*k);
    vel1  = layer_vel_mns(k);
    depth = true_depths(k);
    
    for tr = 1:n_traces
        x    = x_axis(tr);
        % Mild undulation — consistent with manuscript
        dloc = depth + 0.015*sin(2*pi*x/scan_width_m*k + k*0.8);
        twt  = 2.0*dloc/vel1;   % ns
        if twt >= t_max_ns - 1.0, continue; end
        idx = round(twt/dt_ns) + 1;
        if idx < 1 || idx+wlen-1 > n_samples, continue; end
        bscan(idx:idx+wlen-1, tr) = ...
            bscan(idx:idx+wlen-1, tr) + R*decay*wav;
    end
end

% Add mild noise and normalise
bscan = bscan + 0.015*randn(n_samples, n_traces);
for s = 1:n_samples
    bscan(s,:) = smooth(bscan(s,:), 3)';
end
bscan = bscan / max(abs(bscan(:)));

fprintf('B-scan generated. Size: %d x %d\n', size(bscan));

%% CHECK MEAN TRACE — verify reflector positions before migration
mean_trace = mean(bscan, 2);
figure('Units','centimeters','Position',[2 2 20 12],'Color','white');
subplot(2,3,1);
plot(t_axis, mean_trace, 'b-', 'LineWidth', 1.5);
hold on;
for k = 1:length(true_twt_ns)
    xline(true_twt_ns(k), 'r--', sprintf('R%d=%.1fns',k,true_twt_ns(k)), ...
        'LineWidth', 1.5, 'LabelVerticalAlignment','bottom');
end
xlabel('Time (ns)'); ylabel('Amplitude');
title('Mean B-scan trace (pre-migration)');
grid on; xlim([0 t_max_ns]);

%% DISPLAY B-SCAN
subplot(2,3,2);
imagesc(x_axis, t_axis, bscan);
colormap(gca, gray); caxis([-0.5 0.5]);
xlabel('Position (m)'); ylabel('Time (ns)');
title('Original B-scan');
colorbar;

%% APPLY LAYERED KIRCHHOFF MIGRATION
fprintf('\nApplying layered Kirchhoff migration to complete data...\n');
migrated = kirchhoff_layered_v2(bscan, dt_ns, dx_m, layer_depth, layer_vel_mns);
fprintf('Migration complete.\n');

%% DISPLAY MIGRATED SECTION
subplot(2,3,3);
vmax = max(abs(migrated(:))) * 0.8;
imagesc(x_axis, t_axis, migrated);
colormap(gca, gray); caxis([-vmax vmax]);
xlabel('Position (m)'); ylabel('Time (ns)');
title('Kirchhoff Migrated');
colorbar;

%% CHECK MEAN MIGRATED TRACE — verify focusing
mean_mig = mean(migrated, 2);
subplot(2,3,4);
plot(t_axis, mean_mig, 'b-', 'LineWidth', 1.5);
hold on;
for k = 1:length(true_twt_ns)
    xline(true_twt_ns(k), 'r--', sprintf('R%d=%.1fns',k,true_twt_ns(k)), ...
        'LineWidth', 1.5, 'LabelVerticalAlignment','bottom');
end
xlabel('Time (ns)'); ylabel('Amplitude');
title('Mean migrated trace');
grid on; xlim([0 t_max_ns]);

%% MEASURE PEAK POSITIONS IN MIGRATED TRACE
fprintf('\n=== MIGRATION VERIFICATION ===\n');
fprintf('%-12s %-12s %-12s %-12s\n', 'Reflector', 'True(ns)', 'Found(ns)', 'Error(ns)');
fprintf('%-12s %-12s %-12s %-12s\n', '---------', '--------', '---------', '---------');

win = 20;
found_twt = zeros(1, length(true_twt_ns));
for k = 1:length(true_twt_ns)
    true_samp = round(true_twt_ns(k)/dt_ns) + 1;
    true_samp = max(1, min(n_samples, true_samp));
    i1 = max(1, true_samp - win);
    i2 = min(n_samples, true_samp + win);
    [~, peak_local] = max(abs(mean_mig(i1:i2)));
    peak_samp  = i1 + peak_local - 1;
    found_t    = (peak_samp-1) * dt_ns;
    found_twt(k) = found_t;
    err        = abs(found_t - true_twt_ns(k));
    fprintf('R%-11d %-12.2f %-12.2f %-12.2f\n', k, true_twt_ns(k), found_t, err);
end

mean_err = mean(abs(found_twt - true_twt_ns));
fprintf('\nMean positioning error: %.2f ns\n', mean_err);

if mean_err < 1.0
    fprintf('>> MIGRATION VERIFICATION PASSED — reflectors focused correctly\n');
else
    fprintf('>> WARNING — mean error > 1.0 ns, migration may need adjustment\n');
end

%% ALSO SHOW ENVELOPE OF MIGRATED SECTION
env_mig = abs(hilbert(migrated));
subplot(2,3,5);
imagesc(x_axis, t_axis, env_mig);
colormap(gca, 'hot');
xlabel('Position (m)'); ylabel('Time (ns)');
title('Migration envelope (energy map)');
colorbar;

subplot(2,3,6);
mean_env = mean(env_mig, 2);
plot(t_axis, mean_env, 'r-', 'LineWidth', 1.5);
hold on;
for k = 1:length(true_twt_ns)
    xline(true_twt_ns(k), 'b--', sprintf('R%d',k), ...
        'LineWidth', 1.5);
end
xlabel('Time (ns)'); ylabel('Envelope amplitude');
title('Mean envelope — should peak at reflector times');
grid on; xlim([0 t_max_ns]);

sgtitle('Layered Kirchhoff Migration Verification', 'FontSize', 12);

fprintf('\nShare this figure to verify migration is working correctly.\n');
