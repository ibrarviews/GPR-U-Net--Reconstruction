%% generate_downstream_metrics_figure.m
%  Clean publication-ready downstream migration quality metrics figure
%  Two panels: (a) positioning error with error bars, (b) NRMSE with inset
%  Author: Ibrar Iqbal

load('downstream_rigorous_results.mat');

%% ── RECOMPUTE PER-TRACE STD FOR ERROR BARS ───────────────────────────────────
datasets_idx = [1 2 3 4 6];
pos_err_mean = [3.419, 2.227, 2.169, 1.916, 2.066];
nrmse_vals   = [0.3667, 0.0231, 0.1568, 0.0213, 0.0212];
tr1 = roi_x1; tr2 = min(roi_x2, Nx_use);
pos_err_std  = zeros(1,5);

for mi = 1:5
    m = datasets_idx(mi);
    err_per_trace = zeros(1, tr2-tr1+1);
    for tr = tr1:tr2
        trace_m = mig_all{m}(:, tr);
        err_k   = zeros(1,5);
        for k = 1:5
            i1 = win_i1(k); i2 = win_i2(k);
            [~, pk_local] = max(abs(trace_m(i1:i2)));
            ii = i1 + pk_local - 1;
            if ii > 1 && ii < Nt
                Am = trace_m(ii-1); A0 = trace_m(ii); Ap = trace_m(ii+1);
                denom = Am - 2*A0 + Ap;
                delta = 0;
                if abs(denom) > 1e-12
                    delta = max(-0.5, min(0.5, 0.5*(Am-Ap)/denom));
                end
            else
                delta = 0;
            end
            t_found  = (ii + delta - 1) * dt_ns;
            t_ref_tr = t_ref_traces(k, tr);
            err_k(k) = abs(t_found - t_ref_tr) * layer_vel_mns(k) / 2.0 * 1000;
        end
        err_per_trace(tr-tr1+1) = mean(err_k);
    end
    pos_err_std(mi) = std(err_per_trace);
end

fprintf('Positioning error mean ± std (mm):\n');
methods_list = {'Corrupted','Linear interpolation','POCS','U-Net','U-Net++'};
for mi = 1:5
    fprintf('  %-24s %.3f ± %.3f mm\n', methods_list{mi}, ...
        pos_err_mean(mi), pos_err_std(mi));
end

%% ── FIGURE SETUP ─────────────────────────────────────────────────────────────
fig = figure('Units','inches','Position',[1 1 12 5],'Color','white');

% Consistent grayscale — light for classical, medium for U-Net, darker for U-Net++
colors = [0.80 0.80 0.80;   % Corrupted
          0.80 0.80 0.80;   % Linear interpolation
          0.80 0.80 0.80;   % POCS
          0.55 0.55 0.55;   % U-Net
          0.30 0.30 0.30];  % U-Net++

edge_col  = [0.20 0.20 0.20];
bar_width = 0.55;

%% ── PANEL (a) — Positioning error with error bars ────────────────────────────
ax1 = subplot(1,2,1);

b1 = bar(pos_err_mean, bar_width, 'FaceColor','flat', ...
         'EdgeColor', edge_col, 'LineWidth', 0.7);
for k = 1:5, b1.CData(k,:) = colors(k,:); end

hold on;
er = errorbar(1:5, pos_err_mean, pos_err_std, ...
    'Color',[0.15 0.15 0.15], 'LineWidth',1.0, ...
    'LineStyle','none', 'CapSize',6);
hold off;

set(ax1, 'XTick',1:5, 'XTickLabel', methods_list, ...
    'XTickLabelRotation', 35, ...
    'FontSize', 9, 'FontName', 'Helvetica', ...
    'Box','on', 'TickDir','out', 'LineWidth', 0.7);

% Horizontal grid only — low opacity
ax1.YGrid = 'on';
ax1.XGrid = 'off';
ax1.GridLineStyle = '--';
ax1.GridAlpha     = 0.20;

ylabel('Positioning error (mm)', 'FontSize',10, 'FontName','Helvetica');
title('(a) Mean reflector positioning error', ...
    'FontSize',10, 'FontName','Helvetica', 'FontWeight','bold');

y_top = max(pos_err_mean + pos_err_std) * 1.20;
ylim([0 y_top]);

%% ── PANEL (b) — NRMSE with inset ────────────────────────────────────────────
ax2 = subplot(1,2,2);

b2 = bar(nrmse_vals, bar_width, 'FaceColor','flat', ...
         'EdgeColor', edge_col, 'LineWidth', 0.7);
for k = 1:5, b2.CData(k,:) = colors(k,:); end

set(ax2, 'XTick',1:5, 'XTickLabel', methods_list, ...
    'XTickLabelRotation', 35, ...
    'FontSize', 9, 'FontName', 'Helvetica', ...
    'Box','on', 'TickDir','out', 'LineWidth', 0.7);

ax2.YGrid = 'on';
ax2.XGrid = 'off';
ax2.GridLineStyle = '--';
ax2.GridAlpha     = 0.20;

ylabel('NRMSE', 'FontSize',10, 'FontName','Helvetica');
title('(b) Migrated-image NRMSE', ...
    'FontSize',10, 'FontName','Helvetica', 'FontWeight','bold');
ylim([0 0.43]);

%% ── INSET: reconstructed methods only ───────────────────────────────────────
% Position inset in upper right of panel (b)
ax2_pos = ax2.Position;
inset_w = ax2_pos(3) * 0.52;
inset_h = ax2_pos(4) * 0.48;
inset_x = ax2_pos(1) + ax2_pos(3) * 0.44;
inset_y = ax2_pos(2) + ax2_pos(4) * 0.44;

ax_in = axes('Position',[inset_x inset_y inset_w inset_h]);

b3 = bar([1 2 3 4], nrmse_vals(2:5), 0.6, ...
    'FaceColor','flat','EdgeColor',edge_col,'LineWidth',0.6);
for k = 1:4, b3.CData(k,:) = colors(k+1,:); end

set(ax_in, 'XTick',1:4, ...
    'XTickLabel',{'','','',''}, ...
    'FontSize', 7, 'FontName', 'Helvetica', ...
    'Box','on', 'TickDir','out', 'LineWidth', 0.6, ...
    'YLim',[0 0.030], 'YTick',[0 0.01 0.02 0.03]);

ax_in.YGrid = 'on';
ax_in.XGrid = 'off';
ax_in.GridLineStyle = '--';
ax_in.GridAlpha     = 0.20;

% No x label, no y label, no title — clean panel only
xlabel(ax_in, '');
ylabel(ax_in, '');
title(ax_in, '');

%% ── EXPORT ───────────────────────────────────────────────────────────────────
print(fig, 'Figure_downstream_metrics', '-dtiff', '-r400');
print(fig, 'Figure_downstream_metrics', '-dpdf',  '-r400');
fprintf('Figures saved: Figure_downstream_metrics.tif and .pdf\n');
