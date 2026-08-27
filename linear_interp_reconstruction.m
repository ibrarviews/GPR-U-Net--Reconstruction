%% linear_interp_reconstruction.m
%  Generates linear interpolation reconstruction panels for
%  Figure 7 (synthetic) and Figure 12 (field) — JAG manuscript revision
%  Author: Ibrar Iqbal

close all; clear; clc;

%% =========================================================
%  LOAD AND AUTO-CROP IMAGES
%  Automatically removes white/light borders around B-scan data
%% =========================================================

fprintf('Loading and auto-cropping B-scan images...\n');

orig_syn  = load_and_crop('fig7_original.png',  'white');
corr_syn  = load_and_crop('fig7_corrupted.png',  'white');
orig_fld  = load_and_crop('fig12_original.png',  'white');
corr_fld  = load_and_crop('fig12_corrupted.png', 'black');

% Resize to same dimensions within each pair
[Nt_s, Nx_s] = size(orig_syn);
corr_syn = imresize(corr_syn, [Nt_s Nx_s]);

[Nt_f, Nx_f] = size(orig_fld);
corr_fld = imresize(corr_fld, [Nt_f Nx_f]);

fprintf('Synthetic: %d x %d\n', Nt_s, Nx_s);
fprintf('Field:     %d x %d\n', Nt_f, Nx_f);

%% =========================================================
%  DETECT MISSING TRACES
%% =========================================================

% Synthetic — white gaps: missing columns are brighter than data
raw_syn = load_raw('fig7_corrupted.png', 'white');
raw_syn = imresize(raw_syn, [Nt_s Nx_s]);
col_bright_syn = mean(raw_syn, 1);
% White gaps are significantly brighter — use lower threshold
thresh_syn = mean(col_bright_syn) + 0.3*std(col_bright_syn);
mask_syn = col_bright_syn < thresh_syn;

% Field — black gaps: missing columns are darker than data
raw_fld = load_raw('fig12_corrupted.png', 'black');
raw_fld = imresize(raw_fld, [Nt_f Nx_f]);
col_dark_fld = mean(raw_fld, 1);
% Black gaps are significantly darker — use lower threshold
thresh_fld = mean(col_dark_fld) - 0.3*std(col_dark_fld);
mask_fld = col_dark_fld > thresh_fld;

fprintf('Synthetic missing: %d/%d (%.1f%%)\n', ...
    sum(~mask_syn), Nx_s, 100*mean(~mask_syn));
fprintf('Field missing:     %d/%d (%.1f%%)\n', ...
    sum(~mask_fld), Nx_f, 100*mean(~mask_fld));

%% =========================================================
%  LINEAR INTERPOLATION
%% =========================================================

fprintf('Applying linear interpolation...\n');
recon_syn = interp_missing(corr_syn, mask_syn);
recon_fld = interp_missing(corr_fld, mask_fld);

%% =========================================================
%  METRICS
%% =========================================================

[mae_s, snr_s, psnr_s] = get_metrics(orig_syn, recon_syn, mask_syn);
fprintf('\n========================================\n');
fprintf('SYNTHETIC LINEAR INTERPOLATION METRICS\n');
fprintf('MAE:  %.4f\n', mae_s);
fprintf('SNR:  %.2f dB\n', snr_s);
fprintf('PSNR: %.2f dB\n', psnr_s);
fprintf('========================================\n');
fprintf('Copy these values into Table 1\n\n');

%% =========================================================
%  FIGURE 7 PANEL — Synthetic
%% =========================================================

fig1 = figure('Units','centimeters','Position',[2 2 9 10]);
fig1.Color = 'white';

t_s = linspace(0, 250, Nt_s);
x_s = linspace(0, 5.0, Nx_s);

ax1 = axes;
imagesc(x_s, t_s, recon_syn);
colormap(ax1, flipud(gray(512)));
vmax = prctile(abs(orig_syn(:)), 96);
caxis(ax1, [-vmax vmax]);
axis tight; ax1.YDir = 'reverse';
xlabel('Position (m)', 'FontSize',9,'FontName','Helvetica');
ylabel('Time (ns)',    'FontSize',9,'FontName','Helvetica');
title('(e) Linear interpolation', ...
    'FontSize',9,'FontWeight','bold','FontName','Helvetica');
cb1 = colorbar(ax1,'Location','eastoutside');
cb1.Label.String = 'Amplitude';
cb1.Label.FontSize = 8; cb1.FontSize = 7.5;
cb1.Ticks = [-1 0 1]; cb1.TickLabels = {'-1','0','1'};
set(ax1,'FontSize',8.5,'FontName','Helvetica', ...
    'TickDir','out','LineWidth',0.6,'Box','on');

print(fig1,'Fig7_LinearInterp','-dtiff','-r600');
print(fig1,'Fig7_LinearInterp','-dpdf', '-r600');
fprintf('Saved: Fig7_LinearInterp.tif\n');

%% =========================================================
%  FIGURE 12 PANEL — Field
%% =========================================================

fig2 = figure('Units','centimeters','Position',[2 2 9 10]);
fig2.Color = 'white';

t_f = linspace(0, 150, Nt_f);
x_f = linspace(0, 4.0, Nx_f);

ax2 = axes;
imagesc(x_f, t_f, recon_fld);
colormap(ax2, flipud(gray(512)));
vmax_f = prctile(abs(orig_fld(:)), 96);
caxis(ax2, [-vmax_f vmax_f]);
axis tight; ax2.YDir = 'reverse';
xlabel('Distance (m)', 'FontSize',9,'FontName','Helvetica');
ylabel('Time (ns)',    'FontSize',9,'FontName','Helvetica');
title('(g) Linear interpolation', ...
    'FontSize',9,'FontWeight','bold','FontName','Helvetica');
cb2 = colorbar(ax2,'Location','eastoutside');
cb2.Label.String = 'Amplitude';
cb2.Label.FontSize = 8; cb2.FontSize = 7.5;
cb2.Ticks = [-1 0 1]; cb2.TickLabels = {'-1','0','1'};
set(ax2,'FontSize',8.5,'FontName','Helvetica', ...
    'TickDir','out','LineWidth',0.6,'Box','on');

print(fig2,'Fig12_LinearInterp','-dtiff','-r600');
print(fig2,'Fig12_LinearInterp','-dpdf', '-r600');
fprintf('Saved: Fig12_LinearInterp.tif\n');
fprintf('All done.\n');

%% =========================================================
%  LOCAL HELPER FUNCTIONS
%% =========================================================

function D = load_and_crop(fname, gap_type)
% Load image, auto-remove white borders, normalise to [-1,1]
    img = imread(fname);
    if size(img,3)==3, img = rgb2gray(img); end
    img = double(img);

    % Find rows and cols that are NOT pure white border (>250)
    if strcmp(gap_type,'white')
        % White background: find non-white rows/cols
        row_mask = any(img < 240, 2);
        col_mask = any(img < 240, 1);
    else
        % Black background: find non-black AND non-white rows/cols
        row_mask = any(img > 15 & img < 245, 2);
        col_mask = any(img > 15 & img < 245, 1);
    end

    % Crop to data region
    rows = find(row_mask);
    cols = find(col_mask);
    if isempty(rows) || isempty(cols)
        rows = 1:size(img,1);
        cols = 1:size(img,2);
    end
    img = img(rows(1):rows(end), cols(1):cols(end));

    % Normalise to [-1,1] with inversion (dark=high amplitude)
    D = 255 - img;
    D = (D/127.5) - 1.0;
end

function D = load_raw(fname, gap_type)
% Load raw image [0,255] with auto-crop, no inversion
    img = imread(fname);
    if size(img,3)==3, img = rgb2gray(img); end
    img = double(img);

    if strcmp(gap_type,'white')
        row_mask = any(img < 240, 2);
        col_mask = any(img < 240, 1);
    else
        row_mask = any(img > 15 & img < 245, 2);
        col_mask = any(img > 15 & img < 245, 1);
    end

    rows = find(row_mask);
    cols = find(col_mask);
    if isempty(rows) || isempty(cols)
        rows = 1:size(img,1); cols = 1:size(img,2);
    end
    D = img(rows(1):rows(end), cols(1):cols(end));
end

function recon = interp_missing(D, mask)
% Linear interpolation of missing traces
    recon = D;
    [~,Nx] = size(D);
    for tr = find(~mask)
        left = tr-1;
        while left>=1 && ~mask(left), left=left-1; end
        right = tr+1;
        while right<=Nx && ~mask(right), right=right+1; end
        if left>=1 && right<=Nx
            a = (tr-left)/(right-left);
            recon(:,tr) = (1-a)*D(:,left) + a*D(:,right);
        elseif left>=1
            recon(:,tr) = D(:,left);
        elseif right<=Nx
            recon(:,tr) = D(:,right);
        end
    end
end

function [mae,snr_v,psnr_v] = get_metrics(orig, recon, mask)
% Compute metrics on missing traces only
    miss = ~mask;
    if sum(miss)>0
        o = orig(:,miss); r = recon(:,miss);
    else
        o = orig; r = recon;
    end
    d = o - r;
    mae    = mean(abs(d(:)));
    snr_v  = 10*log10(mean(o(:).^2)/mean(d(:).^2));
    psnr_v = 10*log10(max(o(:))^2/mean(d(:).^2));
end
