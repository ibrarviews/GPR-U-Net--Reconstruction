function migrated = kirchhoff_layered_v2(bscan, dt_ns, dx_m, ...
                                          layer_depth, layer_vel_mns)
%% kirchhoff_layered_v2.m
%  Kirchhoff time migration with layered velocity model
%  Correct two-way travel time via Dix interval velocity accumulation
%
%  Key physics:
%  - For a horizontal reflector at depth z in layer k, the two-way
%    travel time at zero offset = 2*z/v_interval(k)
%  - For a slant path to a surface offset, travel passes through
%    multiple layers — we accumulate travel time layer by layer
%  - Obliquity factor cos(theta) applied for amplitude correction
%
%  Author: Ibrar Iqbal

[Nt, Nx] = size(bscan);
migrated  = zeros(Nt, Nx);
n_layers  = length(layer_depth) - 1;

%% PRE-COMPUTE CUMULATIVE ONE-WAY TIMES AT LAYER BOUNDARIES
% This gives the one-way time to reach each layer interface
cum_time  = zeros(1, n_layers+1);   % one-way time to top of each layer
for k = 1:n_layers
    thickness    = layer_depth(k+1) - layer_depth(k);
    cum_time(k+1) = cum_time(k) + thickness / layer_vel_mns(k);
end

fprintf('Cumulative one-way times to layer boundaries (ns):\n');
for k = 1:length(cum_time)
    fprintf('  Interface %d at depth %.3f m: t=%.3f ns\n', ...
        k-1, layer_depth(k), cum_time(k));
end

%% HELPER: compute one-way travel time to depth z through layered model
% This accumulates travel time through all overlying layers correctly

    function t = depth_to_time(z)
        t = 0;
        for kk = 1:n_layers
            z_top = layer_depth(kk);
            z_bot = layer_depth(kk+1);
            v     = layer_vel_mns(kk);
            if z <= z_top
                break;
            elseif z >= z_bot
                t = t + (z_bot - z_top) / v;
            else
                t = t + (z - z_top) / v;
                break;
            end
        end
        % Below last defined interface — use last layer velocity
        if z > layer_depth(end)
            t = t + (z - layer_depth(end)) / layer_vel_mns(end);
        end
    end

%% BUILD DEPTH LOOKUP TABLE for fast computation
% Map each time sample to its corresponding depth
n_lut   = 5000;
z_max   = layer_depth(end) + 0.200;   % a little beyond last layer
z_lut   = linspace(0, z_max, n_lut);
t_lut   = zeros(1, n_lut);

for iz = 1:n_lut
    t_lut(iz) = depth_to_time(z_lut(iz));
end

% Ensure strictly increasing for interpolation
% (should be by construction but enforce for safety)
[t_lut, sort_idx] = sort(t_lut);
z_lut = z_lut(sort_idx);
[t_lut, ui] = unique(t_lut);
z_lut = z_lut(ui);

%% TIME AXIS
t_axis = (0:Nt-1) * dt_ns;

fprintf('Starting Kirchhoff summation (%d x %d)...\n', Nt, Nx);

%% KIRCHHOFF SUMMATION
for ix = 1:Nx
    for it = 1:Nt
        % Output two-way time at this sample
        twt_out = t_axis(it);
        t_one   = twt_out / 2.0;   % one-way time

        % Convert one-way time to depth using lookup
        if t_one <= 0
            continue;
        elseif t_one <= t_lut(1)
            depth_m = z_lut(1);
        elseif t_one >= t_lut(end)
            depth_m = z_lut(end);
        else
            depth_m = interp1(t_lut, z_lut, t_one, 'linear', 'extrap');
        end

        if depth_m <= 0
            continue;
        end

        % Aperture limit — only sum traces within physically meaningful range
        % Max horizontal distance = 3 * depth (generous aperture)
        max_dist = 3.0 * depth_m;

        amp_sum = 0;
        count   = 0;

        for jx = 1:Nx
            % Horizontal offset
            dist_m = abs(ix - jx) * dx_m;

            % Skip traces beyond aperture
            if dist_m > max_dist
                continue;
            end

            % Slant path length to diffractor at depth
            slant_m = sqrt(depth_m^2 + dist_m^2);

            % One-way travel time along slant path through layered model
            if slant_m <= z_lut(1)
                t_slant = t_lut(1);
            elseif slant_m >= z_lut(end)
                t_slant = t_lut(end);
            else
                t_slant = interp1(z_lut, t_lut, slant_m, 'linear', 'extrap');
            end

            % Two-way travel time for this diffractor
            twt_slant = 2.0 * t_slant;
            samp      = round(twt_slant / dt_ns) + 1;

            if samp >= 1 && samp <= Nt
                % Obliquity factor (cosine of incidence angle)
                cos_theta = depth_m / slant_m;
                amp_sum   = amp_sum + bscan(samp, jx) * cos_theta;
                count     = count + 1;
            end
        end

        if count > 0
            migrated(it, ix) = amp_sum / sqrt(count);
        end
    end

    if mod(ix, 25) == 0
        fprintf('  Progress: trace %d / %d\n', ix, Nx);
    end
end

fprintf('Migration complete.\n');
end
