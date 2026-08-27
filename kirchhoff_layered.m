function migrated = kirchhoff_layered(bscan, dt_ns, dx_m, ...
                                       layer_depth, layer_vel_mns)
%% kirchhoff_layered.m
%  Kirchhoff migration with layered velocity model
%  Uses interval velocities for physically correct travel time computation
%
%  Inputs:
%    bscan         : (n_samples x n_traces) GPR B-scan
%    dt_ns         : time sampling interval in nanoseconds
%    dx_m          : trace spacing in metres
%    layer_depth   : depth to top of each layer in metres
%    layer_vel_mns : interval velocity in each layer in m/ns
%
%  Output:
%    migrated : (n_samples x n_traces) migrated GPR section
%
%  Author: Ibrar Iqbal

[Nt, Nx] = size(bscan);
migrated  = zeros(Nt, Nx);

%% BUILD DEPTH-TO-TIME LOOKUP TABLE
n_depth_pts = 2000;
z_max       = layer_depth(end) * 1.5;
z_lut       = linspace(0, z_max, n_depth_pts);
t_lut       = zeros(1, n_depth_pts);

n_layers = length(layer_depth) - 1;

for iz = 1:n_depth_pts
    z         = z_lut(iz);
    t_one_way = 0;
    for k = 1:n_layers
        z_top = layer_depth(k);
        z_bot = layer_depth(k+1);
        v     = layer_vel_mns(k);
        if z <= z_top
            break;
        elseif z >= z_bot
            t_one_way = t_one_way + (z_bot - z_top) / v;
        else
            t_one_way = t_one_way + (z - z_top) / v;
            break;
        end
    end
    % Handle depth beyond last defined layer
    if z > layer_depth(end)
        extra = z - layer_depth(end);
        t_one_way = t_one_way + extra / layer_vel_mns(end);
    end
    t_lut(iz) = t_one_way;
end

%% ENSURE LOOKUP TABLE IS STRICTLY MONOTONIC
% Remove duplicate or non-increasing values
[t_lut_u, ia] = unique(t_lut, 'stable');
z_lut_u       = z_lut(ia);

% Also ensure z_lut_u is unique for inverse lookup
[z_lut_u2, ib] = unique(z_lut_u, 'stable');
t_lut_u2       = t_lut_u(ib);

%% TIME AXIS
t_axis_ns = (0:Nt-1) * dt_ns;

fprintf('Building velocity model lookup table... done.\n');

%% KIRCHHOFF SUMMATION
for ix = 1:Nx
    for it = 1:Nt
        % Output two-way time
        twt_ns  = t_axis_ns(it);
        one_way = twt_ns / 2.0;

        % Find depth for this one-way time
        if one_way <= t_lut_u2(1)
            depth_m = z_lut_u2(1);
        elseif one_way >= t_lut_u2(end)
            depth_m = z_lut_u2(end);
        else
            depth_m = interp1(t_lut_u2, z_lut_u2, one_way, 'linear');
        end

        % Kirchhoff diffraction summation
        amp_sum = 0;
        count   = 0;

        for jx = 1:Nx
            dist_m      = abs(ix - jx) * dx_m;
            slant_depth = sqrt(depth_m^2 + dist_m^2);

            % One-way travel time for slant path
            if slant_depth <= z_lut_u2(1)
                slant_t = t_lut_u2(1);
            elseif slant_depth >= z_lut_u2(end)
                slant_t = t_lut_u2(end);
            else
                slant_t = interp1(z_lut_u2, t_lut_u2, slant_depth, 'linear');
            end

            % Two-way travel time
            twt_slant_ns = 2.0 * slant_t;
            samp         = round(twt_slant_ns / dt_ns) + 1;

            if samp >= 1 && samp <= Nt
                cos_theta = depth_m / max(slant_depth, 1e-9);
                amp_sum   = amp_sum + bscan(samp, jx) * cos_theta;
                count     = count + 1;
            end
        end

        if count > 0
            migrated(it, ix) = amp_sum / count;
        end
    end

    if mod(ix, 20) == 0
        fprintf('Migration progress: trace %d / %d\n', ix, Nx);
    end
end

fprintf('Layered Kirchhoff migration complete.\n');
end
