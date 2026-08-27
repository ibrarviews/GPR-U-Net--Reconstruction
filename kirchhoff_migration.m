function migrated = kirchhoff_migration(bscan, dt_ns, dx_m, vel_mns)
%% kirchhoff_migration.m
%  Kirchhoff time migration for GPR B-scan data
%  
%  Inputs:
%    bscan   : (n_samples x n_traces) GPR B-scan matrix
%    dt_ns   : time sampling interval in nanoseconds
%    dx_m    : trace spacing in metres
%    vel_mns : subsurface velocity in m/ns (assumed constant)
%
%  Output:
%    migrated : (n_samples x n_traces) migrated GPR section
%
%  Author: Ibrar Iqbal

[Nt, Nx] = size(bscan);
migrated  = zeros(Nt, Nx);

% Convert time axis to metres using velocity
% depth_m = (t_ns * vel_mns) / 2  (two-way travel time)

for ix = 1:Nx          % output trace position
    for it = 1:Nt      % output time sample (depth)
        
        % True depth of this output sample
        t0_ns = (it - 1) * dt_ns;
        depth_m = (t0_ns * vel_mns) / 2.0;
        
        % Sum contributions from all input traces (diffraction summation)
        amplitude_sum = 0.0;
        count = 0;
        
        for jx = 1:Nx   % input trace
            
            % Horizontal distance between output and input trace
            dist_m = abs(ix - jx) * dx_m;
            
            % Two-way travel time to this input trace
            twt_ns = (2.0 / vel_mns) * sqrt(depth_m^2 + dist_m^2);
            
            % Convert to sample index
            sample_idx = round(twt_ns / dt_ns) + 1;
            
            % Check bounds
            if sample_idx >= 1 && sample_idx <= Nt
                % Apply cosine taper (obliquity factor)
                cos_theta = depth_m / sqrt(depth_m^2 + dist_m^2);
                
                amplitude_sum = amplitude_sum + ...
                    bscan(sample_idx, jx) * cos_theta;
                count = count + 1;
            end
        end
        
        % Normalize by number of contributions
        if count > 0
            migrated(it, ix) = amplitude_sum / count;
        end
    end
    
    % Progress indicator
    if mod(ix, 20) == 0
        fprintf('Migration progress: trace %d / %d\n', ix, Nx);
    end
end

fprintf('Migration complete.\n');
end