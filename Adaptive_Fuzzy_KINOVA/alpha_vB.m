function out = alpha_vB(q_dot, params)
    % Initialize Output
    out = zeros(length(params.vel_idx));

    % Velocity Constraints
    gamma_v = params.gamma_CBF_v;
    v_max = params.dq_max;
    
    if ~isempty(params.vel_idx)
        constrained_vel = q_dot(params.vel_idx);
        h_right = v_max(params.vel_idx) - constrained_vel;
        out = gamma_v * h_right;
    else
        disp("Error [alpha_vB]: empty velocity indexes.");
    end
end
