function out = alpha_vA(q_dot, params)
    % Initialize Output
    out = zeros(length(params.vel_idx));

    % Velocity Constraints
    gamma_v = params.gamma_CBF_v;
    v_max = params.dq_max;
    
    if ~isempty(params.vel_idx)
        constrained_vel = q_dot(params.vel_idx);
        h_left = v_max(params.vel_idx) + constrained_vel;
        out = - gamma_v * h_left;
    else
        disp("Error [alpha_vA]: empty velocity indexes.");
    end
end
