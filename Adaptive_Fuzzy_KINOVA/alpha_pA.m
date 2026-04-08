function out = alpha_pA(q, q_dot, params)
    % Initialize Output
    out = zeros(length(params.pos_idx));

    % Position and Velocity Constraints
    gamma_p = params.gamma_CBF_p;
    power = params.power;
    v_max = params.dq_max;
    if ~isempty(params.pos_idx)
        constrained_pos = q(params.pos_idx);
        p_max = params.q_max;

        constrained_vel = q_dot(params.pos_idx);
        v_max_p = v_max(params.pos_idx);

        pos_term_left = (max(0, -constrained_pos)./p_max).^power;
        vel_term_left = (max(0, -constrained_vel)./v_max_p);

        h_left = 1 - pos_term_left - vel_term_left;
        L_f_left = ((power*constrained_vel)./p_max).*(max(0, -constrained_pos)./p_max).^(power - 1);

        out = - v_max_p .* (L_f_left + gamma_p * h_left);
    else
        disp("Error [alpha_pA]: empty velocity indexes.");
    end
end
