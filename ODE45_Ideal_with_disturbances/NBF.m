function out = NBF(q, q_dot, params)
    % Initialize Output
    num_states = length(params.vel_idx) + length(params.pos_idx);
    num_cols = size(q, 2);
    out = zeros(num_states, num_cols);

    % Velocity Constraints
    v_max = params.dq_max;
    if ~isempty(params.vel_idx)
        constrained_vel = q_dot(params.vel_idx, :);
        h_right = v_max(params.vel_idx) - constrained_vel;
        h_left = v_max(params.vel_idx) + constrained_vel;
        out(params.vel_idx, :) = min(h_left, h_right);
    else
        disp("Error [NBF]: empty velocity indexes.");
    end

    % Position Constraitns
    power = params.power;
    if ~isempty(params.pos_idx)
        constrained_pos = q(params.pos_idx, :);
        p_max = params.q_max;

        constrained_vel = q_dot(params.pos_idx, :);
        v_max_p = v_max(params.pos_idx);

        pos_term_left = (max(0, -constrained_pos)./p_max).^power;
        vel_term_left = (max(0, -constrained_vel)./v_max_p);
        h_left = 1 - pos_term_left - vel_term_left;

        pos_term_right = (max(0, constrained_pos)./p_max).^power;
        vel_term_right = (max(0, constrained_vel)./v_max_p);
        h_right = 1 - pos_term_right - vel_term_right;

        out(params.pos_idx, :) = min(h_left, h_right);
    else
        disp("Error [NBF]: empty position indexes.");
    end
end
