function [tau_live, ctrl, logs] = joint_acceleration(y, params, ctrl)
    % Robot Measurements
    q = y(1:7);
    q_dot = y(8:14);

    % Model Measurements
    q_model = y(29:35);
    q_dot_model = y(36:42);
    q_ddot_model = model_acceleration(y, params, ctrl);

    e_dyn = q_model - q;
    e_dyn_dot = q_dot_model - q_dot;
    
    % Calculate Linear Feedback
    a_q = q_ddot_model + params.K_v * e_dyn_dot + params.K_p * e_dyn;

    num_inputs = params.num_inputs_f; num_states = params.num_states;
    num_rules = params.num_rules; num_consequent = params.num_consequent_params;
    theta_block_size = num_states * num_rules * num_consequent;

    idx_theta = 6*num_states + 1;
    theta_f_flat = y(idx_theta : idx_theta + theta_block_size - 1);

    idx_what = idx_theta + theta_block_size;
    w_hat = y(idx_what : idx_what + num_states - 1);
    
    idx_dob = idx_what + num_states;
    dob_z = y(idx_dob : idx_dob + num_states - 1);

    idx_dob_o = idx_dob + num_states;
    dob_CBF = y(idx_dob_o : idx_dob_o + num_states - 1);

    % Sliding Mode Compensator
    r_E = e_dyn_dot + params.Lambda * e_dyn; % Sliding Manifold
    a_h_live = w_hat .* tanh((params.kappa / params.epsilon) * (r_E .* w_hat)); % SMC

    ctrl.r_E = r_E;
    ctrl.a_h = a_h_live;

    % Define limits based on outer MF centers
    q_dot_limit = params.c_s_dq;
    xi_bar_limit = params.c_s_ddq;

    % Disturbance Observers
    alpha_dob = params.alpha_dob;
    alpha_CBF_dob = params.alpha_CBF_dob;

    d_hat_raw = dob_z + alpha_dob*q_dot;
    d_hat_obs = dob_CBF + alpha_CBF_dob*q_dot;

    ctrl.d_hat = d_hat_raw;
    ctrl.d_hat_obs = d_hat_obs;

    % Clamp the dynamic inputs
    xi_bar = a_h_live; % acceleration input
    dq_clamped = q_dot_limit*tanh(q_dot/q_dot_limit);
    xi_bar_clamped = xi_bar_limit*tanh(xi_bar/xi_bar_limit);

    % --- Fuzzy Inference (Vectorised) ---
    % Prepare inputs and tensors
    x_f_input = [sin(q)'; cos(q)'; dq_clamped'; xi_bar_clamped'];
    x_f_tensor = reshape(x_f_input, [1, num_inputs, num_states]);
    lmf_scale_tensor = reshape(params.lmf_scale, [1, num_inputs, 1]);
    
    % Firing Strengths
    mu_fu = exp(-(x_f_tensor - params.centre_u_all).^2 ./ (2 * params.sigma_u_all.^2));
    mu_fl = lmf_scale_tensor .* exp(-(x_f_tensor - params.centre_l_all).^2 ./ (2 * params.sigma_l_all.^2));

    w_u = reshape(prod(mu_fu, 2), [num_rules, num_states]);
    w_l = reshape(prod(mu_fl, 2), [num_rules, num_states]);

    w_sum_u = sum(w_u, 1);
    w_sum_l = sum(w_l, 1);

    tiny_idx_u = w_sum_u < 1e-6;
    w_sum_u(tiny_idx_u) = 1;
    w_u(:, tiny_idx_u) = 1/num_rules;

    tiny_idx_l = w_sum_l < 1e-6;
    w_sum_l(tiny_idx_l) = 1;
    w_l(:, tiny_idx_l) = 1/num_rules;

    w_u_norm = w_u ./ w_sum_u;
    w_l_norm = w_l ./ w_sum_l;

    ctrl.w_u_norm = w_u_norm;
    ctrl.w_l_norm = w_l_norm;
    
    % Consequents
    x_aug = [ones(1, num_states); x_f_input];
    theta_3d = permute(reshape(theta_f_flat', [num_consequent, num_rules, num_states]), [2, 1, 3]);
    x_aug_tensor = reshape(x_aug, [1, num_consequent, num_states]);
    y_rules = squeeze(sum(theta_3d .* x_aug_tensor, 2));

    ctrl.x_aug = x_aug;
    
    %% Fuzzy Ouput
    f_hat_live = (sum(y_rules .* w_l_norm, 1) + sum(y_rules .* w_u_norm, 1))' / 2;
    ctrl.f_hat = f_hat_live;

    %% Control Law
    J = full(params.jacobian(q));

    M_hat = full(params.est_inertia(q, params.theta_hat));
    M_diag = M_hat .* eye(num_states);
    M_off_diag = M_hat - M_diag; 

    C_hat = full(params.est_coriolis(q, q_dot, params.theta_hat))*q_dot;
    g_hat = full(params.est_gravity(q, params.theta_hat));
    tau_h = (J')*(ctrl.measured_F); % Wrench Torque

    % Lower Safety Bounds
    alpha_A = zeros(7, 1);
    alpha_A(params.vel_idx) = alpha_vA(q_dot, params);
    alpha_A(params.pos_idx) = alpha_pA(q, q_dot, params);

    ddot_q_rob_A = -(a_h_live + d_hat_obs) + params.ddot_q_marg;
    ddot_q_cbf_LB = alpha_A + ddot_q_rob_A;  

    % Upper Safety Bounds
    alpha_B = zeros(7, 1);
    alpha_B(params.vel_idx) = alpha_vB(q_dot, params);
    alpha_B(params.pos_idx) = alpha_pB(q, q_dot, params);

    ddot_q_rob_B = -(a_h_live + d_hat_obs) - params.ddot_q_marg;
    ddot_q_cbf_UB = alpha_B + ddot_q_rob_B;

    % Coupling Terms
    ddot_q_cbf = max(ddot_q_cbf_LB, min(a_q, ddot_q_cbf_UB));
    a_nom_safe = ddot_q_cbf + a_h_live - d_hat_raw - f_hat_live;
    tau_coupling = M_off_diag*a_nom_safe;
    dyn_terms = tau_h - C_hat - g_hat - tau_coupling;

    % Acceleration Bounds (Admissibility)
    tau_min = -params.tau_lim_nominal;
    ddot_q_min = (tau_min + dyn_terms)./diag(M_diag) + d_hat_raw + f_hat_live - a_h_live;
    ddot_q_LB = max(ddot_q_min, ddot_q_cbf_LB);

    tau_max = params.tau_lim_nominal;
    ddot_q_max = (tau_max + dyn_terms)./diag(M_diag) + d_hat_raw + f_hat_live - a_h_live;
    ddot_q_UB = min(ddot_q_max, ddot_q_cbf_UB);

    feasible_torque = (ddot_q_LB <= ddot_q_UB);

    ddot_q_cmd = ddot_q_cbf;
    ddot_q_cmd(feasible_torque) = max(ddot_q_LB(feasible_torque),...
                                    min(a_q(feasible_torque),...
                                        ddot_q_UB(feasible_torque)));

    a_nom_live = ddot_q_cmd + a_h_live - d_hat_raw - f_hat_live;
    tau_safe = M_diag*a_nom_live - dyn_terms;

    ctrl.ddot_q_cmd = ddot_q_cmd;
    
    %% Outputs
    tau_live = tau_safe;
    ctrl.q_ddot_des = a_nom_live;

    %% Logging Data
    logs.f_hat = f_hat_live;
    logs.a_h = a_h_live;
    logs.tau = tau_safe;
    logs.d_hat = d_hat_raw;
    logs.d_hat_o = d_hat_obs;
end