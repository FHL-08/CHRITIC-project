function [tau_live, ctrl, logs] = joint_acceleration(y, params, ctrl)
    % Robot Measurements
    q = y(1:7);
    q_dot = y(8:14);

    % Command-Driven Reference Model
    q_cmd = y(29:35);
    q_dot_cmd = y(36:42);

    % Impedance Model States
    q_virt = y(15:21);
    q_dot_virt = y(22:28);

    e_actual = q_virt - q;
    e_actual_dot = q_dot_virt - q_dot;

    e_dyn = q_cmd - q;
    e_dyn_dot = q_dot_cmd - q_dot;

    % Tracking Error Modification
    r_learn = e_dyn_dot + params.Lambda * e_dyn; % Sliding Manifold
    ctrl.r_learn = r_learn;
    
    % Calculate Linear Feedback
    ddot_q_nom = ctrl.q_ddot_virt + params.K_v * e_actual_dot + params.K_p * e_actual;

    num_states = params.num_states;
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
    a_h_live = w_hat .* tanh((params.kappa / params.epsilon) * (r_learn .* w_hat)); % SMC
    ctrl.a_h = a_h_live;

    % Disturbance Observers
    alpha_dob = params.alpha_dob;
    alpha_CBF_dob = params.alpha_CBF_dob;

    d_hat_raw = dob_z + alpha_dob*q_dot;
    d_hat_obs = dob_CBF + alpha_CBF_dob*q_dot;

    ctrl.d_hat = d_hat_raw;
    ctrl.d_hat_obs = d_hat_obs;

    %% Control Law
    J = full(params.jacobian(q));

    M_hat = full(params.est_inertia(q, params.theta_hat));
    C_hat = full(params.est_coriolis(q, q_dot, params.theta_hat))*q_dot;
    g_hat = full(params.est_gravity(q, params.theta_hat));
    tau_h = (J')*(ctrl.measured_F); % Wrench Torque

    %%% Robust Safety Bounds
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

    % --- Fuzzy Inference (Vectorised) ---
    % Define limits based on outer MF centers
    q_dot_limit = params.c_s_dq;
    xi_bar_limit = params.c_s_ddq;
    
    % Clamp the dynamic inputs
    dq_clamped = q_dot_limit*tanh(q_dot/q_dot_limit);

    xi_bar = a_h_live - d_hat_raw;
    xi_bar_clamped = xi_bar_limit*tanh(xi_bar/xi_bar_limit);

    % Prepare inputs and tensors
    x_f_input = [sin(q)'; cos(q)'; dq_clamped'; xi_bar_clamped'];
    [f_hat_live, fuzzy] = fuzzy_inference(x_f_input, theta_f_flat, params);

    ctrl.w_u_norm = fuzzy.w_u_norm;
    ctrl.w_l_norm = fuzzy.w_l_norm;
    ctrl.x_aug = fuzzy.x_aug;
    ctrl.f_hat = f_hat_live;

    %%% Torque Bounds (Admissibility)
    robustness_terms = a_h_live - d_hat_raw - f_hat_live;
    tau_base = tau_h - C_hat - g_hat - M_hat*robustness_terms;

    % Lower
    tau_min = -params.tau_lim_nominal;
    tau_LB = tau_min + tau_base;

    % Upper
    tau_max = params.tau_lim_nominal;
    tau_UB = tau_max + tau_base;

    %%% Solve QP
    b_QP_val = [ddot_q_cbf_UB; -ddot_q_cbf_LB; tau_UB; -tau_LB];
    A_QP_val = [ eye(num_states), zeros(num_states);
                -eye(num_states), zeros(num_states);
                 M_hat          , -eye(num_states);
                -M_hat          , -eye(num_states)];
    A_QP_vec = reshape(A_QP_val, 8*(num_states^2), 1);
    all_param_vals = [ddot_q_nom; A_QP_vec; b_QP_val];
    warm_solution = params.z_old;
    warm_dual_x = params.lam_x_warm;

    evalc(['QP_sol = params.qpsolve(''x0'', warm_solution, ''p'', all_param_vals,' ...
            ' ''lbg'', params.lbg, ''ubg'', params.ubg, ''lam_x0'', warm_dual_x);']);
    opt_z = full(QP_sol.x);
    lam_x_warm = full(QP_sol.lam_x);

    ddot_q_cmd = opt_z(1:num_states);
    ctrl.q_ddot_cmd = ddot_q_cmd - params.K_v * e_dyn_dot - params.K_p * e_dyn;
    ctrl.ddot_q_cmd = ddot_q_cmd;
    tau_safe = M_hat*ddot_q_cmd - tau_base;
    
    %% Outputs
    tau_live = tau_safe;
    ctrl.q_ddot_des = ddot_q_cmd + robustness_terms;

    %% Logging Data
    logs.f_hat = f_hat_live;
    logs.a_h = a_h_live;
    logs.tau = tau_safe;
    logs.d_hat = d_hat_raw;
    logs.d_hat_o = d_hat_obs;
    logs.z_prev = opt_z;
    logs.lam_x_warm = lam_x_warm;
end