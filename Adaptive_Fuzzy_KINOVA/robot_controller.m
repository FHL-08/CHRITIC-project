function [tau_safe, ctrl, logs] = robot_controller(t, y, params)
    % ROBOT_CONTROLLER 
    % Computes Torque and Adaptation Rates.
    %% Unpack Necessary Params & States
    gamma_f = params.gamma_f; gamma_w = params.gamma_w;
    sigma_w = params.sigma_w; vartheta = params.vartheta; varepsilon  = params.varepsilon;
    alpha_dob = params.alpha_dob;
    alpha_CBF_dob = params.alpha_CBF_dob;
    
    % Fuzzy / Regressor params
    num_states = params.num_states;
    num_rules = params.num_rules; 
    num_consequent = params.num_consequent_params;
    
    % Impedance Model States
    q_virt = y(15:21);
    q_dot_virt = y(22:28);
    
    % Adaptive Parameters (Unpacking)
    theta_block_size = num_states * num_rules * num_consequent;
    idx_theta = 6*num_states + 1;
    theta_f_flat = y(idx_theta : idx_theta + theta_block_size - 1);
    
    idx_what = idx_theta + theta_block_size;
    w_hat = y(idx_what : idx_what + num_states - 1);

    %% Impedance Trajectory & Virtual Dynamics
    virt_params = struct('q_virt', q_virt, 'q_dot_virt', q_dot_virt, ...
                         'M_d', params.M_d, 'K_d', params.K_d, 'B_d', params.B_d, ...
                         'jacobian', params.jacobian, 'dot_jacobian', params.dot_jacobian, ...
                         'kinematics', params.kinematics, 'grad_manipulability', params.grad_manipulability);
                         
    z_d = [-0.10857937593446423; 0.6166151451748437; 0.667087828094798;
           -1.00006464761673; 0.0007970376813502642; 0.5692036732274044];
    virt_params.z_d = z_d;
    virt_params.dot_z_d = zeros(6,1); virt_params.ddot_z_d = zeros(6,1);
    
    % External Wrench Interaction
    t_start = 5;
    t_end   = 7;

    % Gaussian parameters
    mu    = (t_start + t_end)/2;
    sigma = (t_end - t_start)/6;

    omega  = pi/(t_end - t_start);
    F_mag = [20, 20, -15];

    measured_F = zeros(6,1);
    if t >= t_start && t <= t_end
        g = exp(-0.5 * ((t - mu)/sigma)^2); % Gaussian envelope
        measured_F(1:3) = F_mag .* g .* sin(omega*(t - t_start));
    end
    virt_params.measured_F = measured_F;
    ctrl.measured_F = measured_F;

    q_ddot_virt = virtual_dynamics(virt_params);
    ctrl.q_ddot_virt = q_ddot_virt;

    %% Robot Controller
    [tau_safe, ctrl_pointer, logs] = joint_acceleration(y, params, ctrl);
    
    r_learn = ctrl_pointer.r_learn;
    a_h = ctrl_pointer.a_h;
    w_u_norm = ctrl_pointer.w_u_norm;
    w_l_norm = ctrl_pointer.w_l_norm;
    x_aug = ctrl_pointer.x_aug;
    q_ddot_cmd = ctrl_pointer.q_ddot_cmd;
    ddot_q_cmd = ctrl_pointer.ddot_q_cmd;
    d_hat_obs = ctrl_pointer.d_hat_obs;
    logs.measured_F = measured_F;

    %% Calculate Adaptation Rates (Derivatives)
    % Fuzzy Parameters
    fire_avg = 0.5 * (w_u_norm + w_l_norm);
    zeta = reshape(fire_avg, [num_rules, 1, num_states]) .*...
           reshape(x_aug, [1, num_consequent, num_states]);
    theta_current_3d = reshape(theta_f_flat, [num_consequent, num_rules, num_states]);
    theta_current_tensor = permute(theta_current_3d, [2, 1, 3]);
    gamma_tensor = reshape(gamma_f, [1, 1, num_states]);

    % Projection Operator
    proj_denom = 2 * varepsilon * vartheta + varepsilon^2;
    tau_tensor = -gamma_tensor .* (zeta .* reshape(r_learn, [1, 1, num_states]));
    theta_norm_sq = sum(sum(theta_current_tensor.^2, 1), 2);
    f_theta = (theta_norm_sq - vartheta^2) / proj_denom;
    theta_dot_tau = sum(sum(theta_current_tensor .* tau_tensor, 1), 2);
    proj_cond = (f_theta > 0) & (theta_dot_tau > 0);
    correction_factor = proj_cond .* f_theta .* (theta_dot_tau ./ max(theta_norm_sq, realmin));
    correction_tensor = correction_factor .* theta_current_tensor;

    % Theta dot
    theta_dot_tensor = tau_tensor - correction_tensor;
    theta_dot_tensor = permute(theta_dot_tensor, [2, 1, 3]);
    theta_f_dot = theta_dot_tensor(:);

    % Disturbance Bound Estimator
    w_hat_dot = gamma_w * abs(r_learn) - sigma_w * gamma_w * w_hat;
    
    % DOB State
    dob_z_dot = -alpha_dob*(ddot_q_cmd + a_h);
    dob_CBF_dot = -alpha_CBF_dob*(ddot_q_cmd + a_h + d_hat_obs);

    %% Derivatives of controller states
    ctrl.q_ddot_cmd = q_ddot_cmd;
    ctrl.dydt_adaptive = [theta_f_dot; 
                          w_hat_dot;
                          dob_z_dot; 
                          dob_CBF_dot];
end