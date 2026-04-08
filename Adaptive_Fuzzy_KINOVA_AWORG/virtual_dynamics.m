function ddot_q_d = virtual_dynamics(params)
    z_d = params.z_d;
    dot_z_d = params.dot_z_d;
    ddot_z_d = params.ddot_z_d;
    measured_F = params.measured_F;

    q_virt       = wrapToPi(params.q_virt);
    q_dot_virt   = params.q_dot_virt;

    jacobian = params.jacobian;
    dot_jacobian = params.dot_jacobian;
    kinematics = params.kinematics;

    M_d = params.M_d;
    K_d = params.K_d;
    B_d = params.B_d;

    % Jacobian
    J = full(jacobian(q_virt));

    % Adaptive DLS
    [U, S, V] = svd(J,'econ');
    alpha_svd = 50;
    sigma = diag(S);
    k_max = 0.025;
    S_Sigma = diag(2./(1 + exp(alpha_svd*sigma)));
    K_q = k_max*S_Sigma;

    % Robust Jacobian Inverse
    J_inv = V*(S/(S.^2 + K_q))*U';
    
    % Current end-effector position and orientation
    z_actual = full(kinematics(q_virt));
    % Current end-effector velocity
    dot_z_actual = J*q_dot_virt;

    quat_d = euler2quat(z_d(4:6));
    quat_actual = euler2quat(z_actual(4:6));
    q_e = quatError(quat_d, quat_actual);

    % Task-space tracking error
    position_error =  z_d(1:3) - z_actual(1:3);
    orientation_error = 2*sign(q_e(1))*q_e(2:4);
    velocity_error = dot_z_d(1:3) - dot_z_actual(1:3);
    omega_error =  dot_z_d(4:6) - dot_z_actual(4:6);

    % Joint space damping (dissipate energy in joint space)
    K_damp = 50*eye(7);
    a_damp = -q_dot_virt;

    Null_projector = eye(7) - J_inv*J;

    % Reference acceleration definitions
    J_dot = full(dot_jacobian(q_virt, q_dot_virt));
    a_px = ddot_z_d(1:3) + M_d(1:3, 1:3)\(B_d(1:3, 1:3)*velocity_error ...
                                          + K_d(1:3, 1:3)*position_error ...
                                          - measured_F(1:3));
    a_wx = ddot_z_d(4:6) + M_d(4:6, 4:6)\(B_d(4:6, 4:6)*omega_error ...
                                          + K_d(4:6, 4:6)*orientation_error ...
                                          - measured_F(4:6));
    a_x = [a_px; a_wx];
    ddot_q_d = J_inv*(a_x - J_dot*q_dot_virt) + Null_projector*(K_damp*a_damp);
end