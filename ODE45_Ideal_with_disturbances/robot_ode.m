function dydt = robot_ode(t, y, params)
    persistent time_tracking
    
    if isempty(time_tracking)
        time_tracking = t;
    end

    if (t - time_tracking) >= 0.1
        % disp(t);
        time_tracking = floor(t * 10)/10;
    end

    %% Unpack Parameters
    M_d = params.M_d;
    K_d = params.K_d;
    B_d = params.B_d;

    inertia = params.inertia;
    coriolis = params.coriolis;
    gravity = params.gravity;
    jacobian = params.jacobian;
    dot_jacobian = params.dot_jacobian;
    kinematics = params.kinematics;
    regressor = params.regressor;
    grad_manipulability = params.grad_manipulability;
    theta_hat = params.theta_hat;

    %% Unpack states
    q       = y(1:7);
    q_dot   = y(8:14);
    q_virt  = y(15:21);
    q_dot_virt = y(22:28);

    %% Desired Trajectory and its Derivatives
    desired_pose = [-0.10857937593446423;
                     0.6166151451748437; 
                     0.667087828094798;
                    -1.00006464761673;
                     0.0007970376813502642;
                     0.5692036732274044];
    desired_velocity = zeros(6, 1);
    desired_acceleration = zeros(6, 1);

    z_d = desired_pose;
    dot_z_d = desired_velocity;
    ddot_z_d = desired_acceleration;

    % Human Input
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

    %% Outer-loop controller
    virt_params.z_d = z_d;
    virt_params.dot_z_d = dot_z_d;
    virt_params.ddot_z_d = ddot_z_d;
    virt_params.measured_F = measured_F;

    virt_params.q_virt = q;
    virt_params.q_dot_virt = q_dot;

    virt_params.jacobian = jacobian;
    virt_params.dot_jacobian = dot_jacobian;
    virt_params.kinematics = kinematics;
    virt_params.grad_manipulability = grad_manipulability;

    virt_params.M_d = M_d;
    virt_params.B_d = B_d;
    virt_params.K_d = K_d;

    % Calculate joint acceleration
    a_q = virtual_dynamics(virt_params);

    % Ideal Model
    virt_params.q_virt = q_virt;
    virt_params.q_dot_virt = q_dot_virt;
    q_ddot_virt = virtual_dynamics(virt_params);

    % Control Law
    J = full(jacobian(q));
    tau = full(regressor(q, q_dot, a_q)*theta_hat) - (J')*measured_F;

    %% True Robot Dynamics (The "Plant")
    % Get true dynamic matrices
    M = full(inertia(q));
    C = full(coriolis(q, q_dot))*q_dot;
    g = full(gravity(q));
    
    phi_1 = [5.4615e-1; 0.87224; 6.4068e-1; 1.2794; 8.3904e-1; 3.0301e-1; 5.6489e-1];
    phi_2 = [5.1181; 9.0657; 1.0136e1; 5.5903; 8.3469; 1.7133e1; 1.0336e1];
    phi_3 = [3.9533e-2; 2.5882e-2; -4.607e-2; 3.6194e-2; 2.6226e-2; -2.1047e-2; 3.5526e-3];

    fric = phi_1./(1 + exp(-(phi_2.*(q_dot + phi_3)))) - phi_1./(1 + exp(-(phi_2.*phi_3)));

    % Calculate joint acceleration
    q_ddot = M\(tau - C - g + (J')*measured_F - fric);

    %% Pack Derivatives for ODE solver
    dydt = [q_dot; 
            q_ddot;
            q_dot_virt;
            q_ddot_virt];
end