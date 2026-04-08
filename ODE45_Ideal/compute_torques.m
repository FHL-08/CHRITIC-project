function [tau, measured_F]  = compute_torques(t, y, params)
% This function computes the control torque for a given state 'y' and time 't'.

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
    grad_manipulability = params.grad_manipulability;

    %% Unpack states
    q       = y(1:7);
    q_dot   = y(8:14);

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

    %% Human Input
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

    %% True Robot Dynamics (The "Plant")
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
    q_ddot = virtual_dynamics(virt_params);
    
    % Calculate Joint Torques
    M = full(inertia(q));
    C = full(coriolis(q, q_dot))*q_dot;
    g = full(gravity(q));
    J = full(jacobian(q));

    tau = M*q_ddot + C + g - (J')*measured_F;
end