function q_ddot = plant_acceleration(y, params, ctrl)
    % Robot Measurements
    q = y(1:7);
    q_dot = y(8:14);

    % Acceleration Command
    J = full(params.jacobian(q));
    M = full(params.inertia(q));
    C = full(params.coriolis(q, q_dot))*q_dot;
    g = full(params.gravity(q));

    tau_h = (J')*(ctrl.measured_F); % Wrench Torque
    tau_safe = ctrl.tau; % Control Torque

    %% Friction
    f_c = [0.04; 0.06; 0.05; 0.08; 0.005; 0.002; 0.0003];   % Coulomb friction [Nm]
    f_v = [0.08; 0.12; 0.09; 0.1; 0.007; 0.004; 0.0006];   % Viscous friction [Nm·s/rad]
    f_s = [0.06; 0.09; 0.07; 0.12; 0.008; 0.003; 0.0005];   % Static (Stribeck) friction [Nm]
    v_s = [0.001; 0.001; 0.001; 0.001; 0.001; 0.001; 0.0001]; % Stribeck velocity [rad/s]
    
    % Smooth approximation (avoids discontinuity at q_dot = 0)
    fric = (f_c + (f_s - f_c) .* exp(-(q_dot./v_s).^2)) .* tanh(25*q_dot) + f_v .* q_dot;
    
    %% Outputs
    q_ddot =  M\(tau_safe + tau_h - C - g - fric);
end