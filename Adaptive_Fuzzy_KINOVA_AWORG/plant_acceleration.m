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
    phi_1 = [5.4615e-1; 0.87224; 6.4068e-1; 1.2794; 8.3904e-1; 3.0301e-1; 5.6489e-1];
    phi_2 = [5.1181; 9.0657; 1.0136e1; 5.5903; 8.3469; 1.7133e1; 1.0336e1];
    phi_3 = [3.9533e-2; 2.5882e-2; -4.607e-2; 3.6194e-2; 2.6226e-2; -2.1047e-2; 3.5526e-3];

    fric = phi_1./(1 + exp(-(phi_2.*(q_dot + phi_3)))) - phi_1./(1 + exp(-(phi_2.*phi_3)));
    
    %% Outputs
    q_ddot =  M\(tau_safe + tau_h - C - g - fric);
end