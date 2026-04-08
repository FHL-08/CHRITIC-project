function a_q_model = model_acceleration(y, params, ctrl)
    % Unpack State & Measurements
    q_model = y(29:35);
    q_dot_model = y(36:42);
    
    q_virt = y(15:21);
    q_dot_virt = y(22:28);

    % Compute Nominal Control
    u_nom = ctrl.q_ddot_virt + params.K_v*(q_dot_virt - q_dot_model)...
                + params.K_p*(q_virt - q_model);

    % Initialize Output
    a_q_model = ctrl.q_ddot_virt; % u_nom
end
