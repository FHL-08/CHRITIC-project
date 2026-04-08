function [dydt] = robot_plant(~, y, params, ctrl)
    % Robot Dynamics
    q_dot = y(8:14);
    q_ddot = plant_acceleration(y, params, ctrl);

    % Virtual Dynamics
    q_dot_virt = y(22:28);
    q_ddot_virt = ctrl.q_ddot_virt;

    % Model Dynamics
    q_dot_model = y(36:42);
    q_ddot_model = model_acceleration(y, params, ctrl);
    
    % Assemble dydt
    dydt = [q_dot;
            q_ddot;
            q_dot_virt;
            q_ddot_virt;
            q_dot_model;
            q_ddot_model;
            ctrl.dydt_adaptive];
end