function [dydt] = robot_plant(~, y, params, ctrl)
    % Robot Dynamics
    q_dot = y(8:14);
    q_ddot = plant_acceleration(y, params, ctrl);

    % Impedance Dynamics
    q_dot_virt = y(22:28);
    q_ddot_virt = ctrl.q_ddot_virt;

    % Command-Driven Reference Model
    q_dot_cmd = y(36:42);
    q_ddot_cmd = ctrl.q_ddot_cmd;
    
    % Assemble dydt
    dydt = [q_dot;
            q_ddot;
            q_dot_virt;
            q_ddot_virt;
            q_dot_cmd;
            q_ddot_cmd;
            ctrl.dydt_adaptive];
end