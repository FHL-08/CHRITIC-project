% Ideal Inverse Dynamics with exogenous disturbance and model mismatch

import casadi.*
clear; clc; close all;
disp('Setting up simulation parameters...');
load('initial_parameters.mat');

% Define Model Mistmatch
rng(42); % Random Number Generator Seed
uncertainty_level = 0.50; % 50% uncertainty
num_params = length(theta_0);
uniform_scales = 1 + uncertainty_level * (2 * rand(num_params, 1) - 1);
params.theta_hat = theta_0 .* uniform_scales;

%------------------------------------------------
% Impedance Characterisation
%------------------------------------------------
% Positional gains: critically damped at natural frequency of 7 rad/s
pos_omega_n = 7;
K_p = (pos_omega_n^2) * eye(3);
B_p = 7 * pos_omega_n * eye(3);

% Rotational gains: critically damped at a lower natural frequency of 1.5 rad/s
rot_omega_n = 4;
K_o = (rot_omega_n^2) * eye(3);
B_o = 3 * rot_omega_n * eye(3);

M_d = 1*eye(6);
K_d = blkdiag(K_p, K_o); 
B_d = blkdiag(B_p, B_o);

% Pack parameters into a structure for the ODE function
params.M_d = M_d;
params.K_d = K_d;
params.B_d = B_d;

% KINOVA arm dynamics
params.inertia = Function.load('inertia_matrix.casadi');
params.coriolis = Function.load('coriolis_matrix.casadi');
params.gravity = Function.load('gravity_vector.casadi');
params.jacobian = Function.load('jacobian_matrix.casadi');
params.dot_jacobian = Function.load('dot_jacobian_matrix.casadi');
params.kinematics = Function.load('cartesian_state.casadi');
params.regressor = Function.load('regressor_full.casadi');
params.grad_manipulability = Function.load('grad_manipulability.casadi');

% --- 3. Run Simulation ---
disp('Starting simulation for KINOVA arm...');

% Simulation Time
t_span = [0 10];

% Real System
q0 = [0; -1.0; 1.0; -0.5; 0.5; -1.2; 0];
q_dot0 = zeros(7, 1);

% Virtual System
q_virt0 = q0;
q_dot_virt0 = q_dot0;

%%% Joint Limits
params.power = 20;

% Angle limits
pos_idx = [2,4,6];
params.pos_idx = pos_idx;

% q_max = deg2rad([126; 147; 117]); % (Real Constraints)
q_max = deg2rad([126; 80; 117]); % (Experimental Constraints)
params.q_max = q_max;

% Velocity limits
joints_idx = 1:7;
vel_idx = joints_idx(~ismember(joints_idx, pos_idx));
params.vel_idx = vel_idx;

large_max_rad_s = 17*(2*pi/60);
small_max_rad_s = 25*(2*pi/60);
dq_max = [large_max_rad_s*ones(4,1);
          small_max_rad_s*ones(3,1)];
params.dq_max = dq_max;

%% ODE Solver
% State vector
y0 = [q0; 
      q_dot0;
      q_virt0;
      q_dot_virt0;];

% Use ode45 for simulation
options = odeset('RelTol', 1e-4, 'AbsTol', 1e-5, 'OutputFcn', @odeplot, 'OutputSel', 8:14);
[t_NIC, y] = ode45(@(t_NIC,y) robot_ode(t_NIC, y, params), t_span, y0, options);
clear robot_ode;

disp('Simulation finished. Plotting results...');

%% Post-Processing and Plotting
% Unpack results
q = y(:, 1:7)';
q_dot = y(:, 8:14)';
q_virt = y(:, 15:21)';
q_dot_virt = y(:, 22:28)';

% Calculate trajectory and errors
n_points = length(t_NIC);
z_d = zeros(6, n_points);
z_actual = zeros(6, n_points);
z_impedance = zeros(6, n_points);
error_state = zeros(6, n_points);
impedance_track_error_NIC = zeros(1, n_points);
orientation_impedance_track_error_NIC = zeros(1, n_points);
w_q_traj = zeros(1, n_points);
force_hist = zeros(6, n_points);
tau_hist_NIC = zeros(7, n_points);

% Calculate NBFs
h_NBF = NBF(q, q_dot, params);
min_h_NBF_NIC = min(h_NBF);

desired_pose = [-0.10857937593446423;
                 0.6166151451748437; 
                 0.667087828094798;
                -1.00006464761673;
                 0.0007970376813502642;
                 0.5692036732274044];

for i = 1:n_points
    % Desired trajectory
    z_d(:, i) = desired_pose; 
    % Current end-effector position
    z_actual(:, i) = full(params.kinematics(q(:, i)));
    z_impedance(:, i) = full(params.kinematics(q_virt(:, i)));
    % Jacobian
    J = full(params.jacobian(q(:, i)));
    % Current end-effector velocity
    dot_z_actual = J*q_dot(:, i);

    % Task-space tracking error
    position_error = z_d(1:3, i) - z_actual(1:3, i);
    position_error_virt = z_d(1:3, i) - z_impedance(1:3, i);

    quat_d = euler2quat(z_d(4:6, i));
    quat_actual = euler2quat(z_actual(4:6, i));
    quat_virt = euler2quat(z_impedance(4:6, i));
    q_e = quatError(quat_d, quat_actual);
    q_e_virt = quatError(quat_d, quat_virt);

    orientation_error = 2*sign(q_e(1))*q_e(2:4);
    orientation_error_virt = 2*sign(q_e_virt(1))*q_e_virt(2:4);

    error_state(:, i) = [position_error;
                         orientation_error];

    impedance_track_error_NIC(i) = vecnorm(position_error - position_error_virt, ...
                                                    2, 1);
    orientation_impedance_track_error_NIC(i) = vecnorm(orientation_error - orientation_error_virt, ...
                                                    2, 1);

    w_q_traj(i) = sqrt(det(J*(J')));
    [tau_hist_NIC(:, i), force_hist(:, i)] = compute_torques(t_NIC(i), y(i, :)', params);
end

save('Simulation_Data.mat', 'w_q_traj', 'tau_hist_NIC', ...
      'error_state', 'force_hist', 'z_actual', 'z_impedance', 'dot_z_actual', 't_NIC');

save('conference_results_NIC.mat', 'impedance_track_error_NIC', 'min_h_NBF_NIC', ...
     'orientation_impedance_track_error_NIC', 'tau_hist_NIC', 't_NIC');

%% Generate Plots
colours = ['r', 'b', 'g', 'k', 'c', 'm'];
figure(2);
hold on;
for i = 1:6 % System Errors
    plot(t_NIC, error_state(i, :), colours(i), 'LineWidth', 1.5);
end
hold off;
title('Error States of end-effector', 'fontsize', 15);
xlabel('Time [s]', 'fontSize', 12);
ylabel('error values [m or rad]', 'fontSize', 12);
legend('show', 'Location', 'Best');
legend('x-error', 'y-error', 'z-error', 'roll-error', 'pitch-error', 'yaw-error');
box on
grid on
grid minor
set(gca, 'fontsize', 12);
set(gca, 'TickDir', 'out');

figure(3);
plot(t_NIC, w_q_traj, 'b', 'LineWidth', 1.5);
title('Manipulability', 'fontsize', 15);
xlabel('Time [s]', 'fontSize', 12);
ylabel('Manipulability', 'fontsize', 15);
box on
grid on
grid minor
set(gca, 'fontsize', 12);
set(gca, 'TickDir', 'out');

colours = ['r', 'b', 'g', 'k', 'c', 'm', 'y'];
figure(4);
hold on;
for i = 1:7 % System Errors
    plot(t_NIC, tau_hist_NIC(i, :), colours(i), 'LineWidth', 1.5);
end
hold off;
title('Joint Torques', 'fontsize', 15, 'Interpreter', 'latex');
xlabel('Time [s]', 'fontSize', 12, 'Interpreter', 'latex');
ylabel('Toruqes [Nm]', 'fontSize', 12, 'Interpreter', 'latex');
legend('show', 'Location', 'Best');
legend('joint 1', 'joint 2', 'joint 3', 'joint 4', 'joint 5', 'joint 6', 'joint 7');
box on
grid on
grid minor
set(gca, 'fontsize', 12);
set(gca, 'TickDir', 'out');

figure(5);
plot(t_NIC, impedance_track_error_NIC(:), 'r', 'LineWidth', 1.5);
title('Norm of Impedance Tracking Error', 'fontsize', 15, 'Interpreter', 'latex');
xlabel('Time [s]', 'fontSize', 12, 'Interpreter', 'latex');
ylabel('$\|\mathbf{E}_{z} - \mathbf{E}_{z, \mathrm{imp}}\|$ ', 'fontSize', 12, 'Interpreter', 'latex');
box on
grid on
grid minor
set(gca, 'fontsize', 12);
set(gca, 'TickDir', 'out');

figure(6);
plot(t_NIC, min_h_NBF_NIC(:), 'r', 'LineWidth', 1.5);
title('Non-smooth Barrier Function', 'fontsize', 15, 'Interpreter', 'latex');
xlabel('Time [s]', 'fontSize', 12, 'Interpreter', 'latex');
ylabel('$\min{h_{\mathrm{NBF}}}$ ', 'fontSize', 12, 'Interpreter', 'latex');
box on
grid on
grid minor
set(gca, 'fontsize', 12);
set(gca, 'TickDir', 'out');

clc;