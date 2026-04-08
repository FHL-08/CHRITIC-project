% The goal is to obtain a control law that guarantees that the robot's
% impedance, tracks the impedance of some virtual model. 
% The controller consists of three main parts:
%
% 1. An Interval Type-2 Fuzzy System: This is an indirect approach where
%    the fuzzy system is used to learn and approximate the complex,
%    unknown nonlinear dynamics f(x_f) of the plant.
%
% 2. An Estimation Error Compensator (a_h): A robust term is added to the
%    control law to handle the fuzzy approximation error and external
%    disturbances, ensuring stability. The bound of this error is
%    estimated online by an adaptive parameter, w_hat.
%
% 3. A Two-Mode Switching Mechanism: To improve computational efficiency,
%    the controller operates in two modes. A "learning mode" where all
%    fuzzy parameters are updated, and an "operating mode" where fuzzy
%    parameter adaptation is paused, and only the compensator is active.
%
% This script implements the Karnik-Mendel (KM) algorithm for
% type-reduction.

import casadi.*
clear; clc; close all;
disp('Setting up simulation parameters...');
load('initial_parameters.mat');
load('a_priori_parameters.mat');
load('generated_rand.mat');

%------------------------------------------------
% Joint Space Control Parameters
%------------------------------------------------
joint_k_p = 250;
joint_k_r = sqrt(joint_k_p);
joint_K_r = joint_k_r*eye(7);

joint_lambda = joint_k_r;
params.Lambda = joint_lambda*eye(7);

joint_K_p = joint_k_p*eye(7);
joint_K_v = params.Lambda + joint_K_r;
params.K_r = joint_K_r;

% Control design parameters
params.k_p = joint_k_p;
params.k_v = joint_lambda + joint_k_r;
params.K_p = joint_K_p;
params.K_v = joint_K_v;

% Compensator parameters
params.epsilon = 0.025;

% Update Law Parameters
params.sigma_w = 0.0125;
params.vartheta = 75.0;
params.varepsilon  = 2;

% TYPE-2 FUZZY SCALING
% Scales the height of the Lower Membership Function (0 < scale <= 1)
% Input Order: [sin(q), cos(q), q_dot, ddot_q_s]
params.lmf_scale = [0.7, 0.7, 0.6, 0.5];

% Fuzzy System Configuration
% 4 inputs for f_hat (sin(qi), cos(qi), dqi, ai)
% 3 MFs per input (Gaussian) -> 3^4 = 81 rules.
num_inputs = 4;
params.num_inputs_f = num_inputs;
num_mfs_per_input = 3;
num_rules = num_mfs_per_input^num_inputs;
params.num_rules = num_rules;

% Adaptation gains
gains_per_joint = [1.25;  % J1
                   1.25;  % J2
                   1.25;  % J3
                   1.25;  % J4
                   2.50;  % J5
                   2.50;  % J6
                   2.50]; % J7
params.gamma_f = gains_per_joint; % For fuzzy parameters
params.gamma_w = 0.80;            % For disturbance bound estimator w_hat

% For a first-order Sugeno model, each rule consequent is a linear
% function of the inputs: w = p0 + p1*x1 + p2*x2 + p3*x3 
% + p4*x4.
% So, there are (num_inputs + 1) parameters per rule.
params.num_consequent_params = num_inputs + 1;

% We define the parameters for the 3 MFs for each of the 4 inputs.
% MF Type: Gaussian, Param = sigma (width)

% Define the "Rule List". This is an [81 x 4] matrix
% We define the parameters for the 3 MFs for each of the 4 inputs.
%  mf_steep_sigma_u: Param 1 (Centre) for Upper Membership Function (UMF)
%  mf_steep_sigma_l: Param 1 (Centre) for Lower Membership Function (LMF)
%  mf_centre_u: Param 2 (Centre) for UMF
%  mf_centre_l: Param 2 (Centre) for LMF

[I1, I2, I3, I4] = ndgrid(1:num_mfs_per_input, 1:num_mfs_per_input, ...
                           1:num_mfs_per_input, 1:num_mfs_per_input);
params.rule_list = [I1(:), I2(:), I3(:), I4(:)];

% Define MF Parameters 
% Input 1 & 2: sin(q), cos(q)
c_z_q = -1;
a_zl_q = 0.25;  a_zu_q = 0.4;

c_g_q = 0;                     
s_gl_q = 0.3;  s_gu_q = 0.5; 

c_s_q = 1;
a_sl_q = 0.25; a_su_q = 0.4;

% Input 3: q_dot
c_z_dq = -3;
a_zl_dq = 3.0; a_zu_dq = 3.5;

c_g_dq = 0;
s_gl_dq = 3.0; s_gu_dq = 3.5;

c_s_dq = 3;
params.c_s_dq = c_s_dq;
a_sl_dq = 2.0; a_su_dq = 2.4;

% Input 4: ddot_q_s
c_z_ddq = -50;
a_zl_ddq = 20.5; a_zu_ddq = 21.75;

c_g_ddq = 0;
s_gl_ddq = 22.5; s_gu_ddq = 23.75;

c_s_ddq = 50;
params.c_s_ddq = c_s_ddq;
a_sl_ddq = 20.5; a_su_ddq = 21.75;


% --- Assemble Parameter Matrices ---
mf_steep_sigma_u = [a_zu_q,  s_gu_q,  a_su_q;    
                    a_zu_q,  s_gu_q,  a_su_q;    
                    a_zu_dq, s_gu_dq, a_su_dq;   
                    a_zu_ddq, s_gu_ddq, a_su_ddq]; 
                  
mf_steep_sigma_l = [a_zl_q,  s_gl_q,  a_sl_q;    
                    a_zl_q,  s_gl_q,  a_sl_q;    
                    a_zl_dq, s_gl_dq, a_sl_dq;   
                    a_zl_ddq, s_gl_ddq, a_sl_ddq]; 

mf_centre_u = [c_z_q,  c_g_q,  c_s_q;   
               c_z_q,  c_g_q,  c_s_q;   
               c_z_dq, c_g_dq, c_s_dq;  
               c_z_ddq, c_g_ddq, c_s_ddq]; 
                  
mf_centre_l = [c_z_q,  c_g_q,  c_s_q;   
               c_z_q,  c_g_q,  c_s_q;   
               c_z_dq, c_g_dq, c_s_dq;  
               c_z_ddq, c_g_ddq, c_s_ddq];

% -----------------------------------------------------------
% VECTORISATION PRE-COMPUTATION
% We pre-expand these to [81 x 4 x 1] tensors to allow 
% broadcasting against the 7 states in the ODE.
% -----------------------------------------------------------
sigma_u_all = zeros(num_rules, num_inputs);
sigma_l_all = zeros(num_rules, num_inputs);
centre_u_all = zeros(num_rules, num_inputs);
centre_l_all = zeros(num_rules, num_inputs);

for j = 1:num_inputs
    indices = params.rule_list(:, j); 
    sigma_u_all(:, j) = mf_steep_sigma_u(j, indices)';
    sigma_l_all(:, j) = mf_steep_sigma_l(j, indices)';
    centre_u_all(:, j) = mf_centre_u(j, indices)';
    centre_l_all(:, j) = mf_centre_l(j, indices)';
end

% Reshape to [81 x 4 x 1] for implicit expansion in ODE
params.sigma_u_all = reshape(sigma_u_all, [num_rules, num_inputs, 1]);
params.sigma_l_all = reshape(sigma_l_all, [num_rules, num_inputs, 1]);
params.centre_u_all = reshape(centre_u_all, [num_rules, num_inputs, 1]);
params.centre_l_all = reshape(centre_l_all, [num_rules, num_inputs, 1]);

%------------------------------------------------
% Impedance Characterisation
%------------------------------------------------
% Positional gains: over damped at natural frequency of 7 rad/s
pos_omega_n = 7;
K_p = (pos_omega_n^2) * eye(3);
B_p = 7 * pos_omega_n * eye(3);

% Rotational gains: critically damped at a natural frequency of 4 rad/s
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
params.regressor = Function.load('regressor_full.casadi');
params.est_inertia = Function.load('est_inertia_matrix.casadi');
params.est_coriolis = Function.load('est_coriolis_matrix.casadi');
params.est_gravity = Function.load('est_gravity_vector.casadi');
params.kinematics = Function.load('cartesian_state.casadi');
params.grad_manipulability = Function.load('grad_manipulability.casadi');

% --- 3. Run Simulation ---
disp('Starting simulation for KINOVA arm...');

% Simulation Time
t_span = [0 10];

% Real System
q0 = [0; -1.0; 1.0; -0.5; 0.5; -1.2; 0];
q_dot0 = zeros(7, 1);

% Virtual System (Desired Impedance Behaviour)
q_virt0 = q0;
q_dot_virt0 = q_dot0;

% Desired Robot Dynamics
q_cmd0 = q0;
q_dot_cmd0 = q_dot0;

num_states = length(q0);

% Initial fuzzy parameters (consequents of the 81 rules)
% We now have two sets of parameters (alpha for upper, beta for lower),
% and each is a matrix of size [num_rules x num_consequent_params].
theta_f_initial = zeros(num_states*num_rules*params.num_consequent_params, 1);

% Initial condition for the error bound estimator
w_hat_initial = zeros(num_states, 1);

% Define Model Mistmatch
rng(51234); % Random Number Generator Seed
uncertainty_level = 0.5; % 50% uncertainty
num_params = length(theta_0);
uniform_scales = 1 + uncertainty_level * (2 * uncertainty_vector - 1);
params.theta_hat = theta_0 .* uniform_scales;

params.num_states = num_states;
params.kappa = 0.2785;

%%% DOB Initialisation
dob_z_initial = zeros(7, 1);
alpha_dob = 70;
params.alpha_dob = alpha_dob;

dob_CBF_initial = zeros(7, 1);
alpha_CBF_dob = 80;
params.alpha_CBF_dob = alpha_CBF_dob;

%%% Joint Limits
params.power = 6; % power of ellipse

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

%------------------------------------------------
% DOB Parameters
%------------------------------------------------
params.bar_omega_1 = 75;
params.nu = 0.75*alpha_CBF_dob;
params.gamma_CBF_v = 10;
params.gamma_CBF_p = 10;
params.beta = 35;

omega_coeff = (params.bar_omega_1)^2/(2*params.nu*params.beta);

marg_coeff_v = (0.5*params.beta)/((2*alpha_CBF_dob - params.nu) - params.gamma_CBF_v);
marg_coeff_p = (0.5*params.beta)/((2*alpha_CBF_dob - params.nu) - params.gamma_CBF_p);

ddot_q_marg = zeros(7, 1);
ddot_q_marg(vel_idx) = omega_coeff + marg_coeff_v;
ddot_q_marg(pos_idx) = omega_coeff * dq_max(pos_idx) + marg_coeff_p ./ (dq_max(pos_idx));
params.ddot_q_marg = ddot_q_marg;

%%% Torque Limits
params.tau_lim_nominal = [32*ones(4, 1); 13*ones(3, 1)];
params.tau_lim_peak    = [74*ones(4, 1); 34*ones(3, 1)];

%------------------------------------------------
% Define Solver
%------------------------------------------------
%%% Define IPOPT options
opts = struct;
opts.record_time = true;
opts.error_on_fail = true;

%%% Define QP problem
z_QP = MX.sym('z', 2*num_states);
ddot_q_nom = MX.sym('ddot_q_nom', num_states);
A_QP_up_vec = MX.sym('A', 8*(num_states^2));
b_QP_up = MX.sym('b', 4*num_states);

slack_grad = 1000;
f_QP = [-ddot_q_nom; slack_grad*MX.ones(num_states, 1)];
M_hat = full(params.est_inertia(zeros(7,1), params.theta_hat));
slack_weight = 1e-6;
H_QP = blkdiag(eye(num_states), slack_weight*eye(num_states));

QP_obj = 0.5*(z_QP')*(H_QP*z_QP) + (f_QP')*z_QP;

% 'g' vector is formulated so that all constraints are 'g <= 0'
A_QP_up = reshape(A_QP_up_vec, 4*num_states, 2*num_states);
A_QP_low = [zeros(num_states), -eye(num_states)];

QP_constraints = [A_QP_up*z_QP - b_QP_up;
                  A_QP_low*z_QP];

% Assemble all symbolic parameters into a single vector
all_params_sys = [ddot_q_nom; A_QP_up_vec; b_QP_up];

QP = struct('x', z_QP, 'p', all_params_sys, 'f', QP_obj, 'g', QP_constraints);
evalc('qpsolve = qpsol(''solver'', ''qpoases'', QP, opts);');

params.qpsolve = qpsolve;
params.lbg = -inf(5*num_states, 1);
params.ubg = zeros(5*num_states, 1);
params.z_old = zeros(2*num_states, 1);
params.lam_x_warm = zeros(2*num_states, 1);

%% Initialise ODE States
y0 = [q0; 
      q_dot0;
      q_virt0;
      q_dot_virt0;
      q_cmd0;
      q_dot_cmd0;
      theta_f_initial(:); 
      w_hat_initial;
      dob_z_initial;
      dob_CBF_initial];

%% RK4 Fixed-Step Solver
disp('Starting Fixed-Step RK4 Simulation...');

% Simulation Settings
dt = 0.001;
steps = t_span(1):dt:t_span(2); 
n_steps = length(steps);

% Pre-allocate Memory
y = zeros(length(y0), n_steps);
tau_hist = zeros(7, n_steps);
force_hist = zeros(6, n_steps);
a_f = zeros(7, n_steps);
a_h = zeros(7, n_steps);
d_hat = zeros(7, n_steps);
d_hat_o = zeros(7, n_steps);

t = steps;

% Initialise
y(:, 1) = y0;

% --- PLOTTING SETUP START ---
fig = figure(1); clf;

% --- PANELS ---
mainPanel = uipanel('Parent', fig, 'Units', 'normalized', 'Position', [0 0 1 1]);
axPanel  = uipanel('Parent', mainPanel, 'Units', 'normalized', 'Position', [0 0.08 1 0.92]);
btnPanel = uipanel('Parent', mainPanel, 'Units', 'normalized', 'Position', [0 0   1 0.08]);

% --- AXES ---
ax = axes('Parent', axPanel);
hold(ax, 'on'); grid(ax, 'on');
title(ax, 'Real-Time Joint Velocities (q1 - q7)');
xlabel(ax, 'Time [s]');
ylabel(ax, 'Velocity [rad/s]');

% --- LINES ---
lines = gobjects(7, 1);
colors = {'r','b','g','k','c','m',[0.9290 0.6940 0.1250]};
labels = cell(7,1);

for k = 1:7
    lines(k) = plot(ax, nan, nan, 'Color', colors{k}, 'LineWidth', 1.5);
    labels{k} = ['Joint ' num2str(k)];
end

legend(ax, labels, 'Location', 'eastoutside');

% --- STOP BUTTON ---
stop_btn = uicontrol('Parent', btnPanel, ...
    'Style', 'pushbutton', ...
    'String', 'STOP', ...
    'Units', 'normalized', ...
    'Position', [0.02 0.1 0.2 0.8], ...
    'BackgroundColor', [1 0.6 0.6], ...
    'FontWeight', 'bold', ...
    'Callback', @(src,evt) set(fig, 'UserData', 1));

set(fig, 'UserData', 0);

% Settings for update frequency
plot_frequency_hz = 500;
steps_per_frame = floor((1/dt) / plot_frequency_hz);
stop_index = n_steps;
% --- PLOTTING SETUP END ---

for i = 1:n_steps-1
    % -- Check Stop Button --
    if get(fig, 'UserData') == 1
        disp('Simulation stopped by user.');
        stop_index = i; % Record where we stopped
        break;          % Exit the loop immediately
    end

    % SENSOR UPDATE
    t_curr = t(i);
    y_curr = y(:, i);

    % CONTROLLER
    [tau, ctrl_signals, logs] = robot_controller(t_curr, y_curr, params);
    ctrl_signals.tau = tau;
    
    % Models and Adaptive Updates
    k1 = robot_plant(t_curr,          y_curr,               params, ctrl_signals);
    k2 = robot_plant(t_curr + 0.5*dt, y_curr + 0.5*dt*k1,   params, ctrl_signals);
    k3 = robot_plant(t_curr + 0.5*dt, y_curr + 0.5*dt*k2,   params, ctrl_signals);
    k4 = robot_plant(t_curr + dt,     y_curr + dt*k3,       params, ctrl_signals);
    
    y(:, i+1) = y_curr + (dt/6) * (k1 + 2*k2 + 2*k3 + k4);
    tau_hist(:, i) = tau;

    % DATA LOGGING
    force_hist(:, i) = logs.measured_F;
    d_hat(:, i) = logs.d_hat;
    d_hat_o(:, i) = logs.d_hat_o;
    a_f(:, i) = logs.f_hat;
    a_h(:, i) = logs.a_h;
    params.z_old = logs.z_prev;
    params.lam_x_warm = logs.lam_x_warm;
    
    % -- REAL-TIME UPDATE LOGIC --
    window = 5 * 100;  % last 5 seconds
    if mod(i, steps_per_frame) == 0
        idx = max(1, i-window):i;
        for k = 1:7
            set(lines(k), 'XData', t(idx), 'YData', y(k+7, idx));
        end
        drawnow limitrate;
    end
end
y = y(:, 1:stop_index-1)';
t = t(1:stop_index-1)';

d_hat = d_hat(:, 1:stop_index-1);
d_hat_o = d_hat_o(:, 1:stop_index-1);
tau_hist = tau_hist(:, 1:stop_index-1);
force_hist = force_hist(:, 1:stop_index-1);
a_f = a_f(:, 1:stop_index-1);
a_h = a_h(:, 1:stop_index-1);

disp('Simulation finished. Plotting results...');

%% Post-Processing and Plotting
% Unpack results
q = y(:, 1:7)';
q_dot = y(:, 8:14)';
q_virt = y(:, 15:21)';
q_dot_virt = y(:, 22:28)';
q_cmd = y(:, 29:35)';
q_dot_cmd = y(:, 36:42)';
w_hat = y(:, end-20:end-14)';
dob_z = y(:, end-13:end-7)';
dob_CBF = y(:, end-6:end)';

% Calculate NBFs
h_NBF = NBF(q, q_dot, params);
min_h_NBF = min(h_NBF);

% Calculate trajectory and errors
n_points = length(t);
z_d = zeros(6, n_points);
z_actual = zeros(6, n_points);
z_impedance = zeros(6, n_points);
error_state = zeros(6, n_points);
impedance_track_error = zeros(1, n_points);
orientation_impedance_track_error = zeros(1, n_points);
w_q_traj = zeros(1, n_points);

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

    impedance_track_error(i) = vecnorm(position_error - position_error_virt, ...
                                                    2, 1);
    orientation_impedance_track_error(i) = vecnorm(orientation_error - orientation_error_virt, ...
                                                    2, 1);

    w_q_traj(i) = sqrt(det(J*(J')));
end
RMSE = sqrt(mean(impedance_track_error.^2));
WTE = max(impedance_track_error(2000:end));
disp(['Root Mean Square Error: ', num2str(RMSE)]);
disp(['Worst Case Error during interaction: ', num2str(WTE)]);

save('Simulation_Data.mat', 'w_q_traj', 'tau_hist', ...
      'error_state', 'force_hist', 'z_actual', 'z_impedance', 'dot_z_actual', 't');

save('conference_results_proposed.mat', 'impedance_track_error', 'min_h_NBF', ...
      'orientation_impedance_track_error', 'tau_hist', 't');

% Define block sizes
theta_f_block_size = num_states * num_rules * params.num_consequent_params;

% Reshape the flat parameter vectors back into their matrix forms
start_idx = 8*num_states + 1;
end_idx = start_idx + theta_f_block_size - 1;
theta_f_flat = y(end, start_idx:end_idx)';

save('a_priori_parameters.mat', 'theta_f_flat');

%% Generate Plots
colours = ['r', 'b', 'g', 'k', 'c', 'm'];
figure(2);
hold on;
for i = 1:6 % System Errors
    plot(t, error_state(i, :), colours(i), 'LineWidth', 1.5);
end
hold off;
title('Error States of end-effector', 'fontsize', 15, 'Interpreter', 'latex');
xlabel('Time [s]', 'fontSize', 12);
ylabel('error values [m or rad]', 'fontSize', 12, 'Interpreter', 'latex');
legend('show', 'Location', 'Best');
legend('x-error', 'y-error', 'z-error', 'roll-error', 'pitch-error', 'yaw-error');
box on
grid on
grid minor
set(gca, 'fontsize', 12);
set(gca, 'TickDir', 'out');

figure(3);
plot(t, impedance_track_error(:), 'r', 'LineWidth', 1.5);
title('Norm of Impedance Tracking Error', 'fontsize', 15, 'Interpreter', 'latex');
xlabel('Time [s]', 'fontSize', 12, 'Interpreter', 'latex');
ylabel('$\|\mathbf{E}_{z} - \mathbf{E}_{z, \mathrm{imp}}\|$ ', 'fontSize', 12, 'Interpreter', 'latex');
box on
grid on
grid minor
set(gca, 'fontsize', 12);
set(gca, 'TickDir', 'out');

for i = 1:7 % Joint Comparison
    figure(i+3);
    hold on;
    plot(t, q(i, :), 'b', 'LineWidth', 1.5);
    plot(t, q_cmd(i, :), 'r', 'LineWidth', 1.5);
    plot(t, q_virt(i, :), 'g', 'LineWidth', 1.5);
    hold off;
    title(['Joint ', num2str(i), ' vs Joint Model'], 'fontsize', 15, 'Interpreter', 'latex');
    xlabel('Time [s]', 'fontSize', 12, 'Interpreter', 'latex');
    ylabel(['Joine Angle ', num2str(i), ' [rad]'], 'fontSize', 12, 'Interpreter', 'latex');
    legend('show', 'Location', 'Best');
    legend('robot', 'model', 'impedance');
    box on
    grid on
    grid minor
    set(gca, 'fontsize', 12);
    set(gca, 'TickDir', 'out');
end

colours = ['r', 'b', 'g', 'k', 'c', 'm', 'y'];
figure(11);
hold on;
for i = 1:7
    plot(t, d_hat_o(i, :), colours(i), 'LineWidth', 1.5);
end
hold off;
title('Disturbance Observer $\hat{d}$', 'fontsize', 15, 'Interpreter', 'latex');
xlabel('Time [s]', 'fontSize', 12, 'Interpreter', 'latex');
ylabel('Disturbance $rad/s^{-2}$', 'fontsize', 15, 'Interpreter', 'latex');
legend('show', 'Location', 'Best');
legend('joint 1', 'joint 2', 'joint 3', 'joint 4', 'joint 5', 'joint 6', 'joint 7');
box on
grid on
grid minor
set(gca, 'fontsize', 12);
set(gca, 'TickDir', 'out');

figure (12);
plot(t, w_q_traj, 'b', 'LineWidth', 1.5);
title('Manipulability', 'fontsize', 15, 'Interpreter', 'latex');
xlabel('Time [s]', 'fontSize', 12, 'Interpreter', 'latex');
ylabel('Manipulability', 'fontsize', 15, 'Interpreter', 'latex');
box on
grid on
grid minor
set(gca, 'fontsize', 12);
set(gca, 'TickDir', 'out');

colours = ['r', 'b', 'g', 'k', 'c', 'm', 'y'];
figure(13);
hold on;
for i = 1:7
    plot(t, tau_hist(i, :), colours(i), 'LineWidth', 1.5);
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

colours = ['r', 'b', 'g', 'k', 'c', 'm', 'y'];
figure(14);
hold on;
for i = 1:7
    plot(t, a_h(i, :), colours(i), 'LineWidth', 1.5);
end
hold off;
title('Sliding Mode Compensator', 'fontsize', 15, 'Interpreter', 'latex');
xlabel('Time [s]', 'fontSize', 12, 'Interpreter', 'latex');
ylabel('$\ddot{q}_s$ [$rad/s^2$]', 'fontSize', 12, 'Interpreter', 'latex');
legend('show', 'Location', 'Best');
legend('joint 1', 'joint 2', 'joint 3', 'joint 4', 'joint 5', 'joint 6', 'joint 7');
box on
grid on
grid minor
set(gca, 'fontsize', 12);
set(gca, 'TickDir', 'out');

for i = 1:7 % Joint Comparison
    figure(i+14);
    hold on;
    plot(t, q_dot(i, :), 'b', 'LineWidth', 1.5);
    plot(t, q_dot_cmd(i, :), 'r', 'LineWidth', 1.5);
    plot(t, q_dot_virt(i, :), 'g', 'LineWidth', 1.5);
    hold off;
    title(['Joint ', num2str(i), ' vs Joint Model'], 'fontsize', 15, 'Interpreter', 'latex');
    xlabel('Time [s]', 'fontSize', 12, 'Interpreter', 'latex');
    ylabel(['Joine Velocity ', num2str(i), ' [$rad/s$]'], 'fontSize', 12, 'Interpreter', 'latex');
    legend('show', 'Location', 'Best');
    legend('robot', 'model', 'impedance');
    box on
    grid on
    grid minor
    set(gca, 'fontsize', 12);
    set(gca, 'TickDir', 'out');
end 

figure(22);
plot(t, min_h_NBF(:), 'r', 'LineWidth', 1.5);
title('Non-smooth Barrier Function', 'fontsize', 15, 'Interpreter', 'latex');
xlabel('Time [s]', 'fontSize', 12, 'Interpreter', 'latex');
ylabel('$\min{h_{\mathrm{NBF}}}$ ', 'fontSize', 12, 'Interpreter', 'latex');
box on
grid on
grid minor
set(gca, 'fontsize', 12);
set(gca, 'TickDir', 'out');

% clc;
