% =========================================================================
% This script performs the full symbolic derivation of the dynamics for a
% 7-DOF manipulator using the recursive Newton-Euler algorithm formulation,
% expressed through the Lagrangian method via energy calculations. It
% generates CasADi functions for the inertia matrix (M), Coriolis matrix
% (C), gravity vector (g), and their corresponding regressor matrices.
% =========================================================================

clc;
clear;
close all

import casadi.*

% number of joint of the n-link arm
n_joints = 7;

% Symbolic variables for the robot's state
q = SX.sym('q', [n_joints, 1]);       % Joint positions
q_dot = SX.sym('q_dot', [n_joints, 1]); % Joint velocities
q_ddot = SX.sym('q_ddot', [n_joints, 1]);% Joint accelerations

% Create a symbolic representation for the 10 standard inertial parameters for each of the 7 links. 
% These are:
% m: mass
% mc: First Moment of Inertia in frame i (mcx, mcy, mcz)
% I: unique elements of the inertia tensor about COM [Ixx, Iyy, Izz, Ixy, Ixz, Iyz]
params = cell(n_joints, 1);
for i = 1:n_joints
    m = SX.sym(['m', num2str(i)]);
    mc = SX.sym(['mc', num2str(i)], [3, 1]);
    I = SX.sym(['I', num2str(i)], [6, 1]);    
    params{i} = struct('m', m, 'mc', mc, 'I', I);
end

% Flatten all 70 symbolic parameters into a single vector P_vec (theta)
P_vec = SX.zeros(n_joints*10, 1);
for i = 1:n_joints
    P_vec(10*(i-1)+1:10*i) = [params{i}.m; params{i}.mc; params{i}.I];
end

%% Robot Kinematics (Denavit-Hartenberg Parameters)
% Modified DH parameters [a, alpha, d, theta_offset, COR_offset]
% Defined for the KINOVA robot from the datasheet

dh_table = [0,  pi,   -0.1564,  0,       0;    % Bto1
            0,  pi/2, -0.0054,  0, -0.1284;    % 1to2
            0, -pi/2, -0.2104,  0, -0.0064;    % 2to3
            0,  pi/2,  0.0064,  0, -0.2104;    % 3to4
            0, -pi/2, -0.2084,  0, -0.0064;    % 4to5
            0,  pi/2,       0,  0, -0.1059;    % 5to6
            0, -pi/2, -0.1059,  0,       0;    % 6to7
            0,  pi,    0.0615,  0,       0;    % 7toEE
           ];

%% Newton-Euler Algorithm (forward pass)
% Gravity Vector in base frame
gravity_vector = [0; 0; -9.81];

% Base Parameters
m1 = 1.697353;
com_1 = [-0.000044; -0.099580; -0.013278];

% Initialise Potential energy
V_total = SX(-m1*(gravity_vector')*com_1);

% Initial Homogenous Transformation Matrix
a = dh_table(1, 1);
alpha = dh_table(1, 2);
d = dh_table(1, 3);
theta = q(1) + dh_table(1, 4);
COR_offset = dh_table(1, 5);

% Homogeneous transformation matrix of base frame using the modified DH convention
H_start =  [           cos(theta),           -sin(theta),           0,                          a;
            sin(theta)*cos(alpha), cos(theta)*cos(alpha), -sin(alpha),              -d*sin(alpha);
            sin(theta)*sin(alpha), cos(theta)*sin(alpha),  cos(alpha),  d*cos(alpha) + COR_offset;
                                0,                     0,           0,                          1
           ];
H = H_start;

% Forward recursion from base to end-effector
o = cell(n_joints+1,1);
z = cell(n_joints+1,1);
R = cell(n_joints+1,1);

o{1} = H_start(1:3,4);
z{1} = H_start(1:3,3);
R{1} = H_start(1:3,1:3);

M = SX.zeros(n_joints, n_joints);
Jv_EE = SX.zeros(3, n_joints);

for i = 1:n_joints
    % Extract DH parameters for the current link
    a = dh_table(i+1, 1);
    alpha = dh_table(i+1, 2);
    d = dh_table(i+1, 3);
    theta_offset = dh_table(i+1, 4);
    COR_offset = dh_table(i+1, 5);

    % Homogeneous transformation matrix using the modified DH convention
    if i < n_joints
        theta = q(i+1) + theta_offset;
    else
        theta = theta_offset;
    end
    H_i = [           cos(theta),           -sin(theta),           0,                          a;
              sin(theta)*cos(alpha), cos(theta)*cos(alpha), -sin(alpha),              -d*sin(alpha);
              sin(theta)*sin(alpha), cos(theta)*sin(alpha),  cos(alpha),  d*cos(alpha) + COR_offset;
                                  0,                     0,           0,                          1
             ];
    H = H*H_i;               % frame i to frame 0
    o{i+1} = H(1:3,4);       % origin of frame i
    z{i+1} = H(1:3,3);       % z-axis of frame i
    R{i+1} = H(1:3,1:3);     % rotation of frame i

    % Build geometric Jacobian for link i's origin (all precedent joints j ≤ i)
    Jv = SX.zeros(3, n_joints);
    Jw = SX.zeros(3, n_joints);
    for j = 1:i
        zj = z{j};                 % z-axis of joint j (frame j-1 in MDH)
        oj = o{j};                 % origin of frame j-1
        S_zj = [     0, -zj(3),  zj(2);
                 zj(3),      0, -zj(1);
                -zj(2),  zj(1),      0];
        Jv(:,j) = S_zj * (o{i} - oj);   % linear part: zj × (o_i - o_j)
        Jw(:,j) = zj;                   % angular part: zj
        if i == n_joints
            Jv_EE(:,j) = S_zj * (o{i+1} - oj);
        end
    end
    J_i = [Jv; Jw];  % spatial twist Jacobian of link i origin in base frame

    % Get Robot Parameters
    mi = params{i}.m; % mass of link
    mci = params{i}.mc; % First moment of inertia
    Ii = params{i}.I; % moments of inertia about COM
    I_oi = [Ii(1), Ii(4), Ii(5);
            Ii(4), Ii(2), Ii(6);
            Ii(5), Ii(6), Ii(3)
           ];

    S_mc = [0, -mci(3), mci(2);
           mci(3), 0, -mci(1);
           -mci(2), mci(1), 0
          ];
    bar_I_oi = [mi*SX.eye(3), -S_mc;
                S_mc,          I_oi];
    Ri0 = R{i};
    bar_R_i = [Ri0,            SX.zeros(3,3);
               SX.zeros(3,3),  Ri0];
    
    % Iteration for Inertia Matrix
    M_i = (J_i')*bar_R_i*bar_I_oi*(bar_R_i')*J_i;
    M = M + M_i;
    
    % Potential Energy Contribution of the current link
    V_link = -(gravity_vector')*(mi*o{i} + R{i}*mci);
    V_total = V_total + V_link;
end
J_flat = [Jv_EE; Jw];

M = simplify(M);

disp('Deriving C, and g matrices from energy expressions...');
% Coriolis and Centrifugal Matrix (using Christoffel Symbols)
% Avoids Euler's homogenous function theorem
C = SX.zeros(n_joints, n_joints);
for i = 1:n_joints
    for j = 1:n_joints
        for k = 1:n_joints
            dM_ij_qk = jacobian(M(i,j), q(k));
            dM_ik_qj = jacobian(M(i,k), q(j));
            dM_jk_qi = jacobian(M(j,k), q(i));
            christoffel = 0.5 * (dM_ij_qk + dM_ik_qj - dM_jk_qi);
            C(i,j) = C(i,j) + christoffel * q_dot(k);
        end
    end
end
C = simplify(C);

% Gravity Torque
g = jacobian(V_total, q)';
g = simplify(g);

%% Calculate Regressor Matrices
disp('Calculating regressor matrices...');
% Define torque vectors
tau_m = M * q_ddot;
tau_c = C * q_dot;
tau_g = g;

% Regressor for Inertia Term
Y_m = jacobian(tau_m, P_vec);
Y_m = simplify(Y_m);

% Regressor for Coriolis Term
Y_c = jacobian(tau_c, P_vec);
Y_c = simplify(Y_c);

% Regressor for Gravity Term
Y_g = jacobian(tau_g, P_vec);
Y_g = simplify(Y_g);

% Full Regressor Matrix
Y = Y_m + Y_c + Y_g;
Y = simplify(Y);

%% Load Parameter of KINOVA
KINOVA_parameters; 

% Substitute the numerical values into the symbolic expressions
theta_0 = zeros(n_joints*10, 1);
for i = 1:n_joints
    theta_0(10*(i-1)+1:10*i) = [num_params{i}.m; num_params{i}.mc; num_params{i}.I];
end

M_num = substitute(M, P_vec, theta_0);
C_num = substitute(C, P_vec, theta_0);
g_num = substitute(g, P_vec, theta_0);

% dot{M}
M_dot = SX.zeros(n_joints, n_joints);
for i = 1:n_joints
    for j = 1:n_joints
        for k = 1:n_joints
            dM_ij_qk = jacobian(M_num(i,j), q(k));
            M_dot(i,j) = M_dot(i,j) + dM_ij_qk * q_dot(k);
        end
    end
end
M_dot = simplify(M_dot);

% Skew_test: S = dot{M} - 2C, S + S' = 0;
S = M_dot - 2*C_num;
Skew_test = S + S';
Skew_test = simplify(Skew_test);
Skew_test_func = Function('Skew_test_func', {q, q_dot}, {Skew_test});
Skew_test_val = full(Skew_test_func(ones(n_joints, 1), ones(n_joints, 1)));

%% Create Function Objects
M_func = Function('M_func', {q}, {M_num});
M_hat_func = Function('M_hat_func', {q, P_vec}, {M});
C_func = Function('C_func', {q, q_dot}, {C_num});
C_hat_func = Function('C_hat_func', {q, q_dot, P_vec}, {C});
g_func = Function('g_func', {q}, {g_num});
g_hat_func = Function('g_hat_func', {q, P_vec}, {g});

J_func = Function('J_func', {q}, {J_flat});

Ym_func = Function('Ym_func', {q, q_ddot}, {Y_m});
Yc_func = Function('Yc_func', {q, q_dot}, {Y_c});
Yg_func = Function('Yg_func', {q}, {Y_g});
Y_func  = Function('Y_func', {q, q_dot, q_ddot}, {Y});

%% Save Functions to File
M_func.save('inertia_matrix.casadi');
M_hat_func.save('est_inertia_matrix.casadi');
C_func.save('coriolis_matrix.casadi');
C_hat_func.save('est_coriolis_matrix.casadi');
g_func.save('gravity_vector.casadi');
g_hat_func.save('est_gravity_vector.casadi');

J_func.save('jacobian_matrix.casadi');

Ym_func.save('regressor_inertia.casadi');
Yc_func.save('regressor_coriolis.casadi');
Yg_func.save('regressor_gravity.casadi');
Y_func.save('regressor_full.casadi');

save('initial_parameters.mat', 'theta_0');

disp('All CasADi functions have been successfully saved.');
%}