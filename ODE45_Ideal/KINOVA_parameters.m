disp('Loading numerical inertial parameters...');

num_params = cell(7, 1);

% =========================================================================
%                             Link 1 Parameters
% =========================================================================
num_params{1}.m = 1.377353;
% Centre of mass coordinates [x, y, z]
com_1 = [-0.000023, -0.010364, -0.073360];
% First moments of inertia [mx, my, mz]
num_params{1}.mc = num_params{1}.m * com_1';
% Inertia tensor components [Ixx, Iyy, Izz, Ixy, Ixz, Iyz] from COM
I_c1 = [0.004570, 0.000001, 0.000002;
        0.000001, 0.004831, 0.000448;
        0.000002, 0.000448, 0.001409];
% Inertia tensor about origin
I_o1 = I_c1 + (num_params{1}.m)*((com_1*(com_1'))*eye(3) - ((com_1')*com_1));
num_params{1}.I = [I_o1(1,1), I_o1(2,2), I_o1(3,3), I_o1(1,2), I_o1(1,3), I_o1(2,3)]';

% =========================================================================
%                             Link 2 Parameters
% =========================================================================
num_params{2}.m = 1.163667;
% Centre of mass coordinates [x, y, z]
com_2 = [-0.000044, -0.099580, -0.013278];
% First moments of inertia [mx, my, mz]
num_params{2}.mc = num_params{2}.m * com_2';
% Inertia tensor components [Ixx, Iyy, Izz, Ixy, Ixz, Iyz] from COM
I_c2 = [0.011088, 0.000005, 0;
        0.000005, 0.001072, -0.000691;
        0, -0.000691, 0.011255];
% Inertia tensor about origin
I_o2 = I_c2 + (num_params{2}.m)*((com_2*(com_2'))*eye(3) - ((com_2')*com_2));
num_params{2}.I = [I_o2(1,1), I_o2(2,2), I_o2(3,3), I_o2(1,2), I_o2(1,3), I_o2(2,3)]';

% =========================================================================
%                             Link 3 Parameters
% =========================================================================
num_params{3}.m = 1.163667;
% Centre of mass coordinates [x, y, z]
com_3 = [-0.000044, -0.006641, -0.117892];
% First moments of inertia [mx, my, mz]
num_params{3}.mc = num_params{3}.m * com_3';
% Inertia tensor components [Ixx, Iyy, Izz, Ixy, Ixz, Iyz] from COM
I_c3 = [0.010932, 0, -0.000007;
        0, 0.011127, 0.000606;
       -0.000007, 0.000606, 0.001043];
% Inertia tensor about origin
I_o3 = I_c3 + (num_params{3}.m)*((com_3*(com_3'))*eye(3) - ((com_3')*com_3));
num_params{3}.I = [I_o3(1,1), I_o3(2,2), I_o3(3,3), I_o3(1,2), I_o3(1,3), I_o3(2,3)]';

% =========================================================================
%                             Link 4 Parameters
% =========================================================================
num_params{4}.m = 0.930287;
% Centre of mass coordinates [x, y, z]
com_4 = [-0.000018, -0.075478, -0.015006];
% First moments of inertia [mx, my, mz]
num_params{4}.mc = num_params{4}.m * com_4';
% Inertia tensor components [Ixx, Iyy, Izz, Ixy, Ixz, Iyz] from COM
I_c4 = [0.008147, -0.000001, 0;
       -0.000001, 0.000631, -0.000500;
        0, -0.000500, 0.008316];
% Inertia tensor about origin
I_o4 = I_c4 + (num_params{4}.m)*((com_4*(com_4'))*eye(3) - ((com_4')*com_4));
num_params{4}.I = [I_o4(1,1), I_o4(2,2), I_o4(3,3), I_o4(1,2), I_o4(1,3), I_o4(2,3)]';

% =========================================================================
%                             Link 5 Parameters
% =========================================================================
num_params{5}.m = 0.678106;
% Centre of mass coordinates [x, y, z]
com_5 = [0.000001, -0.009432, -0.063883];
% First moments of inertia [mx, my, mz]
num_params{5}.mc = num_params{5}.m * com_5';
% Inertia tensor components [Ixx, Iyy, Izz, Ixy, Ixz, Iyz] from COM
I_c5 = [0.001596, 0, 0;
        0, 0.001607, 0.000256;
        0, 0.000256, 0.000399];
% Inertia tensor about origin
I_o5 = I_c5 + (num_params{5}.m)*((com_5*(com_5'))*eye(3) - ((com_5')*com_5));
num_params{5}.I = [I_o5(1,1), I_o5(2,2), I_o5(3,3), I_o5(1,2), I_o5(1,3), I_o5(2,3)]';

% =========================================================================
%                             Link 6 Parameters
% =========================================================================
num_params{6}.m = 0.678106;
% Centre of mass coordinates [x, y, z]
com_6 = [0.000001, -0.045483, -0.009650];
% First moments of inertia [mx, my, mz]
num_params{6}.mc = num_params{6}.m * com_6';
% Inertia tensor components [Ixx, Iyy, Izz, Ixy, Ixz, Iyz] from COM
I_c6 = [0.001641, 0, 0;
        0, 0.000410, -0.000278;
        0, -0.000278, 0.001641];
% Inertia tensor about origin
I_o6 = I_c6 + (num_params{6}.m)*((com_6*(com_6'))*eye(3) - ((com_6')*com_6));
num_params{6}.I = [I_o6(1,1), I_o6(2,2), I_o6(3,3), I_o6(1,2), I_o6(1,3), I_o6(2,3)]';

% =========================================================================
%                             Link 7 Parameters
% =========================================================================
num_params{7}.m = 0.500657;
% Centre of mass coordinates [x, y, z]
com_7 = [-0.000281, -0.011402, -0.031080];
% First moments of inertia [mx, my, mz]
num_params{7}.mc = num_params{7}.m * com_7';
% Inertia tensor components [Ixx, Iyy, Izz, Ixy, Ixz, Iyz] from COM
I_c7 = [0.000570, 0.000002, 0.000003;
        0.000002, 0.000352, 0.000111;
        0.000003, 0.000111, 0.000609];
I_o7 = I_c7 + (num_params{7}.m)*((com_7*(com_7'))*eye(3) - ((com_7')*com_7));
num_params{7}.I = [I_o7(1,1), I_o7(2,2), I_o7(3,3), I_o7(1,2), I_o7(1,3), I_o7(2,3)]';

disp('Loaded all numerical parameters for Links 1 through 7.');