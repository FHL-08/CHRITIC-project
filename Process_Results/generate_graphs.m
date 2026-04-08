clear; clc; close all;
load('conference_results_proposed.mat');
load('conference_results_NIC.mat');
load('conference_results_AWSF.mat');

colours = ['r', 'b', 'g'];

xShade = [5 7 7 5];

uncertainties = [0, 5, 10, 20, 30, 40, 50, 60, 70];
WTE = [5.4623, 5.6146, 5.777, 6.1335, 6.5338, 6.9795, 7.4679, 7.9899, 8.5308]; % worst-case tracking error during interaction (X 10^{-3});


figure(1);
hold on;
plot(t_AWSF, min_h_NBF_AWSF(:), colours(1), 'LineWidth', 1.5);
plot(t_NIC, min_h_NBF_NIC(:), colours(2), 'LineWidth', 1.5);
plot(t, min_h_NBF(:), colours(3), 'LineWidth', 1.5);
aggregate_data = [min_h_NBF_AWSF(:); min_h_NBF_NIC(:); min_h_NBF(:)];
yShade = [min(aggregate_data) min(aggregate_data) max(aggregate_data) max(aggregate_data)];
patch(xShade, yShade, [0.8 0.8 0.8], ...  % Gray color
      'FaceAlpha', 0.3, ...              % Transparency
      'EdgeColor', 'none');

% Annotations
yline(0, 'k--', 'LineWidth', 1.2);
rectangle('Position', [-0.05, -0.12, 0.14, 0.12], 'Curvature', [1 1], 'EdgeColor', 'm', ...
            'LineStyle', ':', 'LineWidth', 1.5);
hold off;

title('Non-smooth Barrier Function', 'fontsize', 15, 'Interpreter', 'latex');
xlabel('Time [s]', 'fontSize', 12, 'Interpreter', 'latex');
xlim([-0.05 10]);
ylabel('$\min{h_{\mathrm{NBF}}}$', 'fontSize', 12, 'Interpreter', 'latex');
ylim([min(aggregate_data) max(aggregate_data)]);
legend('show', 'Location', 'Best');
legend('AWORG', 'NIC', 'Proposed');
box on
grid on
grid minor
set(gca, 'fontsize', 12);
set(gca, 'TickDir', 'out');

figure(2);
hold on;
plot(t_AWSF, tau_hist_AWSF(2, :), colours(1), 'LineWidth', 1.5);
plot(t_NIC, tau_hist_NIC(2, :), colours(2), 'LineWidth', 1.5);
plot(t, tau_hist(2, :), colours(3), 'LineWidth', 1.5);
aggregate_data = [tau_hist_AWSF(2, :), tau_hist_NIC(2, :), tau_hist(2, :)];
yShade = [min(aggregate_data) min(aggregate_data) max(aggregate_data) max(aggregate_data)];
patch(xShade, yShade, [0.8 0.8 0.8], ...  % Gray color
      'FaceAlpha', 0.3, ...              % Transparency
      'EdgeColor', 'none');

% Annotations
yline(32, 'k--', 'LineWidth', 1.2);
rectangle('Position', [3.15, 31, 0.7, 37], 'Curvature', [1 1], 'EdgeColor', 'm', ...
            'LineStyle', ':', 'LineWidth', 1.5);
rectangle('Position', [6.15, 31, 0.2, 24], 'Curvature', [1 1], 'EdgeColor', 'm', ...
            'LineStyle', ':', 'LineWidth', 1.5);
rectangle('Position', [-0.08, 31, 0.2, 32], 'Curvature', [1 1], 'EdgeColor', 'm', ...
            'LineStyle', ':', 'LineWidth', 1.5);
hold off;
title('Joint 1 Torques', 'fontsize', 15, 'Interpreter', 'latex');
xlabel('Time [s]', 'fontSize', 12, 'Interpreter', 'latex');
xlim([-0.08 10]);
ylabel('Joint 1 Toruqes [Nm]', 'fontSize', 12, 'Interpreter', 'latex');
ylim([min(aggregate_data) max(aggregate_data)]);
legend('show', 'Location', 'Best');
legend('AWORG', 'NIC', 'Proposed');
box on
grid on
grid minor
set(gca, 'fontsize', 12);
set(gca, 'TickDir', 'out');

figure(3);
hold on;
plot(t_AWSF, impedance_track_error_AWSF(:), colours(1), 'LineWidth', 1.5);
plot(t_NIC, impedance_track_error_NIC(:), colours(2), 'LineWidth', 1.5);
plot(t, impedance_track_error(:), colours(3), 'LineWidth', 1.5);
aggregate_data = [impedance_track_error_AWSF(:); impedance_track_error_NIC(:); impedance_track_error(:)];
yShade = [min(aggregate_data) min(aggregate_data) max(aggregate_data) max(aggregate_data)];
patch(xShade, yShade, [0.8 0.8 0.8], ...  % Gray color
      'FaceAlpha', 0.3, ...              % Transparency
      'EdgeColor', 'none'); 
hold off
title('Norm of Impedance Tracking Error', 'fontsize', 15, 'Interpreter', 'latex');
xlabel('Time [s]', 'fontSize', 12, 'Interpreter', 'latex');
xlim([0 10]);
ylabel('$\|\mathbf{E}_{z} - \mathbf{E}_{z, \mathrm{imp}}\|$ ', 'fontSize', 12, 'Interpreter', 'latex');
ylim([min(aggregate_data) max(aggregate_data)]);
legend('show', 'Location', 'Best');
legend('AWORG', 'NIC', 'Proposed');
box on
grid on
grid minor
set(gca, 'fontsize', 12);
set(gca, 'TickDir', 'out');

figure(5);
plot(uncertainties, WTE, colours(2), 'LineWidth', 1.5, 'Marker', '.', 'MarkerSize', 12);
aggregate_data = WTE;
title('Effect of model mismatch during interaction', 'fontsize', 15, 'Interpreter', 'latex');
xlabel('Model Mismatch [\%]', 'fontSize', 12, 'Interpreter', 'latex');
xlim([0 70]);
ylabel('Worst-case norm of tracking error [$\times 10^{-3}$]', 'fontSize', 12, 'Interpreter', 'latex');
ylim([min(aggregate_data) max(aggregate_data)]);
box on
grid on
grid minor
set(gca, 'fontsize', 12);
set(gca, 'TickDir', 'out');