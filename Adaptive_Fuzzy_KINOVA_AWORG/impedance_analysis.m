%% Complex Impedance Analysis Script

clc
clear
close all

% ---------------------------------------------------------
% CONFIGURATION
% ---------------------------------------------------------
axis_idx = 1; % 1=X, 2=Y, 3=Z
interaction_threshold = 0.01; % Force threshold to detect active interaction

% Target Impedance Parameters
pos_omega_n = 7;
rot_omega_n = 4;

K_p = (pos_omega_n^2) * eye(3);
B_p = 2 * pos_omega_n * eye(3);
M_d_val = 1;

% Determine theoretical values based on axis
if axis_idx <= 3
    % Translational axis
    k_target = K_p(axis_idx, axis_idx);
    b_target = B_p(axis_idx, axis_idx);
    m_target = M_d_val;
else
    % Rotational axis (indices 4-6 map to 1-3 for K_o)
    K_o = (rot_omega_n^2) * eye(3);
    B_o = 2 * rot_omega_n * eye(3);
    k_target = K_o(axis_idx-3, axis_idx-3);
    b_target = B_o(axis_idx-3, axis_idx-3);
    m_target = M_d_val;
end

% ---------------------------------------------------------
% LOAD DATA
% ---------------------------------------------------------
try
    load('Simulation_Data.mat'); 
    fprintf('Data loaded successfully.\n');
catch
    error('Could not find Simulation_Data.mat. Please ensure the file is in the current directory.');
end

% Extract Data handling structure variation
if exist('out', 'var')
    time_raw = out.tout;
    error_state_raw = out.error_state; 
    force_hist_raw = out.force_hist; 
else
    if size(error_state, 1) < size(error_state, 2)
        error_state_raw = error_state';
        force_hist_raw = force_hist';
        time_raw = t'; 
    else
        time_raw = t;
        error_state_raw = error_state;
        force_hist_raw = force_hist;
    end
end

% ---------------------------------------------------------
% RESAMPLE @ 20 times fundamental frequency of F_h
% ---------------------------------------------------------
dt_mean = 0.01;
Fs = 1 / dt_mean;
time = (min(time_raw):dt_mean:max(time_raw))';

% Linear interpolation to uniform grid
error_state = interp1(time_raw, error_state_raw, time, 'linear');
force_hist = interp1(time_raw, force_hist_raw, time, 'linear');

fprintf('Data resampled to uniform grid with Fs = %.2f Hz\n', Fs);

% ---------------------------------------------------------
% PREPARE SIGNALS
% ---------------------------------------------------------
pos_error = error_state(:, axis_idx);
force_in = force_hist(:, axis_idx);

% Select Interaction Window
interaction_indices = find(abs(force_in) > interaction_threshold);
% interaction_indices = find(time >= 3 & time <= 4);

if isempty(interaction_indices)
    warning('No significant interaction force detected. Using entire dataset.');
    segment_force = force_in;
    segment_error = pos_error;
else
    segment_force = force_in(interaction_indices);
    segment_error = pos_error(interaction_indices);
end

[xc, lags] = xcorr(segment_force, segment_error);   % cross-correlation
[~, I] = max(xc);                                   % index of max correlation
delay_samples = lags(I);                            % estimated delay in samples

if delay_samples ~= 0
    fprintf('Estimated delay: %d samples (%.4f s)\n', delay_samples, delay_samples/Fs);
    % Shift error signal to align with force
    segment_error = circshift(segment_error, -delay_samples);
    segment_error = segment_error(-delay_samples:end);
    segment_force = segment_force(-delay_samples:end);
end

% Apply windowing to reduce spectral leakage at edges
win = hann(length(segment_force));
segment_force_win = segment_force .* win;
segment_error_win = segment_error .* win;

% ---------------------------------------------------------
% FREQUENCY DOMAIN ANALYSIS
% ---------------------------------------------------------
L = length(segment_force); 
NFFT = 5000;

Y_Force = fft(segment_force_win, NFFT)/L;
Y_Error = fft(segment_error_win, NFFT)/L;
f = Fs/2 * linspace(0, 1, NFFT/2+1);

% Compute Impedance Z(jw) = F(jw) / X(jw)
% Note: X(jw) here is position error. 
% The result Z_complex corresponds to Dynamic Stiffness D(s) = Ms^2 + Bs + K
Z_complex = Y_Force ./ Y_Error;

% Single-sided spectrum
Z_complex = Z_complex(1:NFFT/2+1);
Y_Force_mag = 2*abs(Y_Force(1:NFFT/2+1));

% Find Dominant Frequency
[~, max_idx] = max(Y_Force_mag(3:end)); % Ignore DC/very low freq
max_idx = max_idx + 5;
dominant_freq_Hz = f(max_idx);
omega = 2 * pi * dominant_freq_Hz;

measured_Z = Z_complex(max_idx);

% ---------------------------------------------------------
% 6. THEORETICAL CALCULATION & COMPARISON
% ---------------------------------------------------------
% Theoretical Z_d(jw) = K - M*w^2 + j*B*w
theoretical_Z = (k_target - m_target * omega^2) + 1j * (b_target * omega);

% Check for sign flip
% If the measured real part is negative (and theoretical is positive), 
% or vice versa, the error definition might be inverted relative to force.
% Standard: F = Z * x. If x = x_des - x_act, vs x = x_act - x_des.
if sign(real(measured_Z)) ~= sign(real(theoretical_Z))
    measured_Z = -measured_Z; % Flip sign to match convention
    fprintf('NOTE: Sign flipped to match theoretical convention.\n');
end

% ---------------------------------------------------------
% 7. DISPLAY RESULTS
% ---------------------------------------------------------
fprintf('\n=================================================\n');
fprintf('   IMPEDANCE VERIFICATION (Frequency Domain)     \n');
fprintf('=================================================\n');
fprintf('Dominant Excitation Freq: %.2f Hz (%.2f rad/s)\n', dominant_freq_Hz, omega);
fprintf('-------------------------------------------------\n');
fprintf('METRIC         | THEORETICAL  | MEASURED     \n');
fprintf('-------------------------------------------------\n');
fprintf('Real Part (N/m)| %10.4f   | %10.4f\n', real(theoretical_Z), real(measured_Z));
fprintf('Imag Part (N/m)| %10.4f   | %10.4f\n', imag(theoretical_Z), imag(measured_Z));
fprintf('Magnitude (N/m)| %10.4f   | %10.4f\n', abs(theoretical_Z), abs(measured_Z));
fprintf('Phase (rad)    | %10.4f   | %10.4f\n', angle(theoretical_Z), angle(measured_Z));
fprintf('-------------------------------------------------\n');
fprintf('Effective Parameters (Approx):\n');
fprintf('Stiffness (K_eff) approx Real(Z): %.4f N/m\n', real(measured_Z));
fprintf('Damping (B_eff) approx Imag(Z)/w: %.4f Ns/m\n', imag(measured_Z)/omega);
fprintf('=================================================\n');

% ---------------------------------------------------------
% 8. PLOTS
% ---------------------------------------------------------
figure('Color', 'w');
subplot(2,1,1);
plot(f, abs(Z_complex), 'b', 'LineWidth', 1.5); hold on;
plot(dominant_freq_Hz, abs(measured_Z), 'ro', 'MarkerSize', 8, 'LineWidth', 2);
xlim([0 10]); 
title(['Impedance Magnitude |Z(j\omega)| at Axis ' num2str(axis_idx)]);
xlabel('Frequency (Hz)'); ylabel('|Z| (N/m)'); grid on;
legend('Measured Z', 'Dominant Freq Point');

subplot(2,1,2);
bar([real(theoretical_Z), real(measured_Z); imag(theoretical_Z), imag(measured_Z)]);
xticklabels({'Real Part', 'Imag Part'});
legend('Theoretical', 'Measured');
title('Comparison at Dominant Frequency');
grid on;

