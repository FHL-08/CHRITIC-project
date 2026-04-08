function [f_hat, fuzzy] = fuzzy_inference(x_f_input, theta_f_flat, params)
    % fuzzy inference module
    % Inputs:
    %   x_f_input     : [num_inputs × num_states]
    %   theta_f_flat  : flattened consequent parameters
    %   params        : struct containing all fuzzy parameters
    %
    % Outputs:
    %   f_hat         : [num_states × 1] fuzzy output
    %   fuzzy         : struct with intermediate values for logging/debugging

    num_inputs = params.num_inputs_f;
    num_states = params.num_states;
    num_rules = params.num_rules;
    num_consequent = params.num_consequent_params;

    %% --- Prepare Inputs ---
    % reshape to [1 × num_inputs × num_states]
    x_f_tensor = reshape(x_f_input, [1, num_inputs, num_states]);

    % lower MF scaling tensor
    lmf_scale_tensor = reshape(params.lmf_scale, [1, num_inputs, 1]);

    %% --- Membership Functions ---
    mu_fu = exp(-(x_f_tensor - params.centre_u_all).^2 ./ ...
                (2 * params.sigma_u_all.^2));

    mu_fl = lmf_scale_tensor .* exp(-(x_f_tensor - params.centre_l_all).^2 ./ ...
                (2 * params.sigma_l_all.^2));

    %% --- Firing Strengths ---
    w_u = reshape(prod(mu_fu, 2), [num_rules, num_states]);
    w_l = reshape(prod(mu_fl, 2), [num_rules, num_states]);

    % Normalisation safeguards
    w_sum_u = sum(w_u, 1);
    w_sum_l = sum(w_l, 1);

    tiny_u = w_sum_u < 1e-6;
    tiny_l = w_sum_l < 1e-6;

    w_sum_u(tiny_u) = 1;
    w_u(:, tiny_u) = 1/num_rules;

    w_sum_l(tiny_l) = 1;
    w_l(:, tiny_l) = 1/num_rules;

    w_u_norm = w_u ./ w_sum_u;
    w_l_norm = w_l ./ w_sum_l;

    %% --- Consequent Evaluation ---
    % Augmented input: [1; x_f_input] → [num_consequent × num_states]
    x_aug = [ones(1, num_states); x_f_input];

    % reshape theta into [num_rules × num_consequent × num_states]
    theta_3d = permute(reshape(theta_f_flat', ...
                    [num_consequent, num_rules, num_states]), [2, 1, 3]);

    % reshape x_aug to [1 × num_consequent × num_states]
    x_aug_tensor = reshape(x_aug, [1, num_consequent, num_states]);

    % rule outputs: sum over consequent dimension
    y_rules = squeeze(sum(theta_3d .* x_aug_tensor, 2));

    %% --- Final Fuzzy Output ---
    f_hat = (sum(y_rules .* w_l_norm, 1) + ...
             sum(y_rules .* w_u_norm, 1))' / 2;

    %% --- Logging Struct ---
    fuzzy.w_u_norm = w_u_norm;
    fuzzy.w_l_norm = w_l_norm;
    fuzzy.y_rules = y_rules;
    fuzzy.x_aug = x_aug;
    fuzzy.mu_fu = mu_fu;
    fuzzy.mu_fl = mu_fl;
end
