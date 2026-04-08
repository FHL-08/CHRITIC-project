function [y_l, y_r] = karnik_mendel_algorithm(y, w_l, w_u)
% Computes the Type-Reduced set [y_l, y_r] for multiple systems simultaneously.
%
% Inputs:
%   y   : [N_rules x N_states] matrix of rule consequents
%   w_l : [N_rules x N_states] matrix of Lower firing strengths
%   w_u : [N_rules x N_states] matrix of Upper firing strengths
%
% Outputs:
%   y_l : [1 x N_states] Left endpoint of the interval
%   y_r : [1 x N_states] Right endpoint of the interval

    [n_rules, n_states] = size(y);
    
    % Sort consequents ascending along the rule dimension
    [y_sorted, idx] = sort(y, 1);
    
    % Reorder weights to match sorted consequents
    % Create linear indices to reorder columns independently
    col_offsets = (0:n_states-1) * n_rules;
    flat_idx = idx + col_offsets;
    
    w_l_sorted = w_l(flat_idx);
    w_u_sorted = w_u(flat_idx);

    % Compute Left and Right Endpoints
    y_l = compute_centroid(y_sorted, w_l_sorted, w_u_sorted, 'min');
    y_r = compute_centroid(y_sorted, w_l_sorted, w_u_sorted, 'max');
end

function out = compute_centroid(y, w_l, w_u, mode)
    [n_rules, n_states] = size(y);
    
    % Initialise switch point k at the middle of the rule base
    k = repmat(floor(n_rules/2), 1, n_states);
    
    % Rule index vector for masking
    rule_idx = (1:n_rules)';
    
    % Iterative KM Procedure
    for iter = 1:10 
        k_prev = k;
        
        % Create mask: True where rule_index <= current switch point k
        % mask is [n_rules x n_states]
        mask = rule_idx <= k; 
        
        if strcmp(mode, 'min')
             % For y_l (Min):
             % w_i = w_u  if i <= k
             % w_i = w_l  if i > k
             w = w_l;
             w(mask) = w_u(mask);
        else
             % For y_r (Max):
             % w_i = w_l  if i <= k
             % w_i = w_u  if i > k
             w = w_u;
             w(mask) = w_l(mask);
        end
        
        % Compute Centroid for current weights
        num = sum(y .* w, 1);
        den = sum(w, 1);
        c = num ./ (den + 1e-9);
        
        % Find new switch point k
        % k is the index such that y(k) <= c <= y(k+1)
        % In a sorted array, this is simply the count of elements <= c
        k = sum(y <= c, 1);
        
        % Clamp k to ensure it stays within valid bounds [1, n_rules-1]
        k = max(1, min(n_rules-1, k));
        
        % Check for convergence (if k hasn't changed for ANY state)
        if all(k == k_prev)
            break;
        end
    end
    out = c;
end