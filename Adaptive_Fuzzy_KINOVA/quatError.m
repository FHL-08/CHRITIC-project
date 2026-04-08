function q_err = quatError(q_ref, q_act)
% quatError - Takes the quaternion difference between q_ref and q_act
% Inputs:
%   q_ref, q_act - 4x1 vectors [w x y z]
% Output:
%   q - 4x1 normalised quaternion product [w x y z]

    q_act_conj = [q_act(1); -q_act(2:4)];
    
    q_err = quatMultiply(q_ref, q_act_conj);
    q_err = q_err / norm(q_err);
end