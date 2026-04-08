function q = quatMultiply(q1, q2)
% quatMultiply - Multiplies two quaternions q1 and q2
% Inputs:
%   q1, q2 - 4x1 vectors [w x y z]
% Output:
%   q - 4x1 quaternion product [w x y z]

    w1 = q1(1); x1 = q1(2); y1 = q1(3); z1 = q1(4); v1 = [x1; y1; z1];
    w2 = q2(1); x2 = q2(2); y2 = q2(3); z2 = q2(4); v2 = [x2; y2; z2];
    
    q = [w1*w2 - (v1')*v2; w1*v2 + w2*v1 + cross(v1, v2)];
end
