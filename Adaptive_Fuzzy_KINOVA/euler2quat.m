function quat = euler2quat(x)
% euler2quat - converts a vector of euler angles (ZYX) into quaternions
% Inputs:
%   x - 3x1 vectors [roll pitch yaw]
% Output:
%   quat - 4x1 quaternion vetcor [w x y z]

    roll = x(1); pitch = x(2); yaw = x(3);

    w = cos(roll/2)*cos(pitch/2)*cos(yaw/2) + sin(roll/2)*sin(pitch/2)*sin(yaw/2);
    x = sin(roll/2)*cos(pitch/2)*cos(yaw/2) - cos(roll/2)*sin(pitch/2)*sin(yaw/2);
    y = cos(roll/2)*sin(pitch/2)*cos(yaw/2) + sin(roll/2)*cos(pitch/2)*sin(yaw/2);
    z = cos(roll/2)*cos(pitch/2)*sin(yaw/2) - sin(roll/2)*sin(pitch/2)*cos(yaw/2);
    quat = [w; x; y; z];
end