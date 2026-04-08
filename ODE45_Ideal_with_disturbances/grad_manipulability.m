function g = grad_manipulability(q)
    import casadi.*
    grad_w = Function.load('grad_manipulability.casadi');
    g = full(grad_w(q));
end