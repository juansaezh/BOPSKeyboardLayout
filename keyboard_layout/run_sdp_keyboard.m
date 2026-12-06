function x = run_sdp_keyboard(coef, sign_matrix, maxits)
% BOPS-T acquisition for the keyboard layout application (called from
% keyboard_kendall.py): minimises the sampled surrogate
%   f(x) = sum_{i<j} coef(i,j) * phi_ij(x)
% over permutations with the C-SDP relaxation of the QAP (assign_csdp, ADMM
% mode), as run_sdp_qap.m does for the QAP benchmark.
%
%   coef:        n x n, coefficients in the strict upper triangle.
%   sign_matrix: n x n, +c above the diagonal, -c below, c = 1/sqrt(n(n-1)/2).
%   maxits:      maximum number of ADMM iterations.
%
% Returns x (1 x n, 1-based): x(i) is the column of the 1 in row i of
% results.P_stochastic, so that
%   trace(coef * P * sign_matrix * P') = sum_{i<j} coef(i,j) * sign_matrix(x(j), x(i)).
%
% Needs ../csdp-master on the MATLAB path (keyboard_kendall.py adds it).

n = size(coef, 1);
problem = struct;
problem.A = coef;
problem.B = sign_matrix;
problem.P0 = eye(n);       % initialization
problem.maxits = maxits;
problem.varsize = 2;       % number of graph nodes per variable
problem.stoch = 1;         % stochastic projection to a permutation
problem.mode = 'admm';

results = assign_csdp(problem);
[~, x] = max(results.P_stochastic, [], 2);
x = x';
end
