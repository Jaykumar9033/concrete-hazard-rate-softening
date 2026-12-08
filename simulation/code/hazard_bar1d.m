function T = hazard_bar1d(shapes, Ns)
% HAZARD_BAR1D  MATLAB/Octave port of the 1D verification (bar1d.py).
%   T = hazard_bar1d()               all five shapes, N = 5 and 20
%   T = hazard_bar1d(shapes, Ns)     e.g. hazard_bar1d({'linear','Hordijk'}, [5 20])
%   Returns a table-like struct with the critical bar length
%   L_c from the finite element bar (Newton + indirect displacement control)
%   and from Theorem 1, for five softening shapes and both crack-band variants.
%   Units: E = f_t = G_F = 1, so l_ch = 1.  Runs in MATLAB R2016b+ and Octave 6+.
%
%   Each new equation used here is in the manuscript:
%     zeta  = max|q'(xi)|                    (unit-area shape, xi = w f_t/G_F)
%     L_c,B = l_ch / zeta                    (cohesive-consistent scaling)
%     L_c,A = h + (l_ch - h/2) / zeta        (total-strain scaling), h = L/N

if nargin < 1 || isempty(shapes), shapes = {'linear','bilinear','Gaussian','exponential','Hordijk'}; end
if nargin < 2 || isempty(Ns), Ns = [5 20]; end
variants = {'A','B'};
T = struct('shape',{},'variant',{},'N',{},'Lc_fe',{},'Lc_th',{},'relerr',{});
fprintf('%-12s %s %4s %12s %12s %10s\n','shape','v','N','Lc (FE)','Lc (theory)','rel.err');
for i = 1:numel(shapes)
  for j = 1:numel(variants)
    for N = Ns
      Lt = Lc_theory(shapes{i}, variants{j}, N);
      Ln = Lc_numeric(shapes{i}, variants{j}, N, Lt);
      k = numel(T) + 1;
      T(k).shape = shapes{i}; T(k).variant = variants{j}; T(k).N = N;
      T(k).Lc_fe = Ln; T(k).Lc_th = Lt; T(k).relerr = abs(Ln - Lt) / Lt;
      fprintf('%-12s %s %4d %12.6f %12.6f %10.2e\n', shapes{i}, variants{j}, N, Ln, Lt, T(k).relerr);
    end
  end
end
end

% ------------------------------------------------------------------------
function [q, dq, xmax] = shape_fun(name)
c1 = 3; c2 = 6.93;
hraw = @(x) (1 + (c1*x).^3).*exp(-c2*x) - x*(1 + c1^3)*exp(-c2);
switch name
  case 'linear'
    q = @(x) max(1 - x/2, 0);           dq = @(x) -0.5*(x < 2);         xmax = 2;
  case 'bilinear'
    q = @(x) (x < 0.8).*(1 - (2/3)*x/0.8) + (x >= 0.8).*max((1/3)*(3.6 - x)/2.8, 0);
    dq = @(x) -(x < 0.8)*(2/3)/0.8 - (x >= 0.8 & x < 3.6)*(1/3)/2.8;  xmax = 3.6;
  case 'exponential'
    q = @(x) exp(-x);                   dq = @(x) -exp(-x);             xmax = 40;
  case 'Gaussian'
    q = @(x) exp(-pi*x.^2/4);           dq = @(x) -(pi*x/2).*exp(-pi*x.^2/4); xmax = 8;
  case 'Hordijk'
    a = integral(hraw, 0, 1);
    q = @(x) hraw(min(x*a, 1));
    dq = @(x) a*((x*a < 1).*(3*c1^3*(x*a).^2.*exp(-c2*x*a) - c2*(1 + (c1*x*a).^3).*exp(-c2*x*a) - (1 + c1^3)*exp(-c2)));
    xmax = 1/a;
end
end

function z = zeta_of(name)
[~, dq, xmax] = shape_fun(name);
x = linspace(0, xmax, 400001);
z = max(abs(dq(x)));
end

function law = make_law(name, ft, h, variant)
% Monotone lookup table kappa -> sigma for the crack-band-regularized law.
E = 1; GF = 1;
[q, ~, xmax] = shape_fun(name);
xi = [xmax*linspace(0, 1, 20001).^2, 50*xmax];
qq = q(xi);
if strcmp(variant, 'A')
  sxi = (GF/h - ft^2/(2*E)) / ft;              % g_post = f_t * sxi * (unit area)
  kap = ft/E + sxi*xi;
else
  kap = ft*qq/E + (xi*GF/ft)/h;                % kappa = sigma/E + w/h
end
law.k = [0, kap];  law.s = [0, ft*qq];  law.k0 = ft/E;
assert(all(diff(law.k) > 0), 'element-level snap-back: h too large');
end

function [D, dD] = damage(law, kap)
E = 1;
s = interp1(law.k, law.s, kap, 'linear', 0);
idx = discretize_idx(law.k, kap);
ds = (law.s(idx+1) - law.s(idx)) ./ (law.k(idx+1) - law.k(idx));
ds(kap >= law.k(end)) = 0;
D = zeros(size(kap)); dD = zeros(size(kap));
m = kap > law.k0;
D(m)  = 1 - s(m) ./ (E*kap(m));
dD(m) = (s(m) - kap(m).*ds(m)) ./ (E*kap(m).^2);
D = min(max(D, 0), 1 - 1e-6);
end

function idx = discretize_idx(edges, x)
% index i such that edges(i) <= x < edges(i+1) (edges strictly increasing)
n = numel(edges);
idx = floor(interp1(edges, 1:n, min(max(x, edges(1)), edges(end)), 'linear'));
idx = min(max(idx, 1), n - 1);
end

function snap = solve_bar(L, N, name, variant)
E = 1; ft = 1; delta = 0.02;
h = L/N; weak = floor(N/2) + 1;
lawN = make_law(name, ft, h, variant);
lawW = make_law(name, ft*(1 - delta), h, variant);
kap = lawN.k0*ones(N,1); kap(weak) = lawW.k0;
u = zeros(N+1,1); lam = 0;
iend = find(lawW.s(2:end) < 1e-3*lawW.s(2), 1) + 1;
t0 = lawW.k0*h; tend = lawW.k(iend)*h;
taus = [linspace(0, t0, 11), t0 + (tend - t0)*linspace(0, 1, 401).^2];
taus = taus(2:end);
c = zeros(N+1,1); c(weak+1) = 1; c(weak) = -1;
fext = zeros(N+1,1); fext(end) = 1;
free = 2:N+1;
path_u = 0; path_s = 0;
for tau = taus
  for it = 1:60
    eps = diff(u)/h;
    kt = max(kap, eps);
    [D, dD] = deal(zeros(N,1));
    [D(:), dD(:)] = damage(lawN, kt);
    [Dw, dDw] = damage(lawW, kt(weak));  D(weak) = Dw; dD(weak) = dDw;
    sig = (1 - D).*E.*eps;
    Et = (1 - D)*E - (eps >= kap).*E.*eps.*dD;
    fint = zeros(N+1,1);
    fint(1:N) = fint(1:N) - sig; fint(2:N+1) = fint(2:N+1) + sig;
    R = fint - lam*fext;  g = c'*u - tau;
    K = zeros(N+1);
    for e = 1:N
      K(e:e+1, e:e+1) = K(e:e+1, e:e+1) + Et(e)/h*[1 -1; -1 1];
    end
    A = [K(free,free), -fext(free); c(free)', 0];
    rhs = -[R(free); g];
    if norm(rhs) < 1e-12*(1 + abs(tau)), break; end
    sol = A \ rhs;
    u(free) = u(free) + sol(1:N);  lam = lam + sol(end);
  end
  kap = max(kap, diff(u)/h);
  path_u(end+1) = u(end); path_s(end+1) = lam; %#ok<AGROW>
end
[~, ip] = max(path_s);
snap = any(diff(path_u(ip:end)) < -1e-12*max(1, max(abs(path_u))));
end

function Lt = Lc_theory(name, variant, N)
z = zeta_of(name); lch = 1/(1 - 0.02)^2;
if strcmp(variant, 'B')
  Lt = lch/z;
else
  Lt = (lch/z) / (1 - 1/N + 1/(2*N*z));
end
end

function Lc = Lc_numeric(name, variant, N, Lt)
lo = 0.95*Lt; hi = 1.05*Lt;
assert(~solve_bar(lo, N, name, variant) && solve_bar(hi, N, name, variant), 'bracket');
for k = 1:16
  mid = 0.5*(lo + hi);
  if solve_bar(mid, N, name, variant), hi = mid; else, lo = mid; end
end
Lc = 0.5*(lo + hi);
end
