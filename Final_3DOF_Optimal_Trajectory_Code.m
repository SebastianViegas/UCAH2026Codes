%% HARV 3-DOF UNPOWERED TRAJECTORY
function results = HARV_Untrimmed_vs_Trimmed(xlsxFile)
if nargin < 1 || isempty(xlsxFile)
    xlsxFile = 'Trajectory Database.xlsx';
end

%% Vehicle / environment / constraints (shared)
Pbase.m     = 120.0;
Pbase.R_E   = 6371000.0;
Pbase.g0    = 9.80665;
Pbase.h0    = 29000.0;
Pbase.M0    = 8.0;
Pbase.aero_alt_km   = 30;
Pbase.use_mach_data = true;
Pbase.CA_mach_scaling = false;
Pbase.h_max     = 30000;
Pbase.M_min     = 3.0;
Pbase.h_margin  = 50;
Pbase.M_margin  = 0.02;
Pbase.gam_min   = -88*pi/180;
Pbase.gam_max   =  88*pi/180;
Pbase.odeopt    = odeset('RelTol',1e-8,'AbsTol',1e-8,'MaxStep',2.0);
[~, a0]    = atmos(Pbase.h0);
[~, Pbase.aSL] = atmos(0);
Pbase.V0 = Pbase.M0 * a0;

%% Untrimmed aero + optimisation
fprintf('\n========== UNTRIMMED ==========\n');
P_u = Pbase;
P_u.aero = build_aero_table(xlsxFile, P_u, 'untrimmed');
P_u.S    = P_u.aero.S;
P_u.Lref = P_u.aero.Lref;
best_u = run_optimisation(P_u, 'untrimmed');

%% Trimmed aero + optimisation
% Hard-coded trimmed table: only the preferred points.
% When the sheet has both a raw trim and an INTERPOLATED entry at the
% same (Mach, alpha), the INTERPOLATED values are used.
fprintf('\n========== TRIMMED ==========\n');
P_t = Pbase;
P_t.aero = build_trimmed_aero_hardcoded(P_u.aero.S, P_u.aero.Lref);
P_t.S    = P_t.aero.S;
P_t.Lref = P_t.aero.Lref;
best_t = run_optimisation(P_t, 'trimmed');

%% Plots
plot_untrimmed(best_u, P_u);
plot_comparison(best_u, P_u, best_t, P_t, 'Trimmed optimum');

%% Package results
results.untrimmed = best_u;
results.trimmed   = best_t;
results.P_u       = P_u;
results.P_t       = P_t;
results.file      = xlsxFile;
end

%% Optimisation driver
function best = run_optimisation(P, tag)
aMin = min(P.aero.alpha);  aMax = max(P.aero.alpha);
P.lb = [ 0  aMin aMin  0  aMin];
P.ub = [90  aMax aMax 30  aMax];

% Compact grid — keeps runtime reasonable (~a few minutes, not forever)
G  = [2 5 10 20 30 45 60 90];
AC = unique(min(max([-3 0 3],  aMin), aMax));
AG = unique(min(max([3 6 10],  aMin), aMax));
HD = [8 12 16 20 24];
AD = unique(min(max([-6 -3 0], aMin), aMax));

nGrid = numel(G)*numel(AC)*numel(AG)*numel(HD)*numel(AD);
fprintf('Stage 1: grid search (%s)  %d trajectories  alpha [%.1f, %.1f] ...\n', ...
        tag, nGrid, aMin, aMax);
cand = [];
soft = [];
for g = G, for ac = AC, for ag = AG, for hd = HD, for ad = AD
    p = [g ac ag hd ad];
    r = simulate(p, P);
    if feasible(r, p, P)
        cand(end+1,:) = [r.range p]; %#ok<AGROW>
    elseif r.ok
        soft(end+1,:) = [r.range p]; %#ok<AGROW>
    end
end, end, end, end, end

if isempty(cand) && isempty(soft)
    error('HARV:opt', 'No %s trajectory reached the ground on the grid.', tag);
end
if isempty(cand)
    fprintf('  0 hard-feasible; using %d soft (ground-reaching) starts\n', size(soft,1));
    cand = soft;
else
    fprintf('  %d feasible; best grid range = %.1f km\n', size(cand,1), max(cand(:,1)));
end
cand = sortrows(cand, -1);

nStart = min(3, size(cand,1));
fsopt  = optimset('TolX',1e-3,'TolFun',1e-3,'MaxFunEvals',1500, ...
                  'MaxIter',1500,'Display','off');
best = struct('range', -inf);
bestSoft = struct('range', -inf);
fprintf('Stage 2: refining %d starts (%s) ...\n', nStart, tag);
for k = 1:nStart
    p_opt = fminsearch(@(p) cost(p, P), cand(k,2:end), fsopt);
    r = simulate(p_opt, P);
    if r.ok
        fprintf('  start %d: range %.2f km, peak %.1f m, Mach %.4f\n', ...
                k, r.range, r.peak, r.mach);
    end
    if feasible(r, p_opt, P) && r.range > best.range
        best = r; best.p = p_opt;
    elseif r.ok && r.range > bestSoft.range
        bestSoft = r; bestSoft.p = p_opt;
    end
end
if ~isfinite(best.range)
    if isfinite(bestSoft.range)
        fprintf('  No hard-feasible refined solution; taking best ground-reaching result.\n');
        best = bestSoft;
    else
        error('HARV:opt', 'Refinement produced no usable %s solution.', tag);
    end
end

% Report
Mlo = P.aero.Mach(1);  Mhi = P.aero.Mach(end);
fprintf('\n--- %s OPTIMUM ---\n', upper(tag));
fprintf('Launch gamma0   : %7.3f deg\n', best.p(1));
fprintf('Climb  alpha    : %7.3f deg   %s\n', best.p(2), ld_str(best.p(2),Mlo,Mhi,P));
fprintf('Glide  alpha    : %7.3f deg   %s\n', best.p(3), ld_str(best.p(3),Mlo,Mhi,P));
fprintf('Dive start alt  : %7.3f km\n',  best.p(4));
fprintf('Dive   alpha    : %7.3f deg   %s\n', best.p(5), ld_str(best.p(5),Mlo,Mhi,P));
fprintf('Peak altitude   : %8.2f km\n', best.peak/1e3);
fprintf('Impact Mach     : %8.3f\n', best.mach);
fprintf('Range           : %8.1f km\n', best.range);
fprintf('Flight time     : %8.1f s\n\n', best.tf);
best.tag = tag;
end

%%  Aero table builder  (mode = 'untrimmed' | 'trimmed' | 'all')
function A = build_aero_table(file, P, mode)
if nargin < 3, mode = 'untrimmed'; end
if ~isfile(file)
    error('HARV:file', 'Aero database "%s" not found (cwd: %s).', file, pwd);
end
try
    C = readcell(file, 'Sheet', 1);
catch
    tmp = [tempname '.xlsx'];
    copyfile(file, tmp);
    C = readcell(tmp, 'Sheet', 1);
    delete(tmp);
end
[nR, nC] = size(C);

% Find header row containing "Mach"
hdr = [];
for i = 1:nR
    for j = 1:nC
        if istext(C{i,j}) && strcmpi(strtrim(char(C{i,j})), 'Mach')
            hdr = i; break;
        end
    end
    if ~isempty(hdr), break; end
end
if isempty(hdr)
    error('HARV:file', 'No "Mach" header found in %s.', file);
end

col  = @(key) find_col(C(hdr,:), key, file);
cMach = col('mach');   cAoA = col('angle of attack');
cFx   = col('fx');     cFy  = col('fy');
cMz   = col('mz');     cAlt = col('altitude');

S    = value_below(C, 'planform');
Lref = value_below(C, 'reference length');
if isnan(S),    error('HARV:file', 'Planform reference area not found.'); end
if isnan(Lref), error('HARV:file', 'Reference length not found.');        end
half = any(cellfun(@(c) istext(c) && contains(lower(char(c)),'half model'), C(:)));
kF   = 1 + half;
cond = read_conditions(C);

% Collect rows according to mode
% Untrimmed: only 30 km rows, exclude anything labelled "trim"
% Trimmed:   all rows labelled "trim" (any altitude) — data is sparse so we
%            keep every available point to give the optimiser a usable table
D = [];                                 % [Mach alpha Fx Fy Mz alt]
nInc = 0; nAlt = 0; nBad = 0; nSkip = 0;
for i = hdr+1:nR
    isTrim = any(cellfun(@(c) istext(c) && contains(lower(char(c)), 'trim'), C(i,:)));
    switch lower(mode)
        case 'untrimmed'
            if isTrim, nSkip = nSkip + 1; continue; end
        case 'trimmed'
            if ~isTrim, nSkip = nSkip + 1; continue; end
        case 'all'
            % keep everything
        otherwise
            error('HARV:mode', 'Unknown mode "%s".', mode);
    end

    row = [num(C{i,cMach}) num(C{i,cAoA}) num(C{i,cFx}) num(C{i,cFy}) ...
           num(C{i,cMz})   num(C{i,cAlt})];
    if all(isnan(row([3 4]))) && all(isnan(row([1 2 6]))), continue; end
    if any(isnan(row([1 2 3 4 6]))) || (row(3)==0 && row(4)==0) || row(1) <= 1
        nInc = nInc + 1; continue;
    end
    % Altitude filter only for untrimmed (trimmed keeps every altitude)
    if ~strcmpi(mode, 'trimmed') && abs(row(6) - P.aero_alt_km) > 0.5
        nAlt = nAlt + 1; continue;
    end
    if row(3) <= 0
        nBad = nBad + 1;
        fprintf('  aero: row %d (M%g a%g) skipped: Fx <= 0\n', i, row(1), row(2));
        continue;
    end
    D(end+1,:) = row; %#ok<AGROW>
end
fprintf('  [%s] %d rows used | skipped(mode)=%d unfinished=%d other-alt=%d rejected=%d\n', ...
        mode, size(D,1), nSkip, nInc, nAlt, nBad);
if isempty(D)
    error('HARV:file', 'No complete %s data rows in %s.', mode, file);
end

% Dynamic pressure -> coefficients
qS = zeros(size(D,1),1);
for i = 1:size(D,1)
    k = find(abs(cond(:,1) - D(i,6)) < 0.5, 1);
    if isempty(k)
        [~, a, ~, rho] = atmos(D(i,6)*1000);
    else
        rho = cond(k,2);  a = cond(k,3);
    end
    qS(i) = 0.5*rho*(D(i,1)*a)^2 * S;
end
cA_r = kF * D(:,3) ./ qS;
cN_r = kF * D(:,4) ./ qS;
cM_r = kF * D(:,5) ./ (qS * Lref);

% Group by Mach
Ms = unique(round(D(:,1)*1000)/1000)';
if ~P.use_mach_data
    [~, k] = min(abs(Ms - P.M0));  Ms = Ms(k);
end
keep = []; al = {}; vA = {}; vN = {}; vM = {};
minAlphas = 1;   % trimmed is sparse — allow a single alpha per Mach
if strcmpi(mode, 'untrimmed'), minAlphas = 2; end
for k = 1:numel(Ms)
    idx = abs(D(:,1) - Ms(k)) < 1e-3;
    [a_u, ~, ic] = unique(D(idx,2));
    if numel(a_u) < minAlphas
        fprintf('  aero: Mach %g skipped (<%d alphas)\n', Ms(k), minAlphas);
        continue;
    end
    counts = accumarray(ic, 1);
    if any(counts > 1)
        fprintf('  aero: Mach %g duplicate alphas (averaged):\n', Ms(k));
        for jj = find(counts > 1)'
            fprintf('         alpha %g x%d\n', a_u(jj), counts(jj));
        end
    end
    keep(end+1) = Ms(k); %#ok<AGROW>
    al{end+1}   = a_u;   %#ok<AGROW>
    vA{end+1}   = accumarray(ic, cA_r(idx), [], @mean)'; %#ok<AGROW>
    vN{end+1}   = accumarray(ic, cN_r(idx), [], @mean)'; %#ok<AGROW>
    vM{end+1}   = accumarray(ic, cM_r(idx), [], @mean)'; %#ok<AGROW>
    fprintf('  aero: Mach %g  alphas = %s (%d pts)\n', Ms(k), mat2str(a_u(:)'), numel(a_u));
end
if isempty(keep)
    error('HARV:file', 'No usable Mach number for mode "%s" in %s.', mode, file);
end

% Common alpha grid (row vector so it broadcasts with nM x nA coeff matrices)
grid = unique(vertcat(al{:}));
grid = grid(:)';               % 1 x nA
nM = numel(keep);  nA = numel(grid);
A.file  = file;   A.alt_km = P.aero_alt_km;  A.mode = mode;
A.S     = S;      A.Lref   = Lref;           A.half_model = half;
A.Mach  = keep;
A.alpha = grid;
A.cA = NaN(nM,nA);  A.cN = NaN(nM,nA);  A.cM = NaN(nM,nA);
for k = 1:nM
    in = grid >= min(al{k}) & grid <= max(al{k});
    if numel(al{k}) == 1
        % Single alpha: constant coefficient at that point
        A.cA(k,in) = vA{k}(1);
        A.cN(k,in) = vN{k}(1);
        if isfinite(vM{k}(1)), A.cM(k,in) = vM{k}(1); end
    else
        A.cA(k,in) = interp1(al{k}, vA{k}, grid(in), 'linear');
        A.cN(k,in) = interp1(al{k}, vN{k}, grid(in), 'linear');
        mOK = ~isnan(vM{k});
        if nnz(mOK) >= 2
            A.cM(k,in) = interp1(al{k}(mOK), vM{k}(mOK), grid(in), 'linear', NaN);
        end
    end
end
ar   = grid * pi/180;                 % 1 x nA
A.cL = A.cN.*cos(ar) - A.cA.*sin(ar);
A.cD = A.cN.*sin(ar) + A.cA.*cos(ar);
A.LD = A.cL ./ A.cD;
A.M_ref = keep(1);

fprintf('Aero [%s]: S=%.3f m^2, Lref=%.3f m, %s, %g km\n', mode, S, Lref, ...
        ternary(half,'half-model x2','full-model'), P.aero_alt_km);
fprintf('  Mach: %s   alpha: %g -> %g deg (%d pts)\n', ...
        mat2str(keep), min(grid), max(grid), nA);
end

%%  Hard-coded trimmed aero table
%  Preferred points only (INTERPOLATED wins over raw trim at same M,α)
function A = build_trimmed_aero_hardcoded(S, Lref)
% Points: [Mach, alpha_deg, cA, cN]
pts = [
    8   3   0.00979    0.0177
    8   6   0.01432031425  0.0392413806
    5   6   0.01833000224  0.0488006553
    3  -3   0.0208    -0.0208
];

Ms   = unique(pts(:,1))';          % ascending row → we'll sort
Ms   = sort(Ms);
grid = unique(pts(:,2))';
grid = sort(grid);

nM = numel(Ms);  nA = numel(grid);
A.cA = NaN(nM, nA);
A.cN = NaN(nM, nA);
A.cM = NaN(nM, nA);

for i = 1:size(pts,1)
    im = find(Ms   == pts(i,1), 1);
    ia = find(grid == pts(i,2), 1);
    A.cA(im, ia) = pts(i,3);
    A.cN(im, ia) = pts(i,4);
end

ar = grid * pi/180;
A.cL = A.cN.*cos(ar) - A.cA.*sin(ar);
A.cD = A.cN.*sin(ar) + A.cA.*cos(ar);
A.LD = A.cL ./ A.cD;

A.file       = 'hardcoded-trimmed';
A.alt_km     = 30;
A.mode       = 'trimmed';
A.S          = S;
A.Lref       = Lref;
A.half_model = true;
A.Mach       = Ms;
A.alpha      = grid;
A.M_ref      = Ms(1);

fprintf('  [trimmed hardcoded] %d points\n', size(pts,1));
for i = 1:size(pts,1)
    fprintf('    M%g  α=%g°  cA=%.5f  cN=%.5f\n', ...
            pts(i,1), pts(i,2), pts(i,3), pts(i,4));
end
fprintf('Aero [trimmed]: S=%.3f m^2, Lref=%.3f m, hard-coded preferred points\n', S, Lref);
fprintf('  Mach: %s   alpha: %s deg\n', mat2str(Ms), mat2str(grid));
end

%%  Spreadsheet helpers
function v = num(c)
v = NaN;
if (isnumeric(c) || islogical(c)) && isscalar(c)
    v = double(c);
elseif istext(c)
    v = str2double(strrep(strtrim(char(c)), ',', ''));
end
if ~isfinite(v), v = NaN; end
end

function tf = istext(c)
tf = ischar(c) || (isstring(c) && isscalar(c) && ~ismissing(c));
end

function j = find_col(hrow, key, file)
j = find(cellfun(@(c) istext(c) && startsWith(lower(strtrim(char(c))), key), hrow), 1);
if isempty(j)
    error('HARV:file', 'Column starting with "%s" not found in %s.', key, file);
end
end

function v = value_below(C, label)
v = NaN;
[I, J] = find(cellfun(@(c) istext(c) && contains(lower(char(c)), label), C));
if isempty(I), return; end
for i = I(1)+1:min(I(1)+5, size(C,1))
    v = num(C{i,J(1)});
    if ~isnan(v), return; end
end
end

function cond = read_conditions(C)
cond = zeros(0,3);                               % [alt_km rho a]
[nR, nC] = size(C);
for i = 1:nR
    for j = 1:nC
        if ~istext(C{i,j}), continue; end
        s   = lower(strtrim(char(C{i,j})));
        tok = regexp(s, '^(\d+(\.\d+)?)\s*km', 'tokens', 'once');
        if ~isempty(tok),               alt = str2double(tok{1});
        elseif contains(s,'sea level'), alt = 0;
        else,                           continue;
        end
        rho = NaN; a = NaN; T = NaN; p = NaN;
        for ii = i+1:min(i+8, nR)
            if istext(C{ii,j}), break; end
            v = num(C{ii,j});
            if isnan(v) || j == nC || ~istext(C{ii,j+1}), continue; end
            u = lower(strtrim(char(C{ii,j+1})));
            switch u
                case {'kg/m^3','kg/m3'}, rho = v;
                case {'sos','m/s'},      a   = v;
                case 'k',                T   = v;
                case 'pa',               p   = v;
            end
        end
        if isnan(a)   && ~isnan(T),              a   = sqrt(1.4*287.053*T); end
        if isnan(rho) && ~isnan(p) && ~isnan(T), rho = p/(287.053*T);       end
        if ~isnan(rho) && ~isnan(a)
            cond(end+1,:) = [alt rho a]; %#ok<AGROW>
        end
    end
end
end

function s = ternary(c, a, b)
if c, s = a; else, s = b; end
end

%%  Aero lookup / L/D
function ae = phase_aero(alpha_deg, P)
a = max(min(alpha_deg, max(P.aero.alpha)), min(P.aero.alpha));
ae.alpha = alpha_deg*pi/180;
jx = find(P.aero.alpha == a, 1);
if ~isempty(jx)
    cA = P.aero.cA(:,jx).';  cN = P.aero.cN(:,jx).';
else
    cA = reshape(interp1(P.aero.alpha, P.aero.cA.', a, 'linear'), 1, []);
    cN = reshape(interp1(P.aero.alpha, P.aero.cN.', a, 'linear'), 1, []);
end
ok = isfinite(cA) & isfinite(cN);
if ~any(ok)
    cols = find(any(isfinite(P.aero.cA), 1));
    [~, jj] = min(abs(P.aero.alpha(cols) - a));
    j = cols(jj);
    cA = P.aero.cA(:,j).';  cN = P.aero.cN(:,j).';
    ok = isfinite(cA) & isfinite(cN);
end
ae.M  = P.aero.Mach(ok);
ae.cA = cA(ok);
ae.cN = cN(ok);
end

function [cA, cN] = mach_interp(M, ae)
Mt = ae.M;  n = numel(Mt);
if n == 1 || M <= Mt(1)
    cA = ae.cA(1);  cN = ae.cN(1);
elseif M >= Mt(n)
    cA = ae.cA(n);  cN = ae.cN(n);
else
    k = find(M < Mt, 1) - 1;
    w = (M - Mt(k))/(Mt(k+1) - Mt(k));
    cA = ae.cA(k) + w*(ae.cA(k+1) - ae.cA(k));
    cN = ae.cN(k) + w*(ae.cN(k+1) - ae.cN(k));
end
end

function ld = LoD(alpha_deg, M, P)
[cA, cN] = mach_interp(M, phase_aero(alpha_deg, P));
ar = alpha_deg*pi/180;
ld = (cN*cos(ar) - cA*sin(ar)) / (cN*sin(ar) + cA*cos(ar));
end

function s = ld_str(alpha_deg, Mlo, Mhi, P)
if Mlo == Mhi
    s = sprintf('(L/D %.2f)', LoD(alpha_deg, Mhi, P));
else
    s = sprintf('(L/D %.2f @ M%g, %.2f @ M%g)', ...
                LoD(alpha_deg,Mhi,P), Mhi, LoD(alpha_deg,Mlo,P), Mlo);
end
end

%%  Feasibility / cost / simulation
function tf = feasible(r, p, P)
tf = r.ok && all(p >= P.lb) && all(p <= P.ub) && ...
     r.peak <= P.h_max && r.mach >= P.M_min;
end

function J = cost(p, P)
bv = sum(max(0, P.lb - p) + max(0, p - P.ub));
if bv > 0, J = 1e4 + 1e3*bv; return; end
r = simulate(p, P);
if ~r.ok, J = 1e4; return; end
v1 = max(0, r.peak - (P.h_max - P.h_margin)) / P.h_margin;
v2 = max(0, (P.M_min + P.M_margin) - r.mach) / P.M_margin;
J  = -r.range + 1e3*(v1 + v2) + 1e4*(v1^2 + v2^2);
end

function r = simulate(p, P)
gam0 = p(1)*pi/180;
h_d  = p(4)*1000;
alphas_deg = [p(2) p(3) p(5)];
for k = 3:-1:1
    aero(k) = phase_aero(alphas_deg(k), P);
end

x  = [P.R_E + P.h0; 0; 0; P.V0; gam0; 0];
t0 = 0;
T = []; X = []; A = [];
r.ok = false;

for ph = 1:3
    if ph == 2 && (x(1) - P.R_E) <= h_d
        continue;
    end
    opt = odeset(P.odeopt, 'Events', @(t,x) events(t,x,P,ph,h_d));
    [t, xs, ~, ~, ie] = ode45(@(t,x) eom(t,x,aero(ph),P), ...
                              [t0 t0+3000], x, opt);
    x  = xs(end,:)';  t0 = t(end);
    if ~isempty(T)
        t = t(2:end);  xs = xs(2:end,:);
    end
    T = [T; t]; X = [X; xs]; A = [A; alphas_deg(ph)*ones(size(t))]; %#ok<AGROW>
    if isempty(ie), return; end
    ev = ie(end);
    if ev == 3 || ev == 4, return; end
    if ev == 2, break; end
    if ph == 3, return; end
end
if (X(end,1) - P.R_E) > 1, return; end

alt = X(:,1) - P.R_E;
r.ok    = true;
r.T = T;  r.X = X;  r.alpha = A;
r.alt   = alt;
r.rng   = P.R_E*acos(min(1, cos(X(:,3)).*cos(X(:,2))))/1000;
r.range = r.rng(end);
r.peak  = max(alt);
r.impact_alt = alt(end);
r.mach  = X(end,4)/P.aSL;
r.gam_end = X(end,5);
r.tf    = T(end);
end

function [value, isterminal, direction] = events(~, x, P, ph, h_d)
alt = x(1) - P.R_E;
switch ph
    case 1, e1 = x(5);
    case 2, e1 = alt - h_d;
    case 3, e1 = 1;
end
value      = [e1; alt; x(5) - P.gam_min; P.gam_max - x(5)];
isterminal = [1; 1; 1; 1];
direction  = [-1; -1; -1; -1];
end

function dx = eom(~, x, ae, P)
r = x(1); phi = x(3); V = x(4); gam = x(5); psi = x(6);
alpha = ae.alpha;
alt = max(0, r - P.R_E);
[~, a, ~, rho] = atmos(alt);
M   = V/a;
q   = 0.5*rho*V^2;
[cA, cN] = mach_interp(M, ae);
if P.CA_mach_scaling && M < P.aero.M_ref
    Ms = max(M, 1.05);
    cA = cA*sqrt(P.aero.M_ref^2 - 1)/sqrt(Ms^2 - 1);
end
CL  = cN*cos(alpha) - cA*sin(alpha);
CD  = cN*sin(alpha) + cA*cos(alpha);
L   = q*P.S*CL;
D   = q*P.S*CD;
g   = P.g0*(P.R_E/r)^2;
dx = [ V*sin(gam);
       V*cos(gam)*cos(psi)/(r*cos(phi));
       V*cos(gam)*sin(psi)/r;
      -D/P.m - g*sin(gam);
       L/(P.m*V) + (V/r - g/V)*cos(gam);
      -(V/r)*cos(gam)*cos(psi)*tan(phi) ];
end

function [T, a, Pr, rho] = atmos(h)
R = 287.053; gm = 1.4; g0 = 9.80665;
hl = [0 11000 20000 32000 47000 51000 71000 84852];
Tb = [288.15 216.65 216.65 228.65 270.65 270.65 214.65];
Lr = [-0.0065 0 0.0010 0.0028 0 -0.0028 -0.0020];
Pb = [101325 22632.1 5474.89 868.019 110.906 66.9388 3.95642];
hg  = 6356766*h/(6356766 + h);
hg  = max(0, min(84852, hg));
idx = min(7, find(hg >= hl, 1, 'last'));
dh  = hg - hl(idx);  T0 = Tb(idx);  L = Lr(idx);  P0 = Pb(idx);
if L == 0
    T  = T0;
    Pr = P0*exp(-g0*dh/(R*T0));
else
    T  = T0 + L*dh;
    Pr = P0*(T/T0)^(-g0/(L*R));
end
rho = Pr/(R*T);
a   = sqrt(gm*R*T);
end

%%  Plots
function plot_untrimmed(r, P)
% Figure 1: trajectory + AoA vs time only
figure('Name','HARV Untrimmed Optimum','Color','w','Position',[80 80 960 640]);

subplot(2,1,1);
plot(r.rng, r.alt/1e3, 'b-', 'LineWidth', 2.4); hold on;
yline(P.h_max/1e3, 'r--', '30 km ceiling', 'LineWidth', 1.3);
plot(r.rng(1), r.alt(1)/1e3, 'go', 'MarkerFaceColor','g', 'MarkerSize',9);
plot(r.rng(end), 0, 'rx', 'MarkerSize',12, 'LineWidth',2.2);
xlabel('Down-range distance (km)', 'FontWeight','bold');
ylabel('Altitude (km)', 'FontWeight','bold');
title(sprintf(['Untrimmed optimum  |  Peak %.1f km  |  Mach %.2f  |  ' ...
               'Range %.0f km'], r.peak/1e3, r.mach, r.range), ...
      'FontWeight','bold');
grid on; ylim([0 32]);
legend('Trajectory','Ceiling','Launch','Impact','Location','northeast');
set(gca,'FontSize',11);

subplot(2,1,2);
plot(r.T, r.alpha, 'b-', 'LineWidth', 2.2); hold on;
yline(r.p(2), 'r--', sprintf('Climb \\alpha = %.1f°', r.p(2)), ...
      'LineWidth',1.2, 'LabelHorizontalAlignment','left');
yline(r.p(3), 'g--', sprintf('Glide \\alpha = %.1f°', r.p(3)), ...
      'LineWidth',1.2, 'LabelHorizontalAlignment','center');
yline(r.p(5), 'm--', sprintf('Dive \\alpha = %.1f°',  r.p(5)), ...
      'LineWidth',1.2, 'LabelHorizontalAlignment','right');
xlabel('Time (s)', 'FontWeight','bold');
ylabel('Angle of attack \alpha (deg)', 'FontWeight','bold');
title('Angle of attack vs time', 'FontWeight','bold');
grid on; set(gca,'FontSize',11);
end

function plot_comparison(ru, Pu, rt, Pt, trim_label)
if nargin < 5, trim_label = 'Trimmed'; end
% Figure 2: both trajectories + L/D curves
figure('Name','HARV Untrimmed vs Trimmed','Color','w','Position',[120 60 1000 680]);

% --- trajectories ---
subplot(2,1,1);
plot(ru.rng, ru.alt/1e3, 'b-',  'LineWidth', 2.4); hold on;
plot(rt.rng, rt.alt/1e3, 'r--', 'LineWidth', 2.2);
yline(Pu.h_max/1e3, 'k:', '30 km', 'LineWidth', 1.2);
plot(ru.rng(1), ru.alt(1)/1e3, 'go', 'MarkerFaceColor','g', 'MarkerSize',8);
plot(ru.rng(end), 0, 'bx', 'MarkerSize',11, 'LineWidth',2);
if isfield(rt,'rng') && ~isempty(rt.rng)
    plot(rt.rng(end), 0, 'rx', 'MarkerSize',11, 'LineWidth',2);
end
xlabel('Down-range distance (km)', 'FontWeight','bold');
ylabel('Altitude (km)', 'FontWeight','bold');
title(sprintf('Trajectories  |  Untrimmed %.0f km  vs  %s %.0f km', ...
              ru.range, trim_label, rt.range), 'FontWeight','bold');
legend(sprintf('Untrimmed (%.0f km)', ru.range), ...
       sprintf('%s (%.0f km)', trim_label, rt.range), ...
       'Ceiling', 'Launch', 'Location','northeast');
grid on; ylim([0 32]); set(gca,'FontSize',11);

% --- L/D vs alpha from both aero tables ---
subplot(2,1,2);
plot_LD_curves(Pu, Pt, ru, rt);
end

function plot_comparison_LD_only(Pu, Pt)
% Fallback: only L/D curves when no trimmed trajectory is available
figure('Name','HARV Untrimmed vs Trimmed (L/D)','Color','w','Position',[120 60 900 420]);
plot_LD_curves(Pu, Pt, [], []);
end

function plot_LD_curves(Pu, Pt, ru, rt)
hold on;
Au = Pu.aero;  At = Pt.aero;
clr_u = lines(max(numel(Au.Mach),1));
clr_t = lines(max(numel(At.Mach),1));

hu = gobjects(0);  ht = gobjects(0);
lab_u = {};        lab_t = {};
for k = 1:numel(Au.Mach)
    hu(end+1) = plot(Au.alpha, Au.LD(k,:), 'o-', ...
        'Color', clr_u(k,:), 'LineWidth', 1.6, 'MarkerSize', 5); %#ok<AGROW>
    lab_u{end+1} = sprintf('Untrim M%g', Au.Mach(k)); %#ok<AGROW>
end
for k = 1:numel(At.Mach)
    ht(end+1) = plot(At.alpha, At.LD(k,:), 's--', ...
        'Color', clr_t(k,:), 'LineWidth', 1.6, 'MarkerSize', 6); %#ok<AGROW>
    lab_t{end+1} = sprintf('Trim M%g', At.Mach(k)); %#ok<AGROW>
end

% Mark climb / glide alphas when trajectory results are available
if ~isempty(ru) && isfield(ru,'p')
    plot(ru.p(2), LoD(ru.p(2), Au.Mach(end), Pu), 'b^', ...
         'MarkerFaceColor','b', 'MarkerSize',9);
    plot(ru.p(3), LoD(ru.p(3), Au.Mach(end), Pu), 'bv', ...
         'MarkerFaceColor','b', 'MarkerSize',9);
end
if ~isempty(rt) && isfield(rt,'p')
    plot(rt.p(2), LoD(rt.p(2), At.Mach(end), Pt), 'r^', ...
         'MarkerFaceColor','r', 'MarkerSize',9);
    plot(rt.p(3), LoD(rt.p(3), At.Mach(end), Pt), 'rv', ...
         'MarkerFaceColor','r', 'MarkerSize',9);
end

xlabel('Angle of attack (deg)', 'FontWeight','bold');
ylabel('L/D', 'FontWeight','bold');
title('Lift-to-drag ratio (aero database)', 'FontWeight','bold');
if ~isempty(hu) || ~isempty(ht)
    legend([hu ht], [lab_u lab_t], 'Location','best', 'NumColumns', 2);
end
grid on; set(gca,'FontSize',11);
end
