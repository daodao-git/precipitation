
function [kapparain]=RainExtincCoef4(Rr,f, t)

lmda = 0.3 ./ f; % wavelength in m

x_max = 2*pi ./ lmda *0.01; %maximum water droplet size 
x_min = 2*pi ./ lmda *1.0e-6;
[epsr epsi] = RelDielConst_PureWater2(t,f); %calculate permittivity of water
eps = epsr -1i* epsi;

int_tol = 1.0e-2; % set tolerance for the Quad integration function

kapparain = quad(@(x) calcTermE(x, f, eps, Rr), x_min, x_max, int_tol);

kapparain = kapparain .* lmda.^3/8/ pi^2; % in Np/m

kapparain = kapparain * 4.3429*1000; % in dB/km

end

function [y] = calcTermE(x, f,eps, Rr)

np = length(x);

lmda = 0.3 ./f; %wavelength in meters
rad = x *lmda /(2*pi);

ext_mie= zeros(1, np); p_dist = ext_mie;

%%%%% M-P distribution
% No = 8.0e6; 
% b = 4100 * Rr^(-0.21);
% %%%%% Joss J-W（大雨） Distribution
% No = 7.0e6; 
% b = 4100 * Rr^(-0.21);
%%%%%% J-D(毛毛雨） distribution
No = 30.0e6;
b = 5700 * Rr^(-0.21);
%%%%%% J-T(雷雨） distribution
% No = 1.40e6;
% b = 3000 * Rr^(-0.21);

for n = 1: np
   [Es(n) Ea(n) Ee(n) Eb eta_s_r eta_a_r eta_e_r eta_b_r] = ...
    Mie_Rayleigh_ScatteringOfSpheres2(rad(n), f, eps, 1); 
    p_dist(n) = No .*exp(-b*2*rad(n)); %marchall palmer's function, normalized and scales!   
end

y = x.^2 .*p_dist .* Ee;
    
end
