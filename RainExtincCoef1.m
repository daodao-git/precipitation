

function [kapparain]=RainExtincCoef1(Rr,f, t)

t = 27; % temperature in ^oC
lmda = 0.3 ./ f; % wavelength in m

x_max = 2*pi ./ lmda *0.01; %maximum water droplet size 厘米
x_min = 2*pi ./ lmda *1.0e-6;%min 微米
[epsr epsi] = RelDielConst_PureWater1(t,f); %calculate permittivity of water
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

No = 8.0e6; %M-P 雨滴尺寸分布模型
b = 4100 * Rr^(-0.21); %M-P 雨滴尺寸分布模型

for n = 1: np
   [Es Ea ext_mie(n) Eb] = ...
    Mie_Rayleigh_ScatteringOfSpheres1(rad(n), f, eps, 1); 
    p_dist(n) = No .*exp(-b*2*rad(n)); %marchall palmer's function, normalized and scales!    
end

y = x.^2 .*p_dist .* ext_mie;
    
end
