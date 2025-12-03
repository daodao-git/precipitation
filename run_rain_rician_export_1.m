%% ================== Rain + Rician Power Simulation → 多个 Excel ==================
clc; clear;

%% --------------------- 用户参数（按需修改） ---------------------
L_m      = 41.5;          % 雨区长度 (米)
f_GHz    = 229;           % 频率 (GHz) —— 支持 120/140/220/225/229
Pt_dBm   = 20;            % 发射功率 (dBm)
T_C      = 27;            % 温度 (°C) —— 供 RainExtincCoef4 使用
dt_s     = 0.05;          % 采样间隔 (秒)
dur_s    = 300;           % 总时长 (秒)
fD_Hz    = 0;             % 最大多普勒 (Hz)，=0 表示 i.i.d.
rng(2025);                % 随机种子（整批一次即可）

% === 输出目录（自动创建）===
out_dir  = 'C:\Users\cwz\Desktop\降雨仿真数据syh\功率生成\229GHz';
if ~exist(out_dir,'dir'), mkdir(out_dir); end

% === 雨强范围设置 ===
R_list = 1:0.5:100;      % 从 1 到 100，步长 0.5

%% --------------------- 自动派生参数（与 R 无关部分） ---------------------
N  = floor(dur_s/dt_s);                 % 样本点数
t0 = datetime('now');                   % 起始时间戳（本次批量统一）
t  = t0 + seconds( (0:N-1).*dt_s );     % 时间戳列

%% ================== 遍历所有雨强，逐个生成 Excel ==================
for iR = 1:numel(R_list)
    R_mmph = R_list(iR);

    % 当前 R 对应的输出文件名
    out_xlsx = fullfile(out_dir, ...
        sprintf('rain_rician_%gGHz_R%g_L%gm_%ds.xlsx', ...
                f_GHz, R_mmph, L_m, round(dur_s)));

    fprintf('\n[RUN] (%d/%d) f=%.0f GHz, R=%.1f mm/h → 输出: %s\n', ...
        iR, numel(R_list), f_GHz, R_mmph, out_xlsx);

    %% -------- 1) 大尺度：J-D 雨衰 → 平均功率 --------
    % 雨滴谱影响雨衰
    % A_MP_dB = RainExtincCoef1(R_mmph, f_GHz, T_C) * (L_m/1000);  % M-P模型
    % A_JW_dB = RainExtincCoef2(R_mmph, f_GHz, T_C) * (L_m/1000);  % J-W模型
    % A_Joss_dB = RainExtincCoef3(R_mmph, f_GHz, T_C) * (L_m/1000);  % Joss模型
    % A_JT_dB = RainExtincCoef5(R_mmph, f_GHz, T_C) * (L_m/1000);  % J-T模型
    A_JD_dB = RainExtincCoef4(R_mmph, f_GHz, T_C) * (L_m/1000);  % 总雨衰 dB
    Pbar_W  = 10.^((Pt_dBm - A_JD_dB - 30)/10);                  % 平均接收功率 (W)

    %% -------- 2) K 因子：K(R,f) 线性关系 --------
    KdB  = KdB_from_R_f(R_mmph, f_GHz);
    Klin = 10.^(KdB/10);
    fprintf('[INFO] f=%.0f GHz, R=%.3f mm/h → K = %.3f (%.2f dB)\n', ...
        f_GHz, R_mmph, Klin, KdB);

    %% -------- 3) 小尺度：生成 Rician 过程 --------
    h = rician_h_series(N, dt_s, Klin, fD_Hz);

    %% -------- 4) 合成瞬时接收功率 & 导出 --------
    P_W   = Pbar_W .* abs(h).^2;        % 线性域乘法
    P_dBm = 10*log10(P_W) + 30;         % dBm

    % 数据表（主表）
    T = table(t(:), P_dBm(:), 'VariableNames', {'timestamp','Prx_dBm'});

    % 记录随机数状态，便于复现
    s = rng;  % 当前随机状态（包含 Seed/Type）

    % 元信息（次表）
    Meta = table( ...
        string({'f_GHz';'R_mmph';'L_m';'Pt_dBm';'Temp_C';'A_JD_dB';'K_dB'; ...
                'dt_s';'dur_s';'N';'fD_Hz';'rng_seed';'rng_type';'output_path'}), ...
        [f_GHz; R_mmph; L_m; Pt_dBm; T_C; A_JD_dB; KdB; ...
         dt_s; dur_s; N; fD_Hz; s.Seed; string(s.Type); string(out_xlsx)], ...
        'VariableNames', {'key','value'});

    % 导出 Excel（目标文件夹）
    writetable(T,    out_xlsx, 'Sheet','data');
    writetable(Meta, out_xlsx, 'Sheet','meta');

    fprintf('[DONE] 已导出：%s\n', out_xlsx);
end

fprintf('\n[ALL DONE] 共完成 %d 个雨强的模拟与导出。\n', numel(R_list));

%% ===================== 本地函数 =====================
function KdB = KdB_from_R_f(R, fGHz)
    params = struct();
    params.f  = [120,    140,     220,     225,     229];
    params.K0 = [52.209, 50.483,  52.557,  52.152,  50.331];
    params.a  = [0.6188, 0.2150,  0.3796,  0.4468,  0.2765];
    idx = find(abs(params.f - fGHz) < 1e-6, 1);
    if isempty(idx)
        error('不支持的频点 %.3f GHz。当前仅支持：%s', fGHz, mat2str(params.f));
    end
    KdB = params.K0(idx) - params.a(idx)*R;
end

function h = rician_h_series(N, dt_s, K_lin, fD_Hz)
    mu  = sqrt(K_lin/(K_lin+1));         % LOS
    sig = sqrt(1/(2*(K_lin+1)));         % NLOS 每维 STD
    if isempty(fD_Hz) || fD_Hz<=0
        g = (randn(N,1) + 1j*randn(N,1))/sqrt(2);  % i.i.d. CN(0,1)
        g = g / sqrt(mean(abs(g).^2));
    else
        M = 32; n = (0:N-1).';
        alpha = 2*pi*rand(M,1); phi = 2*pi*rand(M,1);
        g = zeros(N,1);
        for m = 1:M
            g = g + exp(1j*(2*pi*fD_Hz*cos(alpha(m)).*(n*dt_s) + phi(m)));
        end
        g = g/sqrt(M);
        g = g / sqrt(mean(abs(g).^2));
    end
    phi0 = 2*pi*rand;
    h = mu*exp(1j*phi0) + sqrt(2)*sig*g; % 保 E{|h|^2}≈1
end
