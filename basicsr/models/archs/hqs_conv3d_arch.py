# basicsr/models/archs/hqs_conv3d_arch.py
# 简洁版 HQS 展开：数据项(2D) + 空间先验(2D) + 时序先验(3D-Conv)
# 输入:  B, S, 3, H, W   （S = n_sequence，建议奇数）
# 输出:  B, 3, H, W      （中心帧）
import torch
import torch.nn as nn

# ----------------- 小工具 -----------------
def conv2(cin, cout, k=3, s=1, p=1, act=True):
    layers = [nn.Conv2d(cin, cout, k, s, p, bias=True)]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)

def conv3d(cin, cout, kt=3, ks=3, act=True):
    layers = [nn.Conv3d(cin, cout,
                        kernel_size=(kt, ks, ks),
                        stride=1,
                        padding=(kt // 2, ks // 2, ks // 2),
                        bias=True)]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)

# ----------------- 数据项：2D 残差 6->3 -----------------
class DataFidelity2D(nn.Module):
    def __init__(self, feat=48, depth=3):
        super().__init__()
        seq = [conv2(6, feat)]
        for _ in range(max(0, depth - 2)):
            seq.append(conv2(feat, feat))
        seq.append(nn.Conv2d(feat, 3, 3, 1, 1, bias=True))
        self.net = nn.Sequential(*seq)

    def forward(self, xk, y0):
        # 拼接 [x_k, y0] -> 残差 r；更新 x_{k+1/3} = x_k - τ * r 在 stage 里做
        return self.net(torch.cat([xk, y0], dim=1))

# ----------------- 空间先验：2D 残差 3->3 -----------------
class SpatialPrior2D(nn.Module):
    def __init__(self, feat=48, depth=3):
        super().__init__()
        seq = [conv2(3, feat)]
        for _ in range(max(0, depth - 2)):
            seq.append(conv2(feat, feat))
        seq.append(nn.Conv2d(feat, 3, 3, 1, 1, bias=True))
        self.net = nn.Sequential(*seq)

    def forward(self, x):
        return x + self.net(x)

# ----------------- 时序先验：3D 残差 (B,S,3,H,W) -> 中心帧 3 通道 -----------------
class TemporalPrior3D(nn.Module):
    def __init__(self, feat=32, depth=3, kt=3, ks=3):
        super().__init__()
        seq = [conv3d(3, feat, kt, ks)]
        for _ in range(max(0, depth - 2)):
            seq.append(conv3d(feat, feat, kt, ks))
        seq.append(nn.Conv3d(feat, 3,
                             kernel_size=(kt, ks, ks),
                             stride=1,
                             padding=(kt // 2, ks // 2, ks // 2),
                             bias=True))
        self.net = nn.Sequential(*seq)

    def forward(self, seq5, x_center):
        """
        seq5:    B,S,3,H,W
        x_center B,3,H,W
        """
        # Conv3d 期望通道在前，这里转成 B,3,S,H,W
        x = seq5.permute(0, 2, 1, 3, 4).contiguous()
        y = self.net(x)  # B,3,S,H,W
        c = y.shape[2] // 2
        y_center = y[:, :, c, :, :]  # B,3,H,W
        return x_center + y_center

# ----------------- 单个展开阶段 -----------------
class UnrolledStage(nn.Module):
    def __init__(self,
                 spa_feat=48, spa_depth=3,
                 data_feat=None, data_depth=3,
                 tem_feat=32, tem_depth=3,
                 use_temporal=True):
        super().__init__()
        if data_feat is None:
            data_feat = spa_feat
        self.use_temporal = use_temporal

        self.data_net = DataFidelity2D(feat=data_feat, depth=data_depth)
        self.spa = SpatialPrior2D(feat=spa_feat, depth=spa_depth)
        self.tem = TemporalPrior3D(feat=tem_feat, depth=tem_depth, kt=3, ks=3)

        # 注意：用 shape=[1] 的可学习参数，避免 AdamW 在 0-dim tensor 上的广播问题
        self.tau   = nn.Parameter(torch.tensor([0.1], dtype=torch.float32))
        self.lmb_s = nn.Parameter(torch.tensor([0.1], dtype=torch.float32))
        self.lmb_t = nn.Parameter(torch.tensor([0.1], dtype=torch.float32))

    def forward(self, xk, y0, seq_s, enable_temporal: bool):
        """
        xk:    B,3,H,W     （当前估计）
        y0:    B,3,H,W     （中心观测）
        seq_s: B,S,3,H,W   （整段序列）
        """
        # 1) 数据项
        g = self.data_net(xk, y0)
        tau   = self.tau.view(1, 1, 1, 1)
        lmb_s = self.lmb_s.view(1, 1, 1, 1)
        lmb_t = self.lmb_t.view(1, 1, 1, 1)

        x_mid = xk - tau * g

        # 2) 先验
        x_s = self.spa(x_mid)
        if enable_temporal and self.use_temporal and (seq_s is not None):
            x_t = self.tem(seq_s, x_mid)
        else:
            x_t = x_mid

        # 3) 融合
        x_next = x_mid + lmb_s * (x_s - x_mid)
        if enable_temporal:
            x_next = x_next + lmb_t * (x_t - x_mid)
        return x_next, x_s, x_t

# ----------------- 顶层网络：K 次展开，吃整段 S 帧，出中心帧 -----------------
class HQSConvDerain(nn.Module):
    def __init__(self,
                 n_sequence=5, K=6, stage=2,          # stage: 1 只训练 data+spa；2 训练全部
                 spa_feat=48, spa_depth=3,
                 data_feat=48, data_depth=3,
                 tem_feat=32, tem_depth=3):
        super().__init__()
        assert n_sequence % 2 == 1, "n_sequence 建议为奇数，方便取中心帧"
        self.S = n_sequence
        self.K = K
        self.stage = int(stage)

        self.stages = nn.ModuleList([
            UnrolledStage(spa_feat=spa_feat, spa_depth=spa_depth,
                          data_feat=data_feat, data_depth=data_depth,
                          tem_feat=tem_feat, tem_depth=tem_depth,
                          use_temporal=True)
            for _ in range(K)
        ])

        # Stage-1: 冻结时序先验与其融合系数
        if self.stage == 1:
            for m in self.stages:
                for p in m.tem.parameters():
                    p.requires_grad = False
                m.lmb_t.requires_grad = False

    def forward(self, inputs):
        """
        inputs: B,S,3,H,W  (S = n_sequence)
        return: B,3,H,W    (中心帧输出)
        """
        assert inputs.dim() == 5, f"期望输入维度 (B,S,3,H,W)，但得到 {inputs.shape}"
        B, S, C, H, W = inputs.shape
        assert S == self.S, f"n_sequence={self.S}，但得到 S={S}"
        y0 = inputs[:, S // 2]  # 中心观测
        xk = y0

        enable_temporal = (self.stage == 2)
        for stg in self.stages:
            xk, _, _ = stg(xk, y0, inputs, enable_temporal)
        return xk

# 供 BasicSR 调用的工厂函数
def make_model(opt):
    """
    opt: dict-like（从 YAML 解析）
    支持两套命名：xxx_feat/xxx_dim、xxx_depth
    """
    n_seq    = int(opt.get('n_sequence', 5))
    stage    = int(opt.get('stage', 2))
    K        = int(opt.get('K', 6))

    spa_feat = int(opt.get('spa_feat',  opt.get('spa_dim', 48)))
    spa_dep  = int(opt.get('spa_depth', 3))
    data_ft  = int(opt.get('data_feat', opt.get('data_dim', spa_feat)))
    data_dep = int(opt.get('data_depth', 3))
    tem_feat = int(opt.get('tem_feat',  opt.get('tem_dim', 32)))
    tem_dep  = int(opt.get('tem_depth', 3))

    return HQSConvDerain(
        n_sequence=n_seq, K=K, stage=stage,
        spa_feat=spa_feat, spa_depth=spa_dep,
        data_feat=data_ft, data_depth=data_dep,
        tem_feat=tem_feat, tem_depth=tem_dep
    )
