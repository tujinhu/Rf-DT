import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


class LearnableEvolutionGuide(nn.Module):
    def __init__(self, feature_dim, node_num, num_prototypes=1):
        super().__init__()
        self.feature_dim = feature_dim
        self.node_num = node_num
        self.num_prototypes = num_prototypes  # 多个原型缓存
        
        # 1. 特征空间对齐网络
        self.feature_align = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, feature_dim),
            nn.Tanh()
        )
        
        # 2. 图差异编码器
        self.graph_diff_encoder = nn.Sequential(
            nn.Linear(node_num, 128),
            nn.ReLU(),
            nn.Linear(128, feature_dim)
        )
        
        # 3. 融合引导网络
        self.guide_network = nn.Sequential(
            nn.Linear(feature_dim * 3, 256),
            nn.ReLU(),
            nn.Linear(256, feature_dim),
            nn.Tanh()
        )

        # 4. 存储多个x_target的时序特征原型 [num_prototypes, N, F]
        self.target_prototypes = nn.ParameterList([
            nn.Parameter(torch.zeros(8, node_num, feature_dim))
            for _ in range(num_prototypes)
        ])
        self.prototype_lr = nn.Parameter(torch.tensor(0.85))
        
        # 5. 原型选择注意力网络
        self.attention_net = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(),
            nn.Linear(64, num_prototypes),
            nn.Softmax(dim=1)
        )
        
        # 6. 记录每个原型的使用频率（用于替换策略）
        self.prototype_usage = torch.zeros(num_prototypes)

    def forward(self, h, A_graph, x_target=None, A_graph_real=None, is_training=True):
        B, N, F = h.shape
        
        # 图差异编码
        if is_training and x_target is not None and A_graph_real is not None:
            graph_diff = (A_graph_real - A_graph).view(B*N, -1)
            diff_encoding = self.graph_diff_encoder(graph_diff).view(B, N, F)
        else:
            graph_symmetry = (A_graph - A_graph.transpose(1, 2)).view(B*N, -1)
            diff_encoding = self.graph_diff_encoder(graph_symmetry).view(B, N, F)
        
        # 特征空间对齐
        aligned_h = self.feature_align(h)
        
        if x_target is not None:
            # 训练阶段：更新原型
            self._update_target_prototypes(x_target)

        # 计算每个原型的注意力权重
        h_mean = aligned_h.mean(dim=1)  # [B, F]
        attention_weights = self.attention_net(h_mean)  # [B, num_prototypes]
        
        # 加权融合多个原型
        weighted_prototype = torch.zeros(B, N, F, device=h.device)
        for i in range(self.num_prototypes):
            weighted_prototype += attention_weights[:, i].unsqueeze(1).unsqueeze(2) * self.target_prototypes[i]
        
        # 融合引导
        guide_input = torch.cat([aligned_h, weighted_prototype, diff_encoding], dim=2)
        guide_factor = self.guide_network(guide_input)
        
        # 应用引导
        h_guided = h + guide_factor * (weighted_prototype - h)
            
        return h_guided
        
    def _update_target_prototypes(self, x_target):
        """更新多个原型缓存，避免原地操作"""
        B, N, F_in = x_target.shape
        x_target_mean = x_target
        
        # 计算当前批次与各原型的相似度
        similarities = []
        for i in range(self.num_prototypes):
            sim = F.cosine_similarity(
                x_target_mean.view(1, -1), 
                self.target_prototypes[i].view(1, -1), 
                dim=1
            )
            similarities.append(sim)
        similarities = torch.cat(similarities)  # [num_prototypes]
        
        # 选择最不相似的原型进行更新
        _, min_idx = torch.min(similarities, dim=0)
        
        # 非原地更新选定的原型
        updated_prototype = (1 - self.prototype_lr) * self.target_prototypes[min_idx] + \
                           self.prototype_lr * x_target_mean
        
        # 使用detach()创建新的Parameter，保持梯度路径
        self.target_prototypes[min_idx] = nn.Parameter(updated_prototype.detach())

class TCN(nn.Module):
    def __init__(self, in_channels, out_channels=None, conv_kernel=3, 
                 num_layers=2, dilation_base=3, dropout=0.1):
        super().__init__()
        # 如果未指定输出通道，默认与输入通道对齐
        out_channels = out_channels if out_channels is not None else in_channels
        self.layers = nn.ModuleList()
        
        for i in range(num_layers):
            #  dilation 指数增长（dilation_base^i），扩大感受野
            dilation = dilation_base ** i  
            self.layers.append(
                nn.Sequential(
                    # 因果卷积：padding = (kernel_size - 1) * dilation（保证序列长度不变，且不泄漏未来）
                    nn.Conv1d(
                        in_channels=in_channels if i == 0 else out_channels,
                        out_channels=out_channels,
                        kernel_size=conv_kernel,
                        padding=(conv_kernel - 1) * dilation,  
                        dilation=dilation,
                        groups=1
                    ),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                )
            )
        
        self.proj = nn.Linear(out_channels, out_channels)

    def forward(self, x):
        # x: [B, N, F] → 转置为 [B, F, N] 适配 Conv1d 输入格式
        x_conv = x
        
        for layer in self.layers:
            # 因果卷积后，裁剪掉因 padding 引入的“未来”部分（如果 dilation 导致 padding 超过需求）
            # 公式：实际有效长度 = N + 2*padding - dilation*(kernel_size-1)
            # 为严格因果，保持输出长度 = N，需裁剪
            out = layer(x_conv)
            # 裁剪到原始序列长度 N（去掉 padding 带来的多余部分）
            out = out[..., :x_conv.size(2)]  
            x_conv = out
        
        x_out = x_conv.transpose(1, 2)  # [B, N, out_channels]
        x_out = self.proj(x_out)
        x_out = x_out.transpose(1, 2)  # [B, out_channels, N]
        return x_out

class AttentionGraphEvolution(nn.Module):
    def __init__(self, node_feature, hidden_dim, node_num):
        super().__init__()
        self.N = node_num
        self.temporal_encoder = TCN(node_feature, hidden_dim)  # 时序编码
        self.edge_attention = nn.MultiheadAttention(hidden_dim, num_heads=2, batch_first=True)
        
        self.graph_generator = nn.Sequential(
            spectral_norm(nn.Conv1d(hidden_dim, hidden_dim//2, kernel_size=3, padding=1)),
            nn.ReLU(),
            spectral_norm(nn.Conv1d(hidden_dim//2, self.N, kernel_size=3, padding=1))
        )

        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.beta = nn.Parameter(torch.tensor(0.5))
    
    def forward(self, h, prior_graph=None, mask=None):
        temporal_emb = self.temporal_encoder(h.permute(0, 2, 1)) # [B, node_feature, node_num] → [B, hidden_dim, node_num]
        temporal_emb = temporal_emb.permute(0, 2, 1) # [B, node_num, hidden_dim]
        
        # 边注意力：学习节点间的关联重要性
        attn_output, _ = self.edge_attention(temporal_emb, temporal_emb, temporal_emb) # [B, node_num, hidden_dim]
        
        # 生成邻接矩阵
        graph_logits = self.graph_generator(attn_output.permute(0, 2, 1)) # [B, hidden_dim, node_num] → [B, node_num, node_num]

        # 应用mask
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(0)
            graph_logits = graph_logits * mask
        
        # 融合先验图
        if prior_graph is not None:
            return self.alpha * prior_graph + (1 - self.beta) * graph_logits

        return graph_logits  

class GraphEvolutionModule(nn.Module):
    """图演化模块，基于时序特征生成动态图结构"""
    def __init__(self, node_feature, hidden_dim=64, node_num=10):
        super().__init__()
        self.N = node_num

        self.temporal_encoder = TCN(
            in_channels=node_feature,
            out_channels=hidden_dim,
            conv_kernel=3,
            num_layers=3,
            dilation_base=3
        )
        
        self.graph_generator = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim//2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden_dim//2, self.N, kernel_size=3, padding=1)
        )
        
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.beta = nn.Parameter(torch.tensor(0.5))
    
    def forward(self, h, prior_graph=None, mask=None):
        """
        h: 输入特征 [B, node_num, node_feature]
        prior_graph: 先验图 [B, N, N]
        """
        graph = self.temporal_encoder(h.permute(0, 2, 1)) # [B, node_feature, node_num] → [B, hidden_dim, node_num]
        graph = self.graph_generator(graph) # 图生成 [B, hidden_dim, node_num] → [B, node_num, node_num]
        # graph = torch.sigmoid(graph)
        
        # 应用mask
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(0)
            graph = graph * mask
        
        # 融合先验图
        if prior_graph is not None:
            return self.alpha * prior_graph + (1 - self.beta) * graph
        
        return graph

class GraphPropagationLayer(nn.Module):
    def __init__(self, in_feats, out_feats, node_dim):
        super().__init__()
        self.W_graph = nn.Linear(in_feats, out_feats)
        self.W_input = nn.Linear(in_feats, out_feats)
        # 注意力机制：融合图特征和输入特征
        self.attn = nn.MultiheadAttention(out_feats, num_heads=4, batch_first=True)
    
    def forward(self, h, A_local):
        # return torch.matmul(A_local, self.W_graph(h))
        # 图传播特征
        h_graph = torch.matmul(A_local, self.W_graph(h))
        # 输入特征
        h_input = self.W_input(h)
        # 注意力融合
        h_fused, _ = self.attn(h_graph, h_input, h_input)
        return h_fused + h_input 
        
class LinerPredictor(nn.Module):
    """线性预测器，输出最后时间步的预测值"""
    def __init__(self, node_feature, hidden_dim=64, out_dim=3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=node_feature,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )
    
    def forward(self, h_seq):
        out, _ = self.lstm(h_seq)
        return self.fc(out)

class FullGraphModel(nn.Module):
    def __init__(self, node_feature, graph_evolution, gnn_decoder, predictor):
        super().__init__()
        self.norm = nn.LayerNorm(node_feature)
        self.graph_evolution = graph_evolution
        self.gnn_decoder = gnn_decoder
        self.predictor = predictor
        
        # 噪声注入与演化引导
        self.evolution_guide = LearnableEvolutionGuide(feature_dim=node_feature, node_num=15)
        
        self.lambda_dict = {
            'fit': 1.0,
            'wdist': 1.0,
            'graph': 1.0,
            'dwt': 1.0
        }

        self._lambda = nn.Parameter(torch.tensor(0.5))
    
    def forward(self, h, x_target=None, h_prior_mask=None, x_prior_mask=None, mode='train'):
        B, W, F_in = h.size()
        loss_dict = {'Loss': 0.0, 'L_fit': 0.0, 'L_wdist': 0.0, 'L_graph': 0.0, 'L_dwt': 0.0}
        
        # 图演化
        A_graph = self.graph_evolution(h, prior_graph=x_prior_mask.to(h.device)) if x_prior_mask is not None else self.graph_evolution(h)
        A_graph_real = None
        A_prior = torch.ones(A_graph.shape[0], A_graph.shape[1], A_graph.shape[2]).to(A_graph.device)
        if x_target is not None:
            A_graph_real = self.graph_evolution(x_target, mask=x_prior_mask.to(h.device)) if x_prior_mask is not None else self.graph_evolution(x_target)
            # A_graph_real = x_prior_mask.to(h.device)
    
            Err = h - x_target
            E_list = Err.mT
            A_prior = build_statistical_prior(E_list)

        # 2. 可学习的演化引导（推理阶段也能使用）
        h_guided = self.evolution_guide(
            h, 
            x_target=x_target, 
            A_graph=A_graph, 
            A_graph_real=A_graph_real,
            is_training=(mode == 'train')
        )

        A_graph = (1 - self._lambda) * A_graph + self._lambda * A_prior

        # 图传播
        h_decoder = self.gnn_decoder(h_guided, A_graph) # self.gnn_decoder(h, A_graph) self.deconstract(A_graph)
        h_decoder_real = None
        if x_target is not None:
            h_decoder_real = self.gnn_decoder(x_target, A_graph_real) # self.gnn_decoder(x_target, A_graph_real) self.deconstract(A_graph_real)
        
        # 预测
        pred_virt = self.predictor(h_decoder) # self.predictor(A_graph) h_decoder
        pred_real = None
        if x_target is not None:
            pred_real = self.predictor(h_decoder_real) # self.predictor(A_graph_real)

        if mode == 'infer':
            return pred_virt, loss_dict, A_graph

        if x_target is not None:
            L_fit = F.mse_loss(pred_virt, x_target)
            L_wdist = torch.tensor(0.0) # self.wasserstein_loss(pred_virt, x_target)  # self.mmd_loss(pred_real, x_target) 
            L_graph = torch.tensor(0.0) # F.mse_loss(A_graph, A_graph_real)
            L_dwt = torch.tensor(0.0)
            
            Loss = (self.lambda_dict['fit'] * L_fit +
                    self.lambda_dict['wdist'] * L_wdist +
                    self.lambda_dict['graph'] * L_graph +
                    self.lambda_dict['dwt'] * L_dwt)
            
            if mode == 'train':
                Loss.backward()
            
            loss_dict['Loss'] = Loss.item()
            loss_dict['L_fit'] = L_fit.item()
            loss_dict['L_wdist'] = L_wdist.item()
            loss_dict['L_graph'] = L_graph.item()
            loss_dict['L_dwt'] = L_dwt.item()
        
        return pred_virt, loss_dict, A_graph

def build_statistical_prior(E_list, sigma=0.5):
        """
        输入：
            E_list: List of [9, W] 的误差矩阵，每个为一个任务的真实误差标签
            sigma: 高斯核带宽
        输出：
            A_stat: [W, W]，统计共振先验图
        """
        K = len(E_list)
        W = E_list[0].shape[1]
        B = E_list.shape[0]
        C_accum = torch.zeros(B, W, W).to(E_list[0].device)

        for b in range(B):
            for E in E_list[b]: # [9, W] 
                E_norm = E / (torch.norm(E, dim=0, keepdim=True) + 1e-6)
                C = torch.matmul(E_norm.T, E_norm)  # [W, W]
                C_accum[b] += C

        A_stat = C_accum / K
        A_stat = torch.exp(-((1 - A_stat)**2) / (2 * sigma**2))
        return A_stat



    
