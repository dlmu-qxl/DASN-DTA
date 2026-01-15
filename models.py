import torch
import torch.nn as nn
from networkx import single_source_bellman_ford_path_length
from torch.nn.functional import selu_

from torch_geometric.nn import DenseGCNConv, GCNConv, global_mean_pool as gep
from torch_geometric.utils import dropout_adj

import numpy as np
import torch.nn.functional as F


class GCNBlock(nn.Module):
    def __init__(self, gcn_layers_dim, dropout_rate=0., relu_layers_index=[], dropout_layers_index=[]):
        super(GCNBlock, self).__init__()

        self.conv_layers = nn.ModuleList()
        for i in range(len(gcn_layers_dim) - 1):
            conv_layer = GCNConv(gcn_layers_dim[i], gcn_layers_dim[i + 1])
            self.conv_layers.append(conv_layer)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.relu_layers_index = relu_layers_index
        self.dropout_layers_index = dropout_layers_index

    def forward(self, x, edge_index, edge_weight, batch):
        output = x
        embeddings = []
        for conv_layer_index in range(len(self.conv_layers)):
            output = self.conv_layers[conv_layer_index](output, edge_index, edge_weight)
            if conv_layer_index in self.relu_layers_index:
                output = self.relu(output)
            if conv_layer_index in self.dropout_layers_index:
                output = self.dropout(output)
            embeddings.append(gep(output, batch))

        return embeddings


class GCNModel(nn.Module):
    def __init__(self, layers_dim):
        super(GCNModel, self).__init__()

        self.num_layers = len(layers_dim) - 1
        self.graph_conv = GCNBlock(layers_dim, relu_layers_index=list(range(self.num_layers)))

    def forward(self, graph_batchs):
        embedding_batchs = list(
                map(lambda graph: self.graph_conv(graph.x, graph.edge_index, None, graph.batch), graph_batchs))
        embeddings = []
        for i in range(self.num_layers):
            embeddings.append(torch.cat(list(map(lambda embedding_batch: embedding_batch[i], embedding_batchs)), 0))

        return embeddings


class DenseGCNBlock(nn.Module):
    def __init__(self, gcn_layers_dim, dropout_rate=0., relu_layers_index=[], dropout_layers_index=[]):
        super(DenseGCNBlock, self).__init__()

        self.conv_layers = nn.ModuleList()
        for i in range(len(gcn_layers_dim) - 1):
            conv_layer = DenseGCNConv(gcn_layers_dim[i], gcn_layers_dim[i + 1])
            self.conv_layers.append(conv_layer)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.relu_layers_index = relu_layers_index
        self.dropout_layers_index = dropout_layers_index

    def forward(self, x, adj):
        output = x
        embeddings = []
        for conv_layer_index in range(len(self.conv_layers)):
            output = self.conv_layers[conv_layer_index](output, adj, add_loop=False)
            if conv_layer_index in self.relu_layers_index:
                output = self.relu(output)
            if conv_layer_index in self.dropout_layers_index:
                output = self.dropout(output)
            embeddings.append(torch.squeeze(output, dim=0))

        return embeddings


class DenseGCNModel(nn.Module):
    def __init__(self, layers_dim, edge_dropout_rate=0.):
        super(DenseGCNModel, self).__init__()

        self.edge_dropout_rate = edge_dropout_rate
        self.num_layers = len(layers_dim) - 1
        self.graph_conv = DenseGCNBlock(layers_dim, 0.1, relu_layers_index=list(range(self.num_layers)),
                                        dropout_layers_index=list(range(self.num_layers)))

    def forward(self, graph):
        xs, adj, num_d, num_t = graph.x, graph.adj, graph.num_drug, graph.num_target
        indexs = torch.where(adj != 0)
        edge_indexs = torch.cat((torch.unsqueeze(indexs[0], 0), torch.unsqueeze(indexs[1], 0)), 0)
        edge_indexs_dropout, edge_weights_dropout = dropout_adj(edge_index=edge_indexs, edge_attr=adj[indexs],
                                                                p=self.edge_dropout_rate, force_undirected=True,
                                                                num_nodes=num_d + num_t, training=self.training)
        adj_dropout = torch.zeros_like(adj)
        adj_dropout[edge_indexs_dropout[0], edge_indexs_dropout[1]] = edge_weights_dropout

        embeddings = self.graph_conv(xs, adj_dropout)

        return embeddings


class LinearBlock(nn.Module):
    def __init__(self, linear_layers_dim, dropout_rate=0., relu_layers_index=[], dropout_layers_index=[]):
        super(LinearBlock, self).__init__()

        self.layers = nn.ModuleList()
        for i in range(len(linear_layers_dim) - 1):
            layer = nn.Linear(linear_layers_dim[i], linear_layers_dim[i + 1])
            self.layers.append(layer)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.relu_layers_index = relu_layers_index
        self.dropout_layers_index = dropout_layers_index

    def forward(self, x):
        output = x
        embeddings = []
        for layer_index in range(len(self.layers)):
            output = self.layers[layer_index](output)
            if layer_index in self.relu_layers_index:
                output = self.relu(output)
            if layer_index in self.dropout_layers_index:
                output = self.dropout(output)
            embeddings.append(output)

        return embeddings


class Contrast(nn.Module):
    def __init__(self, hidden_dim, output_dim, tau, lam):
        super(Contrast, self).__init__()

        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, output_dim))
        self.tau = tau
        self.lam = lam
        for model in self.proj:
            if isinstance(model, nn.Linear):
                nn.init.xavier_normal_(model.weight, gain=1.414)

    def sim(self, z1, z2):
        z1_norm = torch.norm(z1, dim=-1, keepdim=True)
        z2_norm = torch.norm(z2, dim=-1, keepdim=True)
        dot_numerator = torch.mm(z1, z2.t())
        dot_denominator = torch.mm(z1_norm, z2_norm.t())
        sim_matrix = torch.exp(dot_numerator / dot_denominator / self.tau)

        return sim_matrix

    def forward(self, za, zb, pos):
        za_proj = self.proj(za) #68,128
        zb_proj = self.proj(zb) #68,128
        matrix_a2b = self.sim(za_proj, zb_proj) #68,68
        matrix_b2a = matrix_a2b.t()

        matrix_a2b = matrix_a2b / (torch.sum(matrix_a2b, dim=1).view(-1, 1) + 1e-8)
        lori_a = -torch.log(matrix_a2b.mul(pos.to_dense()).sum(dim=-1)).mean()

        matrix_b2a = matrix_b2a / (torch.sum(matrix_b2a, dim=1).view(-1, 1) + 1e-8)
        lori_b = -torch.log(matrix_b2a.mul(pos.to_dense()).sum(dim=-1)).mean()

        return self.lam * lori_a + (1 - self.lam) * lori_b, torch.cat((za_proj, zb_proj), 1)


class DASNDTA(nn.Module):
    def __init__(self, tau, lam, ns_dims, d_ms_dims, t_ms_dims, embedding_dim=128, dropout_rate=0.2):
        super(DASNDTA, self).__init__()

        self.output_dim = embedding_dim * 2

        self.affinity_graph_conv = DenseGCNModel(ns_dims, dropout_rate)
        self.drug_graph_conv = GCNModel(d_ms_dims)
        self.target_graph_conv = GCNModel(t_ms_dims)
        self.drug_contrast = Contrast(ns_dims[-1], embedding_dim, tau, lam)
        self.target_contrast = Contrast(ns_dims[-1], embedding_dim, tau, lam)

    def forward(self, affinity_graph, drug_graph_batchs, target_graph_batchs, drug_pos, target_pos):
        num_d = affinity_graph.num_drug
        affinity_graph_embedding = self.affinity_graph_conv(affinity_graph)[-1] #510,256
        drug_graph_embedding = self.drug_graph_conv(drug_graph_batchs)[-1]  #68,256
        target_graph_embedding = self.target_graph_conv(target_graph_batchs)[-1] #442,256

        dru_loss, drug_embedding = self.drug_contrast(affinity_graph_embedding[:num_d], drug_graph_embedding, drug_pos)
        tar_loss, target_embedding = self.target_contrast(affinity_graph_embedding[num_d:], target_graph_embedding,
                                                          target_pos)

        return dru_loss + tar_loss, drug_embedding, target_embedding


class PredictModule(nn.Module):
    def  __init__(self, embedding_dim=128, output_dim=1):
        super(PredictModule, self).__init__()

        self.prediction_func, prediction_dim_func = (lambda x, y: torch.cat((x, y), -1), lambda dim: 4 * dim)
        mlp_layers_dim = [prediction_dim_func(embedding_dim), 1024, 512, output_dim]

        self.mlp = LinearBlock(mlp_layers_dim, 0.1, relu_layers_index=[0, 1], dropout_layers_index=[0, 1])

    def forward(self, data, drug_embedding, target_embedding):
        drug_id, target_id, y = data.drug_id, data.target_id, data.y

        drug_feature = drug_embedding[drug_id.int().cpu().numpy()]
        target_feature = target_embedding[target_id.int().cpu().numpy()]

        concat_feature = self.prediction_func(drug_feature, target_feature) #512,512
        mlp_embeddings = self.mlp(concat_feature)
        link_embeddings = mlp_embeddings[-2]
        out = mlp_embeddings[-1]

        return out, link_embeddings


class PredictModule2(nn.Sequential):
    def __init__(self, **config):
        super(PredictModule2, self).__init__()
        self.hidden_dim = 256  # 256
        self.hidden_dim_hf = self.hidden_dim * 2  # 512
        embedding_dim = 512  # 512
        self.dim_ = embedding_dim

        self.drug_layers = [256, 512, self.hidden_dim]  # 256,512,256
        self.protein_layers = [256, 512, self.hidden_dim]  # 256,512,256

        # 修改为新输入维度
        self.drug_cnn = nn.ModuleList([
            nn.Conv1d(in_channels=self.drug_layers[i], out_channels=self.drug_layers[i + 1],
                      kernel_size=3, padding=1) for i in range(len(self.drug_layers) - 1)
        ])
        self.protein_cnn = nn.ModuleList([
            nn.Conv1d(in_channels=self.protein_layers[i], out_channels=self.protein_layers[i + 1],
                      kernel_size=3, padding=1) for i in range(len(self.protein_layers) - 1)
        ])

        self.criterion = nn.BCEWithLogitsLoss()
        self.criterion_2cls = nn.CrossEntropyLoss()

        self.leaky_relu = nn.LeakyReLU()
        self.dropout = nn.Dropout(0.2)
        self.n_heads = 8
        self.hidden_dim1 = 512
        self.out_attentions2 = LinkAttention(self.hidden_dim1, self.n_heads)

        self.out_fc1 = nn.Linear(self.hidden_dim1 * 3, self.hidden_dim1 * 8)
        self.out_fc2 = nn.Linear(self.hidden_dim1 * 8, self.hidden_dim1 * 8)
        self.out_fc3 = nn.Linear(self.hidden_dim1 * 8, self.hidden_dim1 * 2)
        self.out = nn.Linear(self.hidden_dim1 * 2, 1)

    def forward(self, data, drug_embedding, target_embedding):

        drug_id, target_id, y = data.drug_id, data.target_id, data.y

        drug_feature = drug_embedding[drug_id.int().cpu().numpy()]
        target_feature = target_embedding[target_id.int().cpu().numpy()]
        sf_d = drug_feature #batch_size,256
        sf_p = target_feature
        # 更新输入形状的期望
        smiles_lengths = np.array([len(x) for x in sf_d])
        drug_feats = sf_d.unsqueeze(2).repeat(1, 1, self.dim_).cuda().float() # batch_size,256,512

        for layer in self.drug_cnn:
            layer_feats = layer(drug_feats)
            bn = nn.BatchNorm1d(layer_feats.shape[1])
            drug_feats = F.leaky_relu(bn(layer_feats.cpu()).cuda())
        # 512,256,512
        smiles_mask = self.generate_masks(drug_feats, self.n_heads)  #(512, 8, 256)
        smiles_cat, _ = self.out_attentions2(drug_feats, smiles_mask) #smiles_cat:512,512 _: 512,8,256

        protein_lengths = np.array([len(x) for x in sf_p])
        protein_feats = sf_p.unsqueeze(2).repeat(1, 1, self.dim_).cuda().float()

        for layer in self.protein_cnn:
            layer_feats = layer(protein_feats)
            bn = nn.BatchNorm1d(layer_feats.shape[1])
            protein_feats = F.leaky_relu(bn(layer_feats.cpu()).cuda())
        # 512,256,512
        sent_mask = self.generate_masks(protein_feats, self.n_heads) #(512, 8, 256)
        sent_cat, _ = self.out_attentions2(protein_feats, sent_mask) #sent_cat:512,512 _: 512,8,256

        h1 = torch.cat((drug_feats, protein_feats), dim=1)  # (512, 512, 512)
        out_masks1 = self.generate_out_masks(smiles_lengths, smiles_mask, sent_mask, protein_lengths, self.n_heads)
        out_cat1, _ = self.out_attentions2(h1, out_masks1)

        h_cat = torch.cat((smiles_cat, sent_cat, out_cat1), dim=1)
        h_cat = self.leaky_relu(self.out_fc1(self.dropout(h_cat)))
        h_cat = self.leaky_relu(self.out_fc2(self.dropout(h_cat)))
        h_cat = self.leaky_relu(self.out_fc3(self.dropout(h_cat)))
        sf = self.out(h_cat)

        return sf

    def generate_masks(self, adj, n_heads):
        out = torch.ones(adj.shape[0], adj.shape[1])
        max_size = 256  # 更新为新的最大大小

        out[:, max_size:] = 0
        out = out.unsqueeze(1).expand(-1, n_heads, -1)

        return out.cuda(device=adj.device)

    def generate_out_masks(self, drug_sizes, adj, masks, source_lengths, n_heads):
        adj_size = adj.shape[2]
        sen_size = masks.shape[2]
        maxlen = adj_size + sen_size
        out = torch.ones(adj.shape[0], maxlen)
        for e_id in range(len(source_lengths)):
            src_len = source_lengths[e_id]
            drug_len = drug_sizes[e_id]
            out[e_id, drug_len: adj_size] = 0
            out[e_id, adj_size + src_len:] = 0
        out = out.unsqueeze(1).expand(-1, n_heads, -1)
        return out.cuda(device=adj.device)


class LinkAttention(nn.Module):
    def __init__(self, input_dim, n_heads):
        super(LinkAttention, self).__init__()
        self.query = nn.Linear(input_dim, n_heads)
        # self.value = nn.Linear(input_dim, input_dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, masks):
        query = self.query(x).transpose(1, 2)
        value = x

        minus_inf = -9e15 * torch.ones_like(query)
        e = torch.where(masks > 0.5, query, minus_inf)  # (B,heads,seq_len)
        a = self.softmax(e)

        # out = torch.matmul(a, value).view(query.shape[0], -1)
        out = torch.matmul(a, value)
        out = torch.sum(out, dim=1).squeeze()
        return out, a

class PredictModule3(nn.Sequential):
    def __init__(self, **config) -> None:
        super().__init__()

        alpha= 0.85
        self.KGE_UNIT1 = PredictModule(**config)
        self.KGE_UNIT2 = PredictModule2(**config)
        self.alpha = nn.Parameter(torch.tensor(alpha))
        count = 0
        self.count = count

    def forward(self, data, drug_embedding, target_embedding):

        pred1, _ = self.KGE_UNIT1(data, drug_embedding, target_embedding) # sequence
        pred2 = self.KGE_UNIT2(data, drug_embedding, target_embedding) # graph
        self.count += 1
        alpha = torch.sigmoid(self.alpha)  # 将 alpha 限制在 (0, 1) 范围
        if self.count % 1000 == 0:
            print(alpha)
        output = alpha * pred1 + (1 - alpha)* pred2

        return output

class PredictModule4(nn.Sequential):
    def __init__(self, batch_size, embedding_dim=256, output_dim=1, **config) -> None:
        super().__init__()
        self.batch_size = batch_size

        self.cross_attention_target_to_drug = nn.MultiheadAttention(embed_dim=embedding_dim, num_heads=1,
                                                                    batch_first=True)
        self.cross_attention_drug_to_target = nn.MultiheadAttention(embed_dim=embedding_dim, num_heads=1,
                                                                    batch_first=True)

        self.weight_drug = nn.Parameter(torch.tensor(0.7, dtype=torch.float32))
        self.weight_target = nn.Parameter(torch.tensor(0.3, dtype=torch.float32))

        count = 0
        self.count = count

        self.prediction_func, prediction_dim_func = (
        lambda x, y, z: torch.cat((x, y, z), dim=-1), lambda dim: 3 * dim)
        mlp_layers_dim = [prediction_dim_func(embedding_dim), 1024, 512, output_dim]

        self.mlp = LinearBlock(mlp_layers_dim, 0.1, relu_layers_index=[0, 1], dropout_layers_index=[0, 1])

    def forward(self, data, drug_embedding, target_embedding):
        drug_id, target_id, y = data.drug_id, data.target_id, data.y

        drug_feature = drug_embedding[drug_id.int().cpu().numpy()]
        target_feature = target_embedding[target_id.int().cpu().numpy()]

        # Drug 作为 Q，Target 作为 K, V
        output_from_drug, _ = self.cross_attention_drug_to_target(drug_feature, target_feature,
                                                                  target_feature)
        # Target 作为 Q，Drug 作为 K, V
        output_from_target, _ = self.cross_attention_target_to_drug(target_feature, drug_feature,
                                                                    drug_feature)

        weight_drug = torch.sigmoid(self.weight_drug)  # 将 alpha 限制在 (0, 1) 范围
        weight_target = torch.sigmoid(self.weight_target)  # 将 alpha 限制在 (0, 1) 范围
        # 权重融合
        weighted_feature = weight_drug * output_from_drug + weight_target * output_from_target

        concat_feature = self.prediction_func(drug_feature, target_feature, weighted_feature)  # batch_size,768

        mlp_embeddings = self.mlp(concat_feature)

        out = mlp_embeddings[-1]

        self.count += 1
        if self.count % 100 == 0:
            print(self.count, weight_drug, weight_target)

        return out
