import gc

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import shap
import os
from spare_moe import *

class BertLayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-12):
        super(BertLayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias



def gelu(x):
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

def swish(x):
    return x * torch.sigmoid(x)

ACT2FN = {"gelu": gelu, "relu": torch.nn.functional.relu, "swish": swish}


class TriSelfOutput(nn.Module):
    def __init__(self, d_model, dropout=0.35):
        super(TriSelfOutput, self).__init__()
        self.dense = nn.Linear(d_model, d_model)
        self.LayerNorm = BertLayerNorm(d_model, eps=1e-12)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)


        return hidden_states

class TriIntermediate(nn.Module):
    def __init__(self, d_model, activation="relu"):
        super(TriIntermediate, self).__init__()
        self.dense = nn.Linear(d_model, d_model)
        self.intermediate_act_fn = ACT2FN[activation]

    def forward(self, x):
        x = self.dense(x)
        x = self.intermediate_act_fn(x)
        return x



class MLP_mine(nn.Module):
    def __init__(self, input_dim, output_dim, dropout=0.35):
        super(MLP_mine, self).__init__()
        self.fc1 = nn.Linear(input_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = self.dropout(x)
        return x


class MLP_output(nn.Module):
    def __init__(self, input_dim, output_dim=1, dropout=0.1):
        super(MLP_output, self).__init__()
        self.fc2 = nn .Linear(input_dim, output_dim)

    def forward(self, x):
        x = self.fc2(x)
        return x

class MLP_transbefore(nn.Module):
    def __init__(self, input_dim, output_dim, dropout=0.35):
        super(MLP_transbefore, self).__init__()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        x = self.fc(x)
        x = self.dropout(x)
        return x


class ConvFeatureExtractor3(nn.Module):
    def __init__(self, input_dim, num_filters=64, kernel_size=3, stride=1, padding=1):
        super(ConvFeatureExtractor3, self).__init__()
        self.conv1 = nn.Conv1d(input_dim, num_filters*2, kernel_size=kernel_size, stride=stride, padding=padding)
        self.conv2 = nn.Conv1d(num_filters*2, num_filters*4, kernel_size=kernel_size, stride=stride, padding=padding)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

    def forward(self, x):
        x = x.permute(0, 2, 1)  # (batch_size, 1024, 400)
        x = F.relu(self.conv1(x))  # (batch_size, 256, 400)
        x = self.pool(x)  # (batch_size, 256, 200)
        x = F.relu(self.conv2(x))  # (batch_size, 512, 200)
        x = self.pool(x)  # (batch_size, 512, 100)
        x = x.permute(0, 2, 1)  # (batch_size, 50, 1024)
        return x



class ConvFeatureExtractor5(nn.Module):
    def __init__(self, input_dim, num_filters=10, kernel_size=5, stride=1, padding=2):
        super(ConvFeatureExtractor5, self).__init__()
        self.conv1 = nn.Conv1d(input_dim, num_filters, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv1d(input_dim, num_filters, kernel_size=kernel_size, stride=stride, padding=padding)


    def forward(self, x):
        x = x.permute(0, 2, 1)  # (batch_size, 1024, 400)
        x3 = F.relu(self.conv1(x))  # (batch_size, num_filters, 400)
        x5 = F.relu(self.conv2(x)) # (batch_size, num_filters * 2, 200)
        x = torch.cat((x3, x5), dim=1)
        x = x.permute(0, 2, 1)  # (batch_size, 100, num_filters * 2)
        return x

class ourModel(nn.Module):
    def __init__(
            self,
             conv_input=1024,
             nhead=2,
             dropout=0.3,
             kernel_size=4,
             stride=4,
             seq_len=400,
             kernel_size_onto=5,
             kernel_size_prot=5,
             kernel_size_esm=5,
             num_filters=10,
             num_experts=6,
    ):
        super(ourModel, self).__init__()

        self.d_att = num_filters * 2

        self.onto_attention_weights = None
        self.prot_attention_weights = None
        self.esm_attention_weights = None

        if kernel_size_onto == 3:
            self.onto_conv = ConvFeatureExtractor3(input_dim=conv_input, kernel_size=kernel_size_onto, num_filters=num_filters)
        else:
            self.onto_conv = ConvFeatureExtractor5(input_dim=conv_input, kernel_size=kernel_size_onto, num_filters=num_filters)

        if kernel_size_prot == 3:
            self.prot_conv = ConvFeatureExtractor3(input_dim=conv_input, kernel_size=kernel_size_prot, num_filters=num_filters)
        else:
            self.prot_conv = ConvFeatureExtractor5(input_dim=conv_input, kernel_size=kernel_size_prot, num_filters=num_filters)

        if kernel_size_esm == 3:
            self.esm_conv = ConvFeatureExtractor3(input_dim=conv_input, kernel_size=kernel_size_esm, num_filters=num_filters)
        else:
            self.esm_conv = ConvFeatureExtractor5(input_dim=conv_input, kernel_size=kernel_size_esm, num_filters=num_filters)

        self.dropout = dropout

        self.onto_attention = nn.MultiheadAttention(self.d_att, nhead, dropout=dropout)
        self.prot_attention = nn.MultiheadAttention(self.d_att, nhead, dropout=dropout)
        self.esm_attention = nn.MultiheadAttention(self.d_att, nhead, dropout=dropout)

        self.moeconfig = MoEConfig(num_experts=num_experts,
                                   moe_input_size=self.d_att * seq_len,
                                   moe_hidden_size=self.d_att * seq_len,
                                   moe_output_size=self.d_att * seq_len,
                                   router_type='joint'
                                   )
        self.moe = MoE(self.moeconfig)

        self.onto_selfoutput1 = TriSelfOutput(d_model=self.d_att * seq_len, dropout=dropout)
        self.prot_selfoutput1 = TriSelfOutput(d_model=self.d_att * seq_len, dropout=dropout)
        self.esm_selfoutput1 = TriSelfOutput(d_model=self.d_att * seq_len, dropout=dropout)

        self.onto_pool = nn.MaxPool1d(kernel_size=kernel_size, stride=stride)
        self.prot_pool = nn.MaxPool1d(kernel_size=kernel_size, stride=stride)
        self.esm_pool = nn.MaxPool1d(kernel_size=kernel_size, stride=stride)

        # MLP
        pooled_length = (seq_len - kernel_size) // stride + 1
        input_dim = self.d_att * 3 * pooled_length
        self.mlp = MLP_output(input_dim, output_dim=1, dropout=dropout)

    def forward(self, onto, prot, esm, train=True):

        # [bs, 400, 1024] => [bs, 100, 256]
        onto = self.onto_conv(onto)
        prot = self.prot_conv(prot)
        esm = self.esm_conv(esm)

        batch_size, seq_length, feature_dim = onto.size()

        #[batch_size, sequence_len, feature_dim] => [sequence_len, batch_size, feature_dim]
        onto = onto.permute(1, 0, 2)
        prot = prot.permute(1, 0, 2)
        esm = esm.permute(1, 0, 2)

        # multi-head attention
        onto_attention_score, onto_attention_weights = self.onto_attention(onto, onto, onto)
        prot_attention_score, prot_attention_weights = self.prot_attention(prot, prot, prot)
        esm_attention_score, esm_attention_weights = self.esm_attention(esm, esm, esm)



        #[sequence_len, batch_size, feature_dim] => [batch_size * sequence_len, feature_dim]
        onto_attention_score = onto_attention_score.permute(1, 0, 2)
        onto_attention_score = onto_attention_score.reshape(batch_size, -1)
        onto_fuse, onto_loss, onto_moe_input = self.moe(onto_attention_score, train)
        onto_attention_score = self.onto_selfoutput1(onto_fuse, onto_attention_score)

        # prot transform
        # [batch_size, sequence_len, feature_dim] => [batch_size * sequence_len, feature_dim]
        prot_attention_score = prot_attention_score.permute(1, 0, 2)
        prot_attention_score = prot_attention_score.reshape(batch_size, -1)
        prot_fuse, prot_loss, prot_moe_input = self.moe(prot_attention_score, train)
        prot_attention_score = self.prot_selfoutput1(prot_fuse, prot_attention_score)


        # esm transform
        # [batch_size, sequence_len, feature_dim] => [batch_size * sequence_len, feature_dim]
        esm_attention_score = esm_attention_score.permute(1, 0, 2)
        feature_dim = esm_attention_score.size(-1)
        esm_attention_score = esm_attention_score.reshape(batch_size, -1)
        esm_fuse, esm_loss, esm_moe_input = self.moe(esm_attention_score, train)
        esm_attention_score = self.esm_selfoutput1(esm_fuse, esm_attention_score)

        self.onto_attention_weights = onto_attention_weights.detach().cpu().numpy()
        self.prot_attention_weights = prot_attention_weights.detach().cpu().numpy()
        self.esm_attention_weights = esm_attention_weights.detach().cpu().numpy()


        # [batch_size * sequence_len, feature_dim]
        # => [batch_size, feature_dim, sequence_len]
        onto_before_pool = onto_attention_score.view(batch_size, seq_length, feature_dim)
        prot_before_pool = prot_attention_score.view(batch_size, seq_length, feature_dim)
        esm_before_pool = esm_attention_score.view(batch_size, seq_length, feature_dim)

        onto_before_pool = onto_before_pool.permute(0, 2, 1)
        prot_before_pool = prot_before_pool.permute(0, 2, 1)
        esm_before_pool = esm_before_pool.permute(0, 2, 1)

        # maxpool1d
        onto_pool = self.onto_pool(onto_before_pool)
        prot_pool = self.prot_pool(prot_before_pool)
        esm_pool = self.esm_pool(esm_before_pool)

        # sequence_len = old_sq_len // kernel_size
        # [batch_size, feature_dim, sequence_len]
        # => [batch_size, sequence_len, feature_dim]
        onto_pool.permute(0, 2, 1)
        prot_pool.permute(0, 2, 1)
        esm_pool.permute(0, 2, 1)

        all_seq = torch.cat((prot_pool, esm_pool, onto_pool), dim=-1)

        all_flattened_seq = all_seq.view(all_seq.size(0), -1)

        # MLP
        output = self.mlp(all_flattened_seq)

        loss = onto_loss + prot_loss + esm_loss
        return output, loss


