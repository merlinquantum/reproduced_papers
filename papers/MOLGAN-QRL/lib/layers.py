"""Graph layers for the MOLGAN-QRL reproduction.

Faithful port of the layers shipped with the paper's official code
(https://github.com/Ihebhergli22/MolGAN-QRL, molgan/layers.py). Only the
classes used by models.py are ported; the unused GraphConvolution2 and
GraphAggregation2 variants from the original file are dropped.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.modules.module import Module


class GraphConvolutionLayer(Module):
    def __init__(self, in_features, u, activation, edge_type_num, dropout_rate=0.0):
        super().__init__()
        self.edge_type_num = edge_type_num
        self.u = u
        self.adj_list = nn.ModuleList()
        for _ in range(self.edge_type_num):
            self.adj_list.append(nn.Linear(in_features, u))
        self.linear_2 = nn.Linear(in_features, u)
        self.activation = activation
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, n_tensor, adj_tensor, h_tensor=None):
        if h_tensor is not None:
            annotations = torch.cat((n_tensor, h_tensor), -1)
        else:
            annotations = n_tensor

        output = torch.stack(
            [self.adj_list[i](annotations) for i in range(self.edge_type_num)], 1
        )
        output = torch.matmul(adj_tensor, output)
        out_sum = torch.sum(output, 1)
        out_linear_2 = self.linear_2(annotations)
        output = out_sum + out_linear_2
        output = self.activation(output) if self.activation is not None else output
        output = self.dropout(output)
        return output


class MultiGraphConvolutionLayers(Module):
    def __init__(
        self,
        in_features,
        units,
        activation,
        edge_type_num,
        with_features=False,
        f=0,
        dropout_rate=0.0,
    ):
        super().__init__()
        self.conv_nets = nn.ModuleList()
        self.units = units
        # Each conv layer sees the previous layer's width plus the node
        # feature width (the official code recomputes this in a dead loop).
        in_units = [x + in_features for x in self.units]
        if with_features:
            for u0, u1 in zip([in_features + f] + in_units[:-1], self.units):
                self.conv_nets.append(
                    GraphConvolutionLayer(
                        u0, u1, activation, edge_type_num, dropout_rate
                    )
                )
        else:
            for u0, u1 in zip([in_features] + in_units[:-1], self.units):
                self.conv_nets.append(
                    GraphConvolutionLayer(
                        u0, u1, activation, edge_type_num, dropout_rate
                    )
                )

    def forward(self, n_tensor, adj_tensor, h_tensor=None):
        hidden_tensor = h_tensor
        for conv_idx in range(len(self.units)):
            hidden_tensor = self.conv_nets[conv_idx](
                n_tensor, adj_tensor, hidden_tensor
            )
        return hidden_tensor


class GraphConvolution(Module):
    def __init__(
        self,
        in_features,
        graph_conv_units,
        edge_type_num,
        with_features=False,
        f_dim=0,
        dropout_rate=0.0,
    ):
        super().__init__()
        self.in_features = in_features
        self.graph_conv_units = graph_conv_units
        self.activation_f = torch.nn.Tanh()
        self.multi_graph_convolution_layers = MultiGraphConvolutionLayers(
            in_features,
            self.graph_conv_units,
            self.activation_f,
            edge_type_num,
            with_features,
            f_dim,
            dropout_rate,
        )

    def forward(self, n_tensor, adj_tensor, h_tensor=None):
        output = self.multi_graph_convolution_layers(n_tensor, adj_tensor, h_tensor)
        return output


class GraphAggregation(Module):
    def __init__(
        self,
        in_features,
        aux_units,
        activation,
        with_features=False,
        f_dim=0,
        dropout_rate=0.0,
    ):
        super().__init__()
        self.with_features = with_features
        self.activation = activation
        if self.with_features:
            self.i = nn.Sequential(
                nn.Linear(in_features + f_dim, aux_units), nn.Sigmoid()
            )
            j_layers = [nn.Linear(in_features + f_dim, aux_units)]
            if self.activation is not None:
                j_layers.append(self.activation)
            self.j = nn.Sequential(*j_layers)
        else:
            self.i = nn.Sequential(nn.Linear(in_features, aux_units), nn.Sigmoid())
            j_layers = [nn.Linear(in_features, aux_units)]
            if self.activation is not None:
                j_layers.append(self.activation)
            self.j = nn.Sequential(*j_layers)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, n_tensor, out_tensor, h_tensor=None):
        if h_tensor is not None:
            annotations = torch.cat((out_tensor, h_tensor, n_tensor), -1)
        else:
            annotations = torch.cat((out_tensor, n_tensor), -1)
        # The i here seems to be an attention.
        i = self.i(annotations)
        j = self.j(annotations)
        output = torch.sum(torch.mul(i, j), 1)
        if self.activation is not None:
            output = self.activation(output)
        output = self.dropout(output)

        return output


class MultiDenseLayer(Module):
    def __init__(self, aux_unit, linear_units, activation=None, dropout_rate=0.0):
        super().__init__()
        layers = []
        for c0, c1 in zip([aux_unit] + linear_units[:-1], linear_units):
            layers.append(nn.Linear(c0, c1))
            layers.append(nn.Dropout(dropout_rate))
            if activation is not None:
                layers.append(activation)
        self.linear_layer = nn.Sequential(*layers)

    def forward(self, inputs):
        h = self.linear_layer(inputs)
        return h
