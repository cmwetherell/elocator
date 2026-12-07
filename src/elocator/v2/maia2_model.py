# Vendored from the `maia2` package, version 0.11.0 (https://github.com/CSSLab/maia2): the model definition
# (maia2/main.py), the board encoder and move vocabulary (maia2/utils.py) and the architecture hyperparameters
# (maia2/configs/maia2-training.yaml). Only what inference needs is kept. Changes: einops.rearrange is replaced by
# the equivalent view/transpose/reshape, the unused side-info head (fc_2) is dropped, and the config is a constant.
#
# MIT License
#
# Copyright (c) 2024 CSSLab
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
from types import SimpleNamespace

import chess
import torch
import torch.nn as nn
import torch.nn.functional as F

CFG = SimpleNamespace(dim_cnn=256, dim_vit=1024, num_blocks_cnn=5, num_blocks_vit=2, input_channels=18,
                      vit_length=8, elo_dim=128)


# ---------------------------------------------------------------- utils
def create_elo_dict():
    inteval = 100
    start = 1100
    end = 2000
    range_dict = {f"<{start}": 0}
    range_index = 1
    for lower_bound in range(start, end - 1, inteval):
        upper_bound = lower_bound + inteval
        range_dict[f"{lower_bound}-{upper_bound - 1}"] = range_index
        range_index += 1
    range_dict[f">={end}"] = range_index
    return range_dict


def map_to_category(elo, elo_dict):
    inteval = 100
    start = 1100
    end = 2000
    if elo < start:
        return elo_dict[f"<{start}"]
    elif elo >= end:
        return elo_dict[f">={end}"]
    else:
        for lower_bound in range(start, end - 1, inteval):
            upper_bound = lower_bound + inteval
            if lower_bound <= elo < upper_bound:
                return elo_dict[f"{lower_bound}-{upper_bound - 1}"]


def board_to_tensor(board):
    piece_types = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]
    num_piece_channels = 12  # 6 piece types * 2 colors
    additional_channels = 6  # 1 for player's turn, 4 for castling rights, 1 for en passant
    tensor = torch.zeros((num_piece_channels + additional_channels, 8, 8), dtype=torch.float32)
    piece_indices = {piece: i for i, piece in enumerate(piece_types)}
    for piece_type in piece_types:
        for color in [True, False]:  # True is White, False is Black
            piece_map = board.pieces(piece_type, color)
            index = piece_indices[piece_type] + (0 if color else 6)
            for square in piece_map:
                row, col = divmod(square, 8)
                tensor[index, row, col] = 1.0
    turn_channel = num_piece_channels
    if board.turn == chess.WHITE:
        tensor[turn_channel, :, :] = 1.0
    castling_rights = [
        board.has_kingside_castling_rights(chess.WHITE),
        board.has_queenside_castling_rights(chess.WHITE),
        board.has_kingside_castling_rights(chess.BLACK),
        board.has_queenside_castling_rights(chess.BLACK),
    ]
    for i, has_right in enumerate(castling_rights):
        if has_right:
            tensor[num_piece_channels + 1 + i, :, :] = 1.0
    ep_channel = num_piece_channels + 5
    if board.ep_square is not None:
        row, col = divmod(board.ep_square, 8)
        tensor[ep_channel, row, col] = 1.0
    return tensor


def generate_pawn_promotions():
    promotion_rows = {"white": "7"}
    promotion_pieces = ["q", "r", "b", "n"]
    promotions = []
    for color, row in promotion_rows.items():
        target_row = "8" if color == "white" else "1"
        for file in "abcdefgh":
            for piece in promotion_pieces:
                promotions.append(f"{file}{row}{file}{target_row}{piece}")
            if file != "a":
                left_file = chr(ord(file) - 1)
                for piece in promotion_pieces:
                    promotions.append(f"{file}{row}{left_file}{target_row}{piece}")
            if file != "h":
                right_file = chr(ord(file) + 1)
                for piece in promotion_pieces:
                    promotions.append(f"{file}{row}{right_file}{target_row}{piece}")
    return promotions


def get_all_possible_moves():
    all_moves = []
    for rank in range(8):
        for file in range(8):
            square = chess.square(file, rank)
            board = chess.Board(None)
            board.set_piece_at(square, chess.Piece(chess.QUEEN, chess.WHITE))
            all_moves.extend(list(board.legal_moves))
            board = chess.Board(None)
            board.set_piece_at(square, chess.Piece(chess.KNIGHT, chess.WHITE))
            all_moves.extend(list(board.legal_moves))
    all_moves = [all_moves[i].uci() for i in range(len(all_moves))]
    return all_moves + generate_pawn_promotions()


# ---------------------------------------------------------------- model
class BasicBlock(torch.nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        mid_planes = planes
        self.conv1 = torch.nn.Conv2d(in_planes, mid_planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = torch.nn.BatchNorm2d(mid_planes)
        self.conv2 = torch.nn.Conv2d(mid_planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = torch.nn.BatchNorm2d(planes)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += x
        out = F.relu(out)
        return out


class ChessResNet(torch.nn.Module):
    def __init__(self, block, cfg):
        super(ChessResNet, self).__init__()
        self.conv1 = torch.nn.Conv2d(cfg.input_channels, cfg.dim_cnn, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = torch.nn.BatchNorm2d(cfg.dim_cnn)
        self.layers = self._make_layer(block, cfg.dim_cnn, cfg.num_blocks_cnn)
        self.conv_last = torch.nn.Conv2d(cfg.dim_cnn, cfg.vit_length, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn_last = torch.nn.BatchNorm2d(cfg.vit_length)

    def _make_layer(self, block, planes, num_blocks, stride=1):
        return torch.nn.Sequential(*[block(planes, planes, stride) for _ in range(num_blocks)])

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layers(out)
        out = self.conv_last(out)
        out = self.bn_last(out)
        return out


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden_dim, dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class EloAwareAttention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0, elo_dim=64):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.norm = nn.LayerNorm(dim)
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.elo_query = nn.Linear(elo_dim, inner_dim, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout)) if project_out else nn.Identity()

    def forward(self, x, elo_emb):
        x = self.norm(x)
        b, n, _ = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        # einops: rearrange(t, "b n (h d) -> b h n d", h=self.heads)
        q, k, v = map(lambda t: t.reshape(b, n, self.heads, -1).transpose(1, 2), qkv)
        elo_effect = self.elo_query(elo_emb).view(x.size(0), self.heads, 1, -1)
        q = q + elo_effect
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.attend(dots)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)
        # einops: rearrange(out, "b h n d -> b n (h d)")
        out = out.transpose(1, 2).reshape(b, n, -1)
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.0, elo_dim=64):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([])
        self.elo_layers = nn.ModuleList([])
        for _ in range(depth):
            self.elo_layers.append(nn.ModuleList([
                EloAwareAttention(dim, heads=heads, dim_head=dim_head, dropout=dropout, elo_dim=elo_dim),
                FeedForward(dim, mlp_dim, dropout=dropout)]))

    def forward(self, x, elo_emb):
        for attn, ff in self.elo_layers:
            x = attn(x, elo_emb) + x
            x = ff(x) + x
        return self.norm(x)


class MAIA2Model(torch.nn.Module):
    def __init__(self, output_dim, elo_dict, cfg=CFG):
        super(MAIA2Model, self).__init__()
        self.cfg = cfg
        self.chess_cnn = ChessResNet(BasicBlock, cfg)
        heads = 16
        dim_head = 64
        self.to_patch_embedding = nn.Sequential(nn.Linear(8 * 8, cfg.dim_vit), nn.LayerNorm(cfg.dim_vit))
        self.transformer = Transformer(cfg.dim_vit, cfg.num_blocks_vit, heads, dim_head, mlp_dim=cfg.dim_vit,
                                       dropout=0.1, elo_dim=cfg.elo_dim * 2)
        self.pos_embedding = nn.Parameter(torch.randn(1, cfg.vit_length, cfg.dim_vit))
        self.fc_1 = nn.Linear(cfg.dim_vit, output_dim)
        self.fc_3 = nn.Linear(128, 1)
        self.fc_3_1 = nn.Linear(cfg.dim_vit, 128)
        self.elo_embedding = torch.nn.Embedding(len(elo_dict), cfg.elo_dim)
        self.dropout = nn.Dropout(p=0.1)
        self.last_ln = nn.LayerNorm(cfg.dim_vit)
