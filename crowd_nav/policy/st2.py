"""
ST2: Spatial-Temporal Transformer value network.

Ported from the Aruco-Nav-PhaseTraining project. It is a state-value network
V(s), so it uses the same training loop as the other policies. The difference is
its input: the last `num_frames` observations of the humans, stacked oldest to
newest. The environment keeps that history (see CrowdSim.stack_observation).

  1. Linear embedding of every (robot, human) pair.
  2. Spatial encoder: attention between the humans of each frame.
  3. Temporal encoder: attention between the frames of each human.
  4. Average pooling over all tokens + robot state -> MLP -> V(s).
"""
import logging
import torch
import torch.nn as nn
from crowd_nav.policy.multi_human_rl import MultiHumanRL


def linear(input_dim, output_dim):
    layer = nn.Linear(input_dim, output_dim)
    nn.init.xavier_normal_(layer.weight)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class Attention(nn.Module):
    """
    Multi-head self-attention.

    With mean_query_key the key of every token is the mean of the queries, as in
    the reference implementation. All keys are then equal, so the weights are
    always uniform and the layer just averages the values. Keep it only to
    reproduce that behavior.
    """
    def __init__(self, embed_dim, num_heads, dropout, attention_dropout, mean_query_key=False):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError('embed_dim must be divisible by num_heads')
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.mean_query_key = mean_query_key
        self.qkv = linear(embed_dim, embed_dim * 3)
        self.out = linear(embed_dim, embed_dim)
        self.attention_dropout = nn.Dropout(attention_dropout)
        self.dropout = nn.Dropout(dropout)
        self.attention_weights = None

    def forward(self, x):
        batch, length, embed_dim = x.shape
        # each of shape (batch, heads, length, head_dim)
        q, k, v = [t.reshape(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
                   for t in self.qkv(x).chunk(3, dim=-1)]
        if self.mean_query_key:
            k = q.mean(dim=2, keepdim=True).expand_as(q)
        weights = torch.softmax(torch.matmul(q, k.transpose(2, 3)) * self.head_dim ** -0.5, dim=-1)
        self.attention_weights = weights.detach()
        z = torch.matmul(self.attention_dropout(weights), v)
        return self.dropout(self.out(z.transpose(1, 2).reshape(batch, length, embed_dim)))


class EncoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_ratio, dropout, attention_dropout, mean_query_key):
        super().__init__()
        hidden_dim = int(embed_dim * mlp_ratio)
        self.attention_norm = nn.LayerNorm(embed_dim)
        self.attention = Attention(embed_dim, num_heads, dropout, attention_dropout, mean_query_key)
        self.mlp_norm = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(linear(embed_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
                                 linear(hidden_dim, embed_dim), nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.attention(self.attention_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class Encoder(nn.Module):
    def __init__(self, embed_dim, num_heads, depth, mlp_ratio, dropout, attention_dropout, mean_query_key):
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(embed_dim, num_heads, mlp_ratio, dropout, attention_dropout,
                                                  mean_query_key) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class ValueNetwork(nn.Module):
    def __init__(self, input_dim, num_frames, embed_dim, num_heads, spatial_depth, temporal_depth, mlp_ratio, dropout,
                 attention_dropout, value_dims, human_range, mask_robot_velocity, mean_query_key):
        super().__init__()
        self.num_frames = num_frames
        self.human_range = human_range
        self.mask_robot_velocity = mask_robot_velocity
        self.embedding = nn.Sequential(linear(input_dim, embed_dim), nn.Dropout(dropout))
        self.spatial_encoder = Encoder(embed_dim, num_heads, spatial_depth, mlp_ratio, dropout, attention_dropout,
                                       mean_query_key)
        self.temporal_encoder = Encoder(embed_dim, num_heads, temporal_depth, mlp_ratio, dropout, attention_dropout,
                                        mean_query_key)
        robot_state_dim = 7
        dims = [embed_dim + robot_state_dim] + value_dims
        layers = []
        for i in range(len(dims) - 1):
            layers += [nn.Linear(dims[i], dims[i + 1]), nn.GELU()]
        layers.append(nn.Linear(dims[-1], 1))
        self.value_head = nn.Sequential(*layers)
        self.attention_weights = None

    def normalize(self, state):
        """
        Scale the human features and hide what should not influence the value.

        Humans within human_range get px1, py1 and da divided by it. Farther ones,
        including the fake humans of the 'no' scenario, become one constant token
        (px1 = py1 = da = 1, which no real human can produce, and zero velocity).
        """
        # dg, v_pref, theta, radius, vx, vy | px1, py1, vx1, vy1, radius1, da, radius_sum | min_distance
        #  0    1       2      3     4   5  |  6    7    8    9     10     11      12      |     13
        robot, velocity = state[..., :4], state[..., 4:6]
        position, human_velocity = state[..., 6:8], state[..., 8:10]
        radius1, da, rest = state[..., 10:11], state[..., 11:12], state[..., 12:]
        if self.mask_robot_velocity:
            velocity = torch.zeros_like(velocity)
        if self.human_range > 0:
            far = da > self.human_range
            position = torch.where(far, torch.ones_like(position), position / self.human_range)
            human_velocity = torch.where(far, torch.zeros_like(human_velocity), human_velocity)
            da = torch.where(far, torch.ones_like(da), da / self.human_range)
        return torch.cat([robot, velocity, position, human_velocity, radius1, da, rest], dim=-1)

    def forward(self, state):
        """
        :param state: tensor of shape (batch_size, num_frames * # of humans, 14), frames from oldest to newest
        :return: tensor of shape (batch_size, 1)
        """
        batch, tokens, features = state.shape
        frames = self.num_frames
        if tokens % frames != 0:
            raise ValueError('ST2 got {} tokens, which is not a multiple of {} frames'.format(tokens, frames))
        humans = tokens // frames
        state = self.normalize(state)
        # the robot state is the same in every token
        robot_state = torch.cat([state[:, 0, :6], state[:, 0, 13:]], dim=1)

        x = self.embedding(state)
        x = self.spatial_encoder(x.reshape(batch * frames, humans, -1)).reshape(batch, frames, humans, -1)
        # attention each human of the newest frame receives, averaged over heads and queries
        spatial_weights = self.spatial_encoder.layers[-1].attention.attention_weights
        spatial_weights = spatial_weights.reshape(batch, frames, -1, humans, humans)
        self.attention_weights = spatial_weights[0, -1].mean(dim=(0, 1)).cpu().numpy()

        x = self.temporal_encoder(x.transpose(1, 2).reshape(batch * humans, frames, -1))
        x = x.reshape(batch, tokens, -1).mean(dim=1)
        return self.value_head(torch.cat([x, robot_state], dim=1))


class ST2(MultiHumanRL):
    def __init__(self):
        super().__init__()
        self.name = 'ST2'

    def configure(self, config):
        self.set_common_parameters(config)
        self.with_om = config.getboolean('st2', 'with_om')
        if self.with_om:
            raise NotImplementedError('ST2 does not support occupancy maps')
        # read by CrowdSim, which stacks this many observations
        self.num_frames = config.getint('st2', 'num_frames')
        self.model = ValueNetwork(
            self.input_dim(), self.num_frames,
            embed_dim=config.getint('st2', 'embed_dim'),
            num_heads=config.getint('st2', 'num_heads'),
            spatial_depth=config.getint('st2', 'spatial_depth'),
            temporal_depth=config.getint('st2', 'temporal_depth'),
            mlp_ratio=config.getfloat('st2', 'mlp_ratio'),
            dropout=config.getfloat('st2', 'dropout'),
            attention_dropout=config.getfloat('st2', 'attention_dropout'),
            value_dims=[int(x) for x in config.get('st2', 'value_dims').split(', ')],
            human_range=config.getfloat('st2', 'human_range'),
            mask_robot_velocity=config.getboolean('st2', 'mask_robot_velocity'),
            mean_query_key=config.getboolean('st2', 'mean_query_key'))
        self.multiagent_training = config.getboolean('st2', 'multiagent_training')
        logging.info('Policy: ST2, %d frames', self.num_frames)

    def predict(self, state):
        # disable dropout while choosing the action
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            action = super().predict(state)
        self.model.train(was_training)
        return action

    def propagate_humans(self, human_states):
        """ Drop the oldest frame and append the newest one propagated one step. """
        human_num = len(human_states) // self.num_frames
        return human_states[human_num:] + super().propagate_humans(human_states[-human_num:])

    def compute_reward(self, nav, humans):
        """ Only the newest frame counts for collisions and distances. """
        return super().compute_reward(nav, humans[-(len(humans) // self.num_frames):])

    def get_attention_weights(self):
        return self.model.attention_weights
