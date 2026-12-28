"""
GRU-RL: value network with bidirectional GRU encoders and SARL-style attention.

Ported from the Aruco-Nav-PhaseTraining project. Only the value network is
defined here; action selection and the reward come from MultiHumanRL.

Input: rotated state with 14 features per human (see CADRL.rotate):
  robot = [dg, v_pref, theta, radius, vx, vy, min_distance]   (indices 0-5 and 13)
  human = [px1, py1, vx1, vy1, radius1, da, radius_sum]       (indices 6-12)

  1. Bidirectional GRU over the sequence of humans -> 2 * hidden per human.
  2. Bidirectional GRU over the robot state (sequence of length 1) -> 2 * hidden.
  3. As in SARL: mlp1(robot, human) -> attention with the mean global state ->
     weighted sum of mlp2 -> mlp3(robot, sum) -> V(s).
"""
import logging
import torch
import torch.nn as nn
from crowd_nav.policy.cadrl import mlp, sort_by_distance
from crowd_nav.policy.multi_human_rl import MultiHumanRL


class ValueNetwork(nn.Module):
    def __init__(self, self_state_dim, human_state_dim, hidden_size, mlp1_dims, mlp2_dims, mlp3_dims,
                 attention_dims, sort_humans=False):
        super().__init__()
        self.sort_humans = sort_humans
        self.embed_dim = 2 * hidden_size  # output size of a bidirectional GRU
        self.gru_human = nn.GRU(human_state_dim, hidden_size, bidirectional=True, batch_first=True)
        self.gru_robot = nn.GRU(self_state_dim, hidden_size, bidirectional=True, batch_first=True)
        self.mlp1 = mlp(2 * self.embed_dim, mlp1_dims, last_relu=True)
        self.mlp2 = mlp(mlp1_dims[-1], mlp2_dims)
        self.attention = mlp(mlp1_dims[-1] * 2, attention_dims)
        self.mlp3 = mlp(mlp2_dims[-1] + self.embed_dim, mlp3_dims)
        self.attention_weights = None

    def forward(self, state):
        """
        :param state: tensor of shape (batch_size, # of humans, 14)
        :return: tensor of shape (batch_size, 1)
        """
        if self.sort_humans:
            state, order = sort_by_distance(state)
        human_num = state.shape[1]
        human_state = state[:, :, 6:13]
        robot_state = torch.cat([state[:, :1, :6], state[:, :1, 13:]], dim=2)

        # the weights are no longer contiguous after the deepcopy of the target network
        self.gru_human.flatten_parameters()
        self.gru_robot.flatten_parameters()
        human_embedding, _ = self.gru_human(human_state)    # (batch, humans, embed_dim)
        robot_embedding, _ = self.gru_robot(robot_state)    # (batch, 1, embed_dim)

        pairwise = torch.cat([robot_embedding.expand(-1, human_num, -1), human_embedding], dim=2)
        mlp1_output = self.mlp1(pairwise)
        features = self.mlp2(mlp1_output)

        # attention over humans, with the mean embedding as global state
        global_state = mlp1_output.mean(dim=1, keepdim=True).expand(-1, human_num, -1)
        scores = self.attention(torch.cat([mlp1_output, global_state], dim=2))
        weights = torch.softmax(scores, dim=1)              # (batch, humans, 1)
        attention_weights = weights[0, :, 0].detach()
        if self.sort_humans:
            # back to the original order of the humans
            attention_weights = torch.zeros_like(attention_weights).scatter(0, order[0], attention_weights)
        self.attention_weights = attention_weights.cpu().numpy()

        weighted_feature = torch.sum(weights * features, dim=1)
        return self.mlp3(torch.cat([robot_embedding.squeeze(1), weighted_feature], dim=1))


class GRURL(MultiHumanRL):
    def __init__(self):
        super().__init__()
        self.name = 'GRU-RL'

    def configure(self, config):
        self.set_common_parameters(config)
        mlp1_dims = [int(x) for x in config.get('gru', 'mlp1_dims').split(', ')]
        mlp2_dims = [int(x) for x in config.get('gru', 'mlp2_dims').split(', ')]
        mlp3_dims = [int(x) for x in config.get('gru', 'mlp3_dims').split(', ')]
        attention_dims = [int(x) for x in config.get('gru', 'attention_dims').split(', ')]
        hidden_size = config.getint('gru', 'hidden_size')
        self.with_om = config.getboolean('gru', 'with_om')
        if self.with_om:
            raise NotImplementedError('GRU-RL does not support occupancy maps')
        self.model = ValueNetwork(self.self_state_dim, self.human_state_dim, hidden_size, mlp1_dims, mlp2_dims,
                                  mlp3_dims, attention_dims, self.sort_humans)
        self.multiagent_training = config.getboolean('gru', 'multiagent_training')
        logging.info('Policy: GRU-RL, hidden size %d', hidden_size)

    def get_attention_weights(self):
        return self.model.attention_weights
