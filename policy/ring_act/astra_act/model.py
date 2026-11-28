# Vendored from jooncodex's ring ACT candidate (team release jooncodex-ring-act-c3d42e5, source commit
# c3d42e5 on jooncodex/astra-act-ring), code/experiments/astra_act/model.py. Code unchanged except import paths:
# experiments.astra_act.* -> relative (policy.ring_act.astra_act.*).
"""Compact ACT conditional VAE. Each learned query predicts one future command."""

import torch
from torch import nn

CHUNK = 16
WIDTH = 64
LATENT = 12


def clock_features(states):
    # Tabletop resets are stationary; a scene-conditioned trajectory does not drift
    # in response to a small proprioception error on a previous student command.
    t = states[..., -1:]
    phase = torch.arange(1, 9, device=t.device) * torch.pi * t
    return torch.cat([t, phase.sin(), phase.cos()], dim=-1)


class ACT(nn.Module):
    def __init__(self, state_size, vision_size):
        super().__init__()
        self.state = nn.Linear(state_size, WIDTH)
        self.vision = nn.Linear(vision_size, WIDTH)
        self.action = nn.Linear(7, WIDTH)
        self.queries = nn.Parameter(torch.randn(CHUNK, WIDTH) * 0.1)
        self.cls = nn.Parameter(torch.zeros(1, 1, WIDTH))
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                WIDTH, 4, WIDTH * 2, dropout=0, batch_first=True
            ),
            1,
        )
        self.posterior = nn.Linear(WIDTH, 2 * LATENT)
        self.latent = nn.Linear(LATENT, WIDTH)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                WIDTH, 4, WIDTH * 3, dropout=0, batch_first=True
            ),
            2,
        )
        self.head = nn.Linear(WIDTH, 7)

    def forward(self, state, vision, actions=None):
        state, vision = self.state(state), self.vision(vision)
        n = state.shape[0]
        kl = state.new_zeros(())
        z = state.new_zeros((n, LATENT))
        if actions is not None:
            tokens = torch.cat(
                [
                    self.cls.expand(n, -1, -1),
                    state[:, None],
                    self.action(actions) + self.queries,
                ],
                1,
            )
            mu, logvar = self.posterior(self.encoder(tokens)[:, 0]).chunk(2, dim=-1)
            logvar = logvar.clamp(-8, 5)
            kl = (mu.square() + logvar.exp() - logvar - 1).mean() / 2
            sample = mu + (logvar / 2).exp() * torch.randn_like(mu)
            z = sample * (torch.rand(n, 1, device=z.device) > 0.5)
        memory = torch.stack([state, vision, self.latent(z)], dim=1)
        return self.head(self.decoder(self.queries.expand(n, -1, -1), memory)), kl
